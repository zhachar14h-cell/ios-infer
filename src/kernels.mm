#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "q4ios/kernels.h"
#include "transfer.h"
#ifdef Q4IOS_TESTING
#include "io_faults.h"
#endif
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <optional>
#include <utility>
#if __has_feature(thread_sanitizer)
#include <sanitizer/tsan_interface.h>
#endif


namespace q4ios {
using detail::check;
using detail::up;
namespace {
constexpr auto base = "model.language_model.";
id<MTLBuffer> metal(const View& v) { return (__bridge id<MTLBuffer>)v.buffer.native(); }
id<MTLSharedEvent> event(const SharedEvent& e) { return (__bridge id<MTLSharedEvent>)e.native(); }
void require(id object, NSError* error, const char* name) {
    if (!object) throw std::runtime_error(std::string(name)+" "+(error ? error.localizedDescription.UTF8String : "failed"));
}
using detail::rowBytes;
void need(const View& v, size_t bytes) {
    check(bytes && bytes<=v.bytes && v.offset<=v.buffer.size() && v.bytes<=v.buffer.size()-v.offset &&
          !(v.offset%4), "Metal view out of bounds or unaligned");
}
uint32_t rows(const View& x, uint32_t width, size_t elementBytes=4) {
    const size_t stride=elementBytes*width;
    check(stride && x.bytes && !(x.bytes%stride) && x.bytes/stride<=UINT32_MAX, "activation shape");
    return uint32_t(x.bytes/stride);
}
void batchSize(uint32_t b) { check(b && b<=16, "batch outside 1..16"); }
void prefillBatchSize(uint32_t b) { check(b && b<=maxPrefillChunk, "prefill batch outside 1..256"); }
bool useChunkwiseGdn(uint32_t /*d*/, uint32_t b) { return b>=32; }
bool alignedAttention(const View& q, const View& gates, const AttentionState& state,
                      const View& attended, const View& gated, const Dimensions& d) {
    return d.head()==256 && q.offset%16==0 && gates.offset%16==0 &&
           attended.offset%16==0 && gated.offset%16==0 &&
           state.keys.offset%(state.narrow ? 8 : 16)==0 &&
           state.values.offset%(state.narrow ? 8 : 16)==0;
}
bool canUseFlashCausalAttention(const View& q, const View& gates, const AttentionState& state,
                                const View& attended, const View& gated, const Dimensions& d,
                                uint32_t b, uint32_t causalPast) {
    // Small batches with long prefixes need the extra parallelism of split-K.
    return b>=4 && causalPast!=UINT32_MAX && uint64_t(causalPast)+b<=d.budget &&
           (b>=32 || causalPast<=512) && alignedAttention(q,gates,state,attended,gated,d);
}
void validateRoute(MoeRouteConfig route) {
    check(route.topK>=1 && route.topK<=8 && std::isfinite(route.adaptiveMass) &&
          route.adaptiveMass>=0.f && route.adaptiveMass<=1.f &&
          route.adaptiveMinK>=1 && route.adaptiveMinK<=8 &&
          (route.adaptiveMass==0.f || route.adaptiveMinK<=route.topK),"invalid MoE routing parameters");
}
uint32_t codec(const Matrix& w) { return static_cast<uint32_t>(w.codec); }
bool denseWeight(const Matrix& w) {
    return w.codec==Codec::BF16 || w.codec==Codec::FP32 ||
           (w.codec==Codec::Q4_25 && (w.cols==64 || w.cols%128==0)) ||
           ((w.codec==Codec::Q6_5 || w.codec==Codec::Q8_5) && w.cols%64==0);
}
View allocate(const MetalContext& m, size_t bytes) {
    auto b=m.resident(up(bytes,page));
    std::memset(b.contents(),0,bytes);
    return {b,0,bytes};
}
struct Grid {
    uint32_t x, y=1, threads=128;
    bool groups=false;
};
Grid groups(uint32_t x, uint32_t y=1, uint32_t threads=32) { return {x,y,threads,true}; }
struct MatGrid {
    uint32_t per, simds, groupsX;
    MatGrid(uint32_t rows, uint32_t batch, bool gateUp) :
        per((rows>=2048 || gateUp) && batch<=3 ? 4 : 2), simds(rows<=512 ? 2 : 4) {
        uint32_t nr=simds*(gateUp ? per/2 : per);
        groupsX=(rows+nr-1)/nr;
    }
};
struct GroupedGrid {
    uint32_t gemmGate, gemmDown, smallGate, smallDown, gSimds, dSimds;
    GroupedGrid(const Dimensions& d, Codec c, uint32_t batch, uint32_t tileM) {
        prefillBatchSize(batch);
        const auto h=d.h, i=d.intermediate;
        check((d.experts==32 || d.experts==256) && h && h<=8192 && !(h%4) &&
              i && i<=8192 && !(i%4),"grouped expert dimensions");
        check(tileM==16 || tileM==32,"grouped expert tile height");
        (void)rowBytes(c,h);
        (void)rowBytes(c,i);
        gSimds=i<=512 ? 2 : 4;
        dSimds=h<=512 ? 2 : 4;
        gemmGate=1+(i-1)/32;
        gemmDown=1+(h-1)/64;
        smallGate=1+(i-1)/(2*gSimds);
        smallDown=1+(h-1)/(4*dSimds);
    }
    // At most one partial tile per expert plus all the full tiles.
    static uint32_t capacity(uint32_t experts, uint32_t batch, uint32_t step) {
        return std::min(batch*8,experts+batch*8/step);
    }
};
using ArgExpert = HotExpertSlot;
struct ArgMultiSlice {
    uint64_t w, y;
    uint32_t rows, first, outStride, mode, codec, groupEnd;
};
static_assert(sizeof(ArgExpert)==40 && sizeof(ArgMultiSlice)==40 && sizeof(Position)==12);

struct RouteEventState {
    struct FailedRange {
        uint64_t first, last;
        std::string error;
    };
    std::mutex lock;
    std::vector<FailedRange> failed;

    const FailedRange* findFailure(uint64_t value) const {
        for (const auto& r : failed)
            if (value >= r.first && value <= r.last) return &r;
        return nullptr;
    }
    void recordFailure(uint64_t first, uint64_t last, std::string msg) {
        if (!first || findFailure(first)) return;
        failed.push_back({first, last, std::move(msg)});
    }
};

// A decoder operation can fail between kernel calls (e.g. on arena
// exhaustion). Roll back the whole pending stream on unwinding, including
// waits encoded by earlier operations. Nested guards are idempotent.
struct Encoding {
    Kernels& gpu;
    int depth=std::uncaught_exceptions();
    ~Encoding() { if (std::uncaught_exceptions()>depth) gpu.discard(); }
};
} // namespace

View View::sub(size_t start, size_t length) const {
    check(start<=bytes && length<=bytes-start, "subview range");
    return {buffer,offset+start,length};
}
Arena::Arena(const MetalContext& m, size_t bytes, bool prefault)
    : buffer_(prefault ? m.staging(up(bytes,page)) : m.resident(up(bytes,page))) {}
View Arena::allocate(size_t bytes) {
    size_t start=up(cursor_,256);
    check(bytes && start<=buffer_.size() && bytes<=buffer_.size()-start, "scratch arena exhausted");
    cursor_=start+bytes;
    peak_=std::max(peak_,cursor_);
    return {buffer_,start,bytes};
}
View Arena::floats(size_t count) {
    check(count<=SIZE_MAX/4,"arena size overflow");
    return allocate(count*4);
}
void Arena::rewind(size_t mark) {
    check(mark<=cursor_,"invalid rewind");
    cursor_=mark;
    if (!mark) peak_=0;
}
Dimensions Dimensions::from(const Header& h) {
    check(h.hidden==256 || h.hidden==2048,"unsupported Qwen4 dimensions");
    bool mini=h.hidden==256;
    return {h.hidden,h.intermediate,h.layers,h.experts,h.vocab,mini ? 510u : 248044u,mini ? 8u : 2048u};
}

struct Kernels::Impl {
    MetalContext ctx;
    View routeCounters=allocate(ctx,sizeof(GpuRouteStats));
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLCommandBuffer> cmd=nil;
    id<MTLComputeCommandEncoder> enc=nil;
    id<MTLComputePipelineState> boundPipeline=nil;
    struct Pipeline {
        id<MTLComputePipelineState> state=nil;
        NSUInteger threads=0, available=0;
    };
    Pipeline load(const char* name, id<MTLLibrary> lib) {
        auto f=[lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        require(f,nil,name);
        NSError* error=nil;
        auto state=[device newComputePipelineStateWithFunction:f error:&error];
        require(state,error,name);
        check(state.threadExecutionWidth==32,"Qwen4 requires 32-lane simdgroups");
        return {state,state.maxTotalThreadsPerThreadgroup,
                device.maxThreadgroupMemoryLength-state.staticThreadgroupMemoryLength};
    }
    Pipeline load(const char* name) { return load(name,library); }
    Pipeline argmax_finish=load("argmax_finish");
    Pipeline argmax_part=load("argmax_part");
    Pipeline argmax_shortlist=load("argmax_shortlist");
    Pipeline argmax_shortlist_part=load("argmax_shortlist_part");
    Pipeline topk_part=load("topk_part");
    Pipeline topk_finish=load("topk_finish");
    Pipeline cache_values=load("cache_values");
    Pipeline causal_conv4=load("causal_conv4");
    Pipeline checkpoint_copy=load("checkpoint_copy");
    Pipeline embed_cache_from_device_id=load("embed_cache_from_device_id");
    Pipeline embed_from_device_id=load("embed_from_device_id");
    Pipeline gated_deltanet_prefill=load("gated_deltanet_prefill");
    Pipeline gated_deltanet_step=load("gated_deltanet_step");
    Pipeline gdn_prepare=load("gdn_prepare");
    Pipeline gdn_wy_prep_c32=load("gdn_wy_prep_c32");
    Pipeline gdn_wy_recur_c32=load("gdn_wy_recur_c32");
    Pipeline gdn_wy_recur_c32_d16=load("gdn_wy_recur_c32_d16");
    Pipeline index_append=load("index_append");
    Pipeline index_score=load("index_score");
    Pipeline index_tail=load("index_tail");
    Pipeline index_topk=load("index_topk");
    static constexpr size_t codecCount = uint32_t(Codec::Q8_5) + 1;
    Pipeline mat_rows[codecCount];
    const Pipeline& matRows(uint32_t code) {
        auto& slot=mat_rows[code];
        if (!slot.state) slot=load(("mat_rows_"+std::to_string(code)).c_str());
        return slot;
    }
    Pipeline mhc_post_inject=load("mhc_post_inject");
    Pipeline mhc_post_norm=load("mhc_post_norm");
    Pipeline mhc_post_norm_mw=load("mhc_post_norm_mw");
    Pipeline mhc_pre_mix=load("mhc_pre_mix");
    Pipeline moe_fused_experts_swiglu=load("moe_fused_experts_swiglu");
    Pipeline moe_map=load("moe_map");
    Pipeline moe_map_bucketed=load("moe_map_bucketed");
    Pipeline moe_probe_hot=load("moe_probe_hot");
    Pipeline moe_probe_hot_bucketed=load("moe_probe_hot_bucketed");
    Pipeline moe_router_topk8=load("moe_router_topk8");
    Pipeline mrope_angles=load("mrope_angles");
    Pipeline ple_decode=load("ple_decode");
    Pipeline ple_gate=load("ple_gate");
    Pipeline ple_hash=load("ple_hash");
    Pipeline ple_layer1_inject=load("ple_layer1_inject");
    Pipeline qsa_gqa8_split=load("qsa_gqa8_split");
    Pipeline qsa_gqa8_combine=load("qsa_gqa8_combine");
    Pipeline qsa_flash_causal_prefill=load("qsa_flash_causal_prefill");
    Pipeline qsa_norm_rope=load("qsa_norm_rope");
    Pipeline rmsnorm=load("rmsnorm");
    Pipeline rmsnorm_mw=load("rmsnorm_mw");
    Pipeline token_embedding=load("token_embedding");

    struct DensePipelines {
        Pipeline scalar, sg, mpp;
        bool mppTried=false;
    };
    DensePipelines dense[codecCount]; // indexed by validated Codec, like matrices below
    const Pipeline& densePipeline(Codec c, DenseGemmBackend& backend) {
        using enum DenseGemmBackend;
        auto& slots=dense[uint32_t(c)];
        const char* suffix=c==Codec::BF16 ? "bf16" : c==Codec::FP32 ? "fp32" :
                           c==Codec::Q6_5 ? "q6_5" : c==Codec::Q8_5 ? "q8_5" : "q4_25";
        if (backend==Metal4Mpp || (backend==Auto && ctx.hasNeuralAccelerators())) {
            if (!slots.mppTried) {
                slots.mppTried=true;
                auto lib=(__bridge id<MTLLibrary>)ctx.mppLibrary();
                if (lib) {
                    // A library can be present even if this particular function
                    // cannot be specialized for the device.
                    try {
                        auto pipeline=load((std::string("dense_gemm_mpp_")+suffix).c_str(),lib);
                        if (pipeline.threads>=128) slots.mpp=pipeline;
                    } catch (const std::runtime_error&) {
                        if (backend==Metal4Mpp) throw;
                    }
                }
            }
            if (slots.mpp.state) {
                backend=Metal4Mpp;
                return slots.mpp;
            }
            check(backend==Auto,"Metal 4 MPP pipeline unavailable");
        }
        if (backend==Auto) backend=ctx.hasSimdgroupMatrix() ? SimdgroupMatrix : Scalar;
        else if (backend==SimdgroupMatrix) check(ctx.hasSimdgroupMatrix(),"simdgroup matrices unavailable");
        if (backend==SimdgroupMatrix) {
            if (!slots.sg.state) slots.sg=load((std::string("dense_gemm_sg_")+suffix).c_str());
            return slots.sg;
        }
        check(backend==Scalar,"invalid dense GEMM backend");
        if (!slots.scalar.state) slots.scalar=load((std::string("dense_gemm_scalar_")+suffix).c_str());
        return slots.scalar;
    }

    Pipeline swiglu, prefillCombine, groupedProbe;
    Pipeline grouped[codecCount][3][2]; // codec, small/16/32, gate/down
    const Pipeline& lazy(Pipeline& slot, const char* name) {
        if (!slot.state) slot=load(name);
        return slot;
    }
    const Pipeline& groupedPipeline(Codec c, uint32_t tileM, bool down) {
        auto& slot=grouped[uint32_t(c)][tileM/16][down];
        if (!slot.state) {
            std::string name=tileM ? "grouped_moe_gemm_" : "grouped_moe_small_";
            name+=down ? "down_" : "gate_up_";
            if (tileM) name+=std::to_string(tileM)+"_";
            slot=load((name+std::to_string(uint32_t(c))).c_str());
        }
        return slot;
    }

    // Direct indexing by matrix family, codec, tile and rows/lane. The
    // low-level Kernels API can also be used without constructing a decoder.
    struct MultiPipelines {
        Pipeline mat[17][2];
        Pipeline hoist, b4;
    };
    struct CompactMoePipelines {
        Pipeline gateC1, gateC4, downC1, downC4;
    };
    Pipeline matrices[3][codecCount][17][2];
    Pipeline rowHoist[codecCount];
    Pipeline matB4[codecCount];
    MultiPipelines multiCodec[codecCount];
    MultiPipelines multiMixed;
    CompactMoePipelines moeCompact[codecCount];
    const Pipeline& compactMoe(bool isDown, bool isMulti, uint32_t code) {
        auto& entry=moeCompact[code];
        auto& slot=isDown ? (isMulti ? entry.downC4 : entry.downC1)
                          : (isMulti ? entry.gateC4 : entry.gateC1);
        if (!slot.state) {
            auto name=std::string(isDown ? "down_" : "gate_")+(isMulti ? "c4_" : "c1_")+std::to_string(code);
            slot=load(name.c_str());
        }
        return slot;
    }
    const Pipeline& matrix(uint32_t family, uint32_t code, uint32_t batch, uint32_t per) {
        uint32_t tile=batch<=4 ? batch : batch<=8 ? 8 : 16;
        auto& slot=matrices[family][code][tile][per==4];
        if (!slot.state) {
            constexpr const char* names[]={"mat","gate","down"};
            auto name=std::string(names[family])+"_"+std::to_string(code)+"_"+
                      std::to_string(tile)+"_"+std::to_string(per);
            slot=load(name.c_str());
        }
        return slot;
    }
    const Pipeline& rowHoistPipeline(uint32_t code) {
        auto& slot=rowHoist[code];
        if (!slot.state) slot=load(("mat_row_hoist_"+std::to_string(code)).c_str());
        return slot;
    }
    const Pipeline& matB4Pipeline(uint32_t code) {
        auto& slot=matB4[code];
        if (!slot.state) slot=load(("mat_b4_"+std::to_string(code)+"_2").c_str());
        return slot;
    }
    MultiPipelines& multiBucket(std::optional<uint32_t> code) {
        return code ? multiCodec[*code] : multiMixed;
    }
    static std::string multiTag(std::optional<uint32_t> code) {
        return code ? std::to_string(*code) : std::string("mixed");
    }
    const Pipeline& multiMatPipeline(std::optional<uint32_t> code, uint32_t batch, uint32_t per) {
        uint32_t tile=batch<=4 ? batch : batch<=8 ? 8 : 16;
        auto& slot=multiBucket(code).mat[tile][per==4];
        if (!slot.state) {
            auto name="mat_multi_"+multiTag(code)+"_"+std::to_string(tile)+"_"+std::to_string(per);
            slot=load(name.c_str());
        }
        return slot;
    }
    const Pipeline& multiHoistPipeline(std::optional<uint32_t> code) {
        auto& slot=multiBucket(code).hoist;
        if (!slot.state) slot=load(("mat_multi_hoist_"+multiTag(code)).c_str());
        return slot;
    }
    const Pipeline& multiB4Pipeline(std::optional<uint32_t> code) {
        auto& slot=multiBucket(code).b4;
        if (!slot.state) slot=load(("mat_multi_b4_"+multiTag(code)+"_2").c_str());
        return slot;
    }
    void prepareMulti(std::optional<uint32_t> code, bool smallRows) {
        if (smallRows) {
            if (!code || *code>=5) multiHoistPipeline(code);
            multiB4Pipeline(code);
            for (uint32_t b:{1u,2u,3u}) multiMatPipeline(code,b,2);
        } else {
            for (uint32_t b:{1u,2u,3u,4u,8u,16u})
                multiMatPipeline(code,b,b<=3 ? 4 : 2);
        }
    }
    void prepare(uint32_t family, Codec code, uint32_t rows, uint32_t cols=0) {
        if (!family && uint32_t(code)>=5 && rows<=512 && cols>=1024)
            rowHoistPipeline(uint32_t(code));
        if (!family && rows<=512) matB4Pipeline(uint32_t(code));
        if (family) {
            compactMoe(family==2,false,uint32_t(code));
            compactMoe(family==2,true,uint32_t(code));
        }
        for (uint32_t b:{1,2,3,4,8,16})
            matrix(family,uint32_t(code),b,MatGrid(rows,b,family==1).per);
    }

    std::vector<detail::Fence*> fences;
    std::vector<std::unique_lock<std::mutex>> locks;
    std::vector<std::shared_ptr<detail::Transfer>> held;
    std::vector<std::shared_ptr<void>> leases;
    std::vector<std::pair<View,PleRows>> pleChecks;
#ifdef Q4IOS_TESTING
    std::vector<HotWavePlan> pinnedProbes;
    std::vector<GroupedWavePlan> groupedProbes;
#endif
    // A forward pass can consume several rings of cold reads before submit().
    // Return each segment's slots on completion, retaining just its outcome.
    struct Retirement {
        std::mutex lock;
        bool released=false;
        std::atomic<bool> dropped=false;
        std::vector<std::shared_ptr<detail::Transfer>> reads;
        std::vector<std::shared_ptr<void>> leases;
        std::exception_ptr failure;
        double ready=0;
        std::atomic<bool> done=false;

        void release(bool success) noexcept {
            if (dropped.load(std::memory_order_acquire)) return;
            std::unique_lock hold(lock);
            if (released) {
                // The other thread has the vectors, but may still be dropping
                // their owners. A slot is reusable only after the last drop.
                hold.unlock();
                dropped.wait(false,std::memory_order_acquire);
                return;
            }
            released=true;
            for (const auto& r:reads) {
                if (!success) {
                    if (!r->hot) r->fence->failed=true;
                } else if (!failure) {
                    try {
                        r->checkPublished();
                        ready=std::max(ready,r->readySeconds);
                    } catch (...) { failure=std::current_exception(); }
                }
            }
            {
                decltype(reads) retiredReads;
                decltype(leases) retiredLeases;
                reads.swap(retiredReads);
                leases.swap(retiredLeases);
                hold.unlock();
            }
            dropped.store(true,std::memory_order_release);
            dropped.notify_all();
        }
        void releaseEarly() noexcept { release(true); }
        void complete(bool success) noexcept {
            release(success);
            done.store(true,std::memory_order_release);
            done.notify_all();
        }
    };
    struct Segment {
        id<MTLCommandBuffer> cmd;
        std::shared_ptr<Retirement> retirement;
        double committed;
        uint64_t endRouteSeq=0;
    };
    // Metadata and PLE checks span the whole stream, including error paths.
    std::vector<Segment> flight;
    id<MTLSharedEvent> routeEvent=nil;
    std::shared_ptr<RouteEventState> routeState=std::make_shared<RouteEventState>();
    uint64_t routeSeq=0, cmdFirstRouteSeq=0;
    double compute=0, stall=0;
    void retireUpTo(uint64_t value) {
        // Only an end signal covers all reads in its command and the
        // preceding queue prefix. A mid-command signal covers no new slots.
        for (size_t n=flight.size();n;--n) {
            const auto endSeq=flight[n-1].endRouteSeq;
            if (!endSeq || endSeq>value) continue;
            for (size_t i=0;i<n;++i) flight[i].retirement->releaseEarly();
            break;
        }
    }
    void drain() noexcept {
        if (flight.empty()) return;
        // A serial queue normally retires every prefix by the time the
        // tail completes. Still check each command, including on errors.
        [flight.back().cmd waitUntilCompleted];
        for (auto& seg:flight) {
            if (seg.cmd.status<MTLCommandBufferStatusCompleted) [seg.cmd waitUntilCompleted];
            seg.retirement->done.wait(false,std::memory_order_acquire);
        }
    }
    struct Slab { MetalBuffer buffer; size_t used=0; };
    std::vector<Slab> metadata;
    // GPU-only intermediates are consumed in stream order, including across
    // flushes. A command buffer retains its bindings if a later call grows one.
    MetalBuffer gdnScratch, qsaScratch;
    View scratch(MetalBuffer& buffer, size_t bytes) {
        if (!buffer.impl_ || buffer.size()<bytes) buffer=ctx.resident(up(bytes,page));
        return {buffer,0,bytes};
    }
    unsigned pleInFlight=0;
    uint64_t count=0;
    explicit Impl(const MetalContext& m) : ctx(m), device((__bridge id<MTLDevice>)m.device()),
        queue((__bridge id<MTLCommandQueue>)m.queue()), library((__bridge id<MTLLibrary>)m.library()) {
        routeEvent=[device newSharedEvent];
        require(routeEvent,nil,"route shared event");
        fences.reserve(64);
        locks.reserve(64);
        held.reserve(272);
        pleChecks.reserve(16);
        flight.reserve(48);
    }
    void command() {
        if (cmd) return;
        cmd=[queue commandBuffer];
        require(cmd,nil,"command buffer");
    }
    void encoder() {
        command();
        if (!enc) enc=[cmd computeCommandEncoder];
        require(enc,nil,"compute encoder");
    }
    void end() {
        if (enc) { [enc endEncoding]; enc=nil; }
        boundPipeline=nil;
    }
    View reserve(size_t bytes) {
        check(bytes,"empty metadata");
        for (auto& slab:metadata) {
            auto pos=up(slab.used,256);
            if (pos<=slab.buffer.size() && bytes<=slab.buffer.size()-pos) {
                slab.used=pos+bytes;
                return {slab.buffer,pos,bytes};
            }
        }
        auto& slab=metadata.emplace_back(ctx.resident(up(bytes,2*page)),bytes);
        return {slab.buffer,0,bytes};
    }
    std::pair<View,uint32_t> exclusionMask(uint32_t vocab, uint32_t b,
                                         std::span<const uint32_t> history, std::span<const uint32_t> suffix);

    void run(const Pipeline& pipeline, Grid g, std::initializer_list<View> buffers,
             std::initializer_list<uint32_t> params={}, size_t shared=0, View indirect={}) {
        check(g.x && g.y && g.threads,"zero dispatch");
        check(g.threads<=pipeline.threads && shared<=pipeline.available,"threadgroup limits exceeded");
        encoder();
        if (boundPipeline!=pipeline.state) {
            [enc setComputePipelineState:pipeline.state];
            boundPipeline=pipeline.state;
        }
        __unsafe_unretained id<MTLBuffer> bindings[10];
        NSUInteger offsets[10];
        check(buffers.size()<=std::size(bindings),"too many kernel buffers");
        unsigned index=0;
        for (const auto& v:buffers) {
            need(v,4);
            bindings[index]=metal(v);
            offsets[index++]=v.offset;
        }
        [enc setBuffers:bindings offsets:offsets withRange:NSMakeRange(0,index)];
        if (params.size()) [enc setBytes:params.begin() length:params.size()*4 atIndex:index];
        if (shared) [enc setThreadgroupMemoryLength:shared atIndex:0];
        auto grid=MTLSizeMake(g.x,g.y,1), block=MTLSizeMake(g.threads,1,1);
        if (indirect.bytes) {
            need(indirect,sizeof(MTLDispatchThreadgroupsIndirectArguments));
            [enc dispatchThreadgroupsWithIndirectBuffer:metal(indirect)
                                   indirectBufferOffset:indirect.offset threadsPerThreadgroup:block];
#ifdef Q4IOS_TESTING
            if (test::onIndirect) test::onIndirect(indirect);
#endif
        } else if (g.groups) [enc dispatchThreadgroups:grid threadsPerThreadgroup:block];
        else [enc dispatchThreads:grid threadsPerThreadgroup:block];
    }

    void groupedWave(const GroupedGrid& grid, const Dimensions& d, Codec c, uint32_t batch, uint32_t tileM,
                     View x, View pairs, View hidden, View branches, View table,
                     View gemm, View small, View indirect={}) {
        const auto h=d.h, i=d.intermediate;
        check(!(x.offset%16) && !(hidden.offset%16),"unaligned grouped expert input");
        need(x,size_t(batch)*h*4);
        need(pairs,size_t(batch)*8*4);
        need(hidden,size_t(batch)*8*i*4);
        need(branches,size_t(batch)*8*h*4);
        auto dispatch=[&](View tiles, bool down, bool large, uint32_t groupsX, uint32_t header) {
            if (!tiles.bytes) return;
            auto args=indirect.bytes ? indirect.sub(16*header,16) : View{};
            uint32_t threads=large ? 128 : 32*(down ? grid.dSimds : grid.gSimds);
            uint32_t rows=down ? h : i;
            run(groupedPipeline(c,large ? tileM : 0,down),
                groups(groupsX,uint32_t(tiles.bytes/sizeof(GroupedTile)),threads),
                {down ? hidden : x,down ? branches : hidden,table,tiles,pairs},
                {down ? i : h,rows,rows,0,batch,down ? 2u : 1u},0,args);
        };
        dispatch(gemm,false,true,grid.gemmGate,0);
        dispatch(small,false,false,grid.smallGate,2);
        dispatch(gemm,true,true,grid.gemmDown,1);
        dispatch(small,true,false,grid.smallDown,3);
    }

    void mat(const Matrix& w, View x, View y, uint32_t batch, uint32_t mode,
             uint32_t first, uint32_t stride, uint32_t experts=0, View table={}, View slots={},
             View indirect={}) {
        batchSize(batch);
        check(w.cols && w.cols<=8192 && w.cols%4==0 && w.rows && w.rows<=248320 &&
              stride>=w.rows && first<=stride-w.rows, "matrix dimensions");
        check(x.offset%16==0 && w.data.offset%16==0,"unaligned matrix");
        need(w.data,rowBytes(w.codec,w.cols)*w.rows);
        need(x,size_t(batch)*w.cols*(mode==2 ? 9 : 1)*4);
        need(y,size_t(batch)*stride*(experts ? 9 : 1)*4);
        if (!experts && codec(w)>=5 && w.rows<=64 && w.cols>=1024) {
            uint32_t simds=w.rows>=32 ? 2 : 1;
            run(rowHoistPipeline(codec(w)),groups((w.rows+simds-1)/simds,batch,32*simds),{w.data,x,y},
                {w.cols,w.rows,stride,first,batch,mode});
            return;
        }
        if (!experts && codec(w)>=5 && w.rows<=512 && w.cols>=2048 && batch==1) {
            run(rowHoistPipeline(codec(w)),groups((w.rows+3u)/4u,1,128),{w.data,x,y},
                {w.cols,w.rows,stride,first,batch,mode});
            return;
        }
        if (!experts && w.rows>64 && w.rows<=512 && batch>=4) {
            uint32_t per=2, simds=2, nr=per*simds, gx=(w.rows+nr-1)/nr, gy=(batch+3u)/4u;
            run(matB4Pipeline(codec(w)),groups(gx,gy,32*simds),{w.data,x,y},
                {w.cols,w.rows,stride,first,batch,mode});
            return;
        }
        MatGrid grid(w.rows,batch,mode==1);
        const auto& pipeline=matrix(experts ? mode : 0,codec(w),batch,grid.per);
        run(pipeline,groups(grid.groupsX,std::max(1u,experts),32*grid.simds),
            {w.data,x,y,experts ? table : w.data,experts ? slots : w.data},
            {w.cols,w.rows,stride,first,batch,mode},batch<=4 ? 0 : 32*16*batch,indirect);
    }
};

Kernels::Kernels(const MetalContext& m) : impl_(std::make_unique<Impl>(m)) {}
void Kernels::commitCommand(const MetalContext& m,void* cmd) { m.commitCommand(cmd); }
void* Kernels::queue(const MetalContext& m) { return m.queue(); }
void* Kernels::library(const MetalContext& m) { return m.library(); }
Kernels::~Kernels() { discard(); }
uint64_t Kernels::submissions() const { return impl_->count; }

double Kernels::gpuSeconds() const { return impl_->compute; }
double Kernels::stallSeconds() const { return impl_->stall; }

void Kernels::discard() noexcept {
    auto& p=*impl_;
    p.end();
    p.boundPipeline=nil;
    p.cmd=nil;
    if (p.cmdFirstRouteSeq) {
        {
            std::lock_guard hold(p.routeState->lock);
            p.routeState->recordFailure(p.cmdFirstRouteSeq, p.routeSeq,
                                        "route event discarded before submission");
        }
        p.cmdFirstRouteSeq=0;
    }
    p.drain();
    p.flight.clear();
    p.held.clear();
    p.leases.clear();
#ifdef Q4IOS_TESTING
    p.pinnedProbes.clear();
    p.groupedProbes.clear();
#endif
    p.pleChecks.clear();
    p.pleInFlight=0;
    // Positions and PLE hashes can span router/slot-driven submissions.
    // Seal a retained slab for the entire next command, even if the caller
    // releases its last C++ View just after encoding a GPU read from it.
    for (auto& slab:p.metadata)
        slab.used=slab.buffer.impl_.use_count()==1 ? 0 : slab.buffer.size();
}

void Kernels::wait(const ReadTicket& ticket) {
    auto& p=*impl_;
    auto r=ticket.transfer_;
    check(r && r->bytes,"empty GPU ticket");
    if (r->hot) r->checkPublished();
    else {
        p.command();
        p.end();
        [p.cmd encodeWaitForEvent:event(r->available) value:r->generation];
#ifdef Q4IOS_TESTING
        if (test::onWait) test::onWait();
#endif
    }
    p.held.push_back(std::move(r));
}

void Kernels::flush() { (void)flushImpl(false); }
uint64_t Kernels::flushWithEvent() { return flushImpl(true); }

uint64_t Kernels::flushImpl(bool signalRoute) {
    Encoding guard{*this};
    auto& p=*impl_;
    if (!p.cmd && !signalRoute) return 0;
    if (signalRoute) p.command();
    p.end();
    auto cmd=p.cmd;
    uint64_t endSeq=0;
    // Use the Phase 2 queue and retirement timelines. Order locks by fence
    // address so two multi-slot submissions cannot deadlock one another.
    auto& fences=p.fences;
    fences.clear();
    // Pinned transfers have no reusable staging slot. The retained owner
    // already prevents pool shrink through GPU retirement. In particular
    // avoid signaling 256 unused events for every fully pinned draft.
    for (const auto& read:p.held)
        if (!read->hot) fences.push_back(read->fence.get());
    std::sort(fences.begin(),fences.end(),std::less<detail::Fence*>{});
    fences.erase(std::unique(fences.begin(),fences.end()),fences.end());
    {
        struct Unlock {
            Impl& p;
            ~Unlock() { p.locks.clear(); }
        } unlock{p};
        for (auto f:fences) {
            p.locks.emplace_back(f->commit);
            if (f->queue.lock()!=p.ctx.impl_) {
                check(f->complete(),"outstanding cross-queue transfer");
                auto retired=p.ctx.event();
                if (auto n=f->last.load()) retired.signal(n);
                f->retired=std::move(retired);
                f->queue=p.ctx.impl_;
            }
            check(f->last!=UINT64_MAX,"transfer counter overflow");
        }
        // Do not publish a retirement value for an uncommitted command.
        for (auto f:fences) [cmd encodeSignalEvent:event(f->retired) value:f->last+1];
#ifdef Q4IOS_TESTING
        check(!test::failEncode,"injected encode failure");
#endif
        // Reserve before committing so recording a successful submission cannot
        // allocate. A rejected command stays in p.cmd for discard() to drop.
        p.flight.reserve(p.flight.size()+1);
        if (signalRoute) {
            check(p.routeSeq!=UINT64_MAX,"route event overflow");
            endSeq=++p.routeSeq;
            if (!p.cmdFirstRouteSeq) p.cmdFirstRouteSeq=endSeq;
            [cmd encodeSignalEvent:p.routeEvent value:endSeq];
        }
        const uint64_t segFirst=p.cmdFirstRouteSeq;
        const uint64_t segLast=segFirst ? p.routeSeq : 0;
        auto retirement=std::make_shared<Impl::Retirement>();
        retirement->reads=p.held;
        retirement->leases=std::move(p.leases);
        auto state=p.routeState;
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> finished) {
#if __has_feature(thread_sanitizer)
            __tsan_acquire((__bridge void*)finished);
#endif
            bool success=finished.status==MTLCommandBufferStatusCompleted;
            if (segFirst && !success) {
                std::lock_guard hold(state->lock);
                state->recordFailure(segFirst,segLast,finished.error
                    ? finished.error.localizedDescription.UTF8String
                    : "GPU command buffer failed before signaling route event");
            }
            retirement->complete(success);
        }];
        auto committed=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;
        try {
#if __has_feature(thread_sanitizer)
            // Metal runs the block on an uninstrumented driver queue.
            __tsan_release((__bridge void*)cmd);
#endif
            p.ctx.commitCommand((__bridge void*)cmd);
        } catch (...) {
            // A suspended gate can leave the uncommitted buffer autoreleased.
            retirement->leases.clear();
            retirement->reads.clear();
            throw;
        }
        p.flight.push_back({cmd,std::move(retirement),committed,endSeq});
        p.cmd=nil;
        p.cmdFirstRouteSeq=0;
        for (auto f:fences) ++f->last;
    }
    // Keep the fences alive until their new values are published and unlocked.
    p.held.clear();
    ++p.count;
    return endSeq;
}

uint64_t Kernels::signalEvent() {
    Encoding guard{*this};
    auto& p=*impl_;
    p.command();
    p.end();
    check(p.routeSeq!=UINT64_MAX,"route event overflow");
    const uint64_t seq=++p.routeSeq;
    if (!p.cmdFirstRouteSeq) p.cmdFirstRouteSeq=seq;
    [p.cmd encodeSignalEvent:p.routeEvent value:seq];
    return seq;
}

void Kernels::waitEvent(uint64_t value) {
    if (!value) return;
    auto& p=*impl_;
    check(value<=p.routeSeq,"route event value was never signaled");
    if (p.cmd && p.cmdFirstRouteSeq && value>=p.cmdFirstRouteSeq) flush();
    // Wait directly on the GPU timeline. Only a failed command can retire
    // without advancing it, so periodically recheck the recorded failures.
    for (;;) {
        {
            std::lock_guard hold(p.routeState->lock);
            if (auto fail=p.routeState->findFailure(value)) throw std::runtime_error(fail->error);
        }
        if ([p.routeEvent waitUntilSignaledValue:value timeoutMS:5]) {
            p.retireUpTo(value);
            return;
        }
    }
}

double Kernels::submit() {
    struct Reset {
        Kernels& gpu;
        ~Reset() { gpu.discard(); }
    } reset{*this};
    flush();
    auto& p=*impl_;
    p.drain();
    double elapsed=0, previous=0;
    for (auto& seg:p.flight) {
        auto cmd=seg.cmd;
        if (cmd.status!=MTLCommandBufferStatusCompleted) require(nil,cmd.error,"Qwen4 GPU execution");
        if (seg.retirement->failure) std::rethrow_exception(seg.retirement->failure);
        const double ready=seg.retirement->ready;
        // An initial wait can precede GPUStartTime. Attribute the producer
        // tail after commit and the previous command to I/O. This bounds
        // stall from above when a mixed command does hot work first.
        const double start=cmd.GPUStartTime, end=cmd.GPUEndTime;
        double uncovered=std::max(0.,std::min(ready,end)-std::max(previous,seg.committed));
        p.stall+=uncovered;
        p.compute+=end-start-std::min(uncovered,std::max(0.,std::min(ready,end)-start));
        elapsed+=end-start;
        previous=end;
    }
    p.flight.clear();
#ifdef Q4IOS_TESTING
    if (test::onExpert) for (const auto& plan:p.pinnedProbes) {
        const auto& pr=plan.result();
        for (uint32_t j=0;j<pr.hotCount;++j) test::onExpert(pr.hotIds[j]);
        if (plan.includeShared) test::onExpert(plan.dims.experts);
    }
    if (test::onExpert) for (const auto& plan:p.groupedProbes) {
        const auto& pr=plan.result();
        for (uint32_t j=0;j<pr.hotCount;++j) test::onExpert(pr.hotIds[j]);
        test::onExpert(plan.dims.experts);
    }
#endif
    for (const auto& [hashed,gathered]:p.pleChecks)
        check(std::equal(gathered.begin(),gathered.end(),hashed.data<uint64_t>()),
              "GPU n-grams disagree with the staged PLE records");
    return elapsed;
}

View Kernels::upload(const void* data, size_t bytes) {
    Encoding guard{*this};
    check(data,"null upload");
    View result=impl_->reserve(bytes);
    std::memcpy(result.data<void>(),data,bytes);
    return result;
}
void Kernels::copy(View src, View dst) {
    Encoding guard{*this};
    check(src.bytes==dst.bytes && !(src.bytes%4) && src.bytes/4<=UINT32_MAX,"copy size");
    impl_->run(impl_->checkpoint_copy,{uint32_t(src.bytes/4)},{src,dst});
}

void Kernels::cacheValues(View fp32, View bf16) {
    Encoding guard{*this};
    auto n=rows(fp32,1);
    need(bf16,size_t(n)*2);
    impl_->run(impl_->cache_values,{n},{fp32,bf16});
}

std::pair<View,uint32_t> Kernels::Impl::exclusionMask(uint32_t vocab, uint32_t b,
        std::span<const uint32_t> history, std::span<const uint32_t> suffix) {
    check(suffix.empty() || suffix.size()==b-1,"logit history shape");
    if (history.empty() && suffix.empty()) return {};
    uint32_t words=(vocab+31)/32;
    auto mask=reserve(4*b*words);
    auto row=mask.data<uint32_t>();
    std::fill_n(row,words,0);
    auto mark=[&](uint32_t id) {
        check(id<vocab,"history ID out of range");
        row[id/32]|=1u<<(id%32);
    };
    for (auto id:history) mark(id);
    for (uint32_t j=1;j<b;++j) {
        std::copy_n(row,words,row+words);
        row+=words;
        if (!suffix.empty()) mark(suffix[j-1]);
    }
    return {mask,words};
}

View Kernels::argmax(View logits, uint32_t vocab, std::span<const uint32_t> history,
                     std::span<const uint32_t> suffix) {
    Encoding guard{*this};
    check(vocab && vocab<=248320,"argmax vocabulary");
    uint32_t b=rows(logits,vocab), chunks=(vocab+511)/512;
    batchSize(b);
    auto [mask,words]=impl_->exclusionMask(vocab,b,history,suffix);
    auto parts=impl_->reserve(8*b*chunks), ids=impl_->reserve(4*b);
    impl_->run(impl_->argmax_part,groups(chunks,b),{logits,words ? mask : logits,parts},
               {vocab,chunks,words,0});
    impl_->run(impl_->argmax_finish,groups(b),{parts,ids},{vocab,chunks});
    return ids;
}

View Kernels::topkLogits(View logits, uint32_t vocab, uint32_t k,
                         std::span<const uint32_t> history, std::span<const uint32_t> suffix) {
    Encoding guard{*this};
    check(vocab && vocab<=248320 && k && k<=64,"topkLogits vocabulary or k");
    uint32_t b=rows(logits,vocab), chunks=(vocab+511)/512;
    batchSize(b);
    auto [mask,words]=impl_->exclusionMask(vocab,b,history,suffix);
    auto out=impl_->reserve(sizeof(TopKPair)*b*k);
    auto parts=impl_->reserve(8*b*chunks*k);
    impl_->run(impl_->topk_part,groups(chunks,b,256),{logits,words ? mask : logits,parts},
               {vocab,chunks,words,k});
    impl_->run(impl_->topk_finish,groups(b,1,256),{logits,parts,out},{vocab,chunks,words,k});
    return out;
}

View Kernels::argmaxShortlist(View logits, View vocabIds, uint32_t count, View out) {
    Encoding guard{*this};
    check(count && count<=248320,"argmaxShortlist count");
    need(logits,size_t(count)*4);
    need(vocabIds,size_t(count)*4);
    if (out.bytes) need(out,4);
    else out=impl_->reserve(4);
    if (count<=4096) {
        impl_->run(impl_->argmax_shortlist,groups(1,1,256),{logits,vocabIds,out},{count});
    } else {
        uint32_t chunks=(count+511u)/512u;
        auto parts=impl_->reserve(8*size_t(chunks));
        impl_->run(impl_->argmax_shortlist_part,groups(chunks),{logits,vocabIds,parts},{count});
        impl_->run(impl_->argmax_finish,groups(1),{parts,out},{count,chunks});
    }
    return out;
}

void Kernels::linear(const Matrix& w, View x, View y, uint32_t batch, Epilogue op,
                     uint32_t first, uint32_t stride) {
    Encoding guard{*this};
    impl_->mat(w,x,y,batch,uint32_t(op),first,stride ? stride : w.rows);
}
void Kernels::linearMulti(std::span<const LinearTarget> targets, View x, uint32_t batch) {
    Encoding guard{*this};
    batchSize(batch);
    check(!targets.empty(),"empty linearMulti");
    if (targets.size()==1) {
        const auto& t=targets[0];
        impl_->mat(t.w,x,t.y,batch,uint32_t(t.epilogue),t.first,t.stride ? t.stride : t.w.rows);
        return;
    }
    const uint32_t width=targets[0].w.cols;
    check(width && width<=8192 && width%4==0 && x.offset%16==0,"linearMulti width");
    need(x,size_t(batch)*width*4);
    uint32_t maxRows=0, totalRows=0, commonCodec=codec(targets[0].w), minCodec=commonCodec;
    bool sameCodec=true;
    for (const auto& t:targets) {
        uint32_t stride=t.stride ? t.stride : t.w.rows;
        check(t.w.cols==width && t.w.rows && t.w.rows<=248320 &&
              stride>=t.w.rows && t.first<=stride-t.w.rows,"linearMulti target shape");
        check(t.w.data.offset%16==0,"unaligned linearMulti weight");
        need(t.w.data,rowBytes(t.w.codec,width)*t.w.rows);
        need(t.y,size_t(batch)*stride*4);
        maxRows=std::max(maxRows,t.w.rows);
        totalRows+=t.w.rows;
        uint32_t c=codec(t.w);
        if (c!=commonCodec) sameCodec=false;
        minCodec=std::min(minCodec,c);
    }
    const std::optional<uint32_t> codeKey=sameCodec ? std::optional<uint32_t>(commonCodec) : std::nullopt;
    auto& p=*impl_;
    p.encoder();
    __unsafe_unretained id<MTLBuffer> seenRead[16], seenWrite[16];
    unsigned nRead=0, nWrite=0;
    auto bindBuf=[&](const View& v, bool write) -> uint64_t {
        auto b=metal(v);
        auto& seen=write ? seenWrite : seenRead;
        auto& n=write ? nWrite : nRead;
        bool found=false;
        for (unsigned i=0;i<n;++i) if (seen[i]==b) { found=true; break; }
        if (!found) {
            [p.enc useResource:b usage:write ? MTLResourceUsageWrite : MTLResourceUsageRead];
            if (n<16) seen[n++]=b;
        }
        return b.gpuAddress+v.offset;
    };

    const bool useHoist=(totalRows<=64 && width>=1024 && minCodec>=5) ||
                        (maxRows<=512 && width>=2048 && batch==1 && minCodec>=5);
    const bool useB4=!useHoist && maxRows<=512 && batch>=4;
    uint32_t nr=0, simds=0, per=0, gy=1;
    size_t shared=0;
    if (useHoist) {
        simds=totalRows<=64 ? 2u : 4u;
        nr=simds;
        gy=batch;
    } else if (useB4) {
        per=2u; simds=2u; nr=4u;
        gy=(batch+3u)/4u;
    } else {
        per=(totalRows>=2048 && batch<=3) ? 4u : 2u;
        simds=totalRows<=512 ? 2u : 4u;
        nr=simds*per;
        shared=batch<=4 ? 0 : 32*16*batch;
    }

    auto desc=p.reserve(targets.size()*sizeof(ArgMultiSlice));
    auto out=desc.data<ArgMultiSlice>();
    uint32_t groupCursor=0;
    for (const auto& t:targets) {
        uint32_t stride=t.stride ? t.stride : t.w.rows;
        groupCursor+=(t.w.rows+nr-1)/nr;
        *out++={bindBuf(t.w.data,false),bindBuf(t.y,true),
                t.w.rows,t.first,stride,uint32_t(t.epilogue),codec(t.w),groupCursor};
    }
    const auto& pipe=useHoist ? p.multiHoistPipeline(codeKey) :
                     useB4 ? p.multiB4Pipeline(codeKey) :
                     p.multiMatPipeline(codeKey,batch,per);
    p.run(pipe,groups(groupCursor,gy,32*simds),{desc,x},
          {width,batch,uint32_t(targets.size())},shared);
}
void Kernels::linearRows(const Matrix& w, View x, View y, View ids, uint32_t count, uint32_t first) {
    Encoding guard{*this};
    check(count && w.cols && w.cols<=8192 && w.cols%4==0 && w.rows,"row matrix dimensions");
    check(x.offset%16==0 && w.data.offset%16==0,"unaligned row matrix");
    need(w.data,rowBytes(w.codec,w.cols)*w.rows);
    need(x,size_t(w.cols)*4);
    need(y,size_t(count)*4);
    need(ids,size_t(count)*4);
    auto& gpu=*impl_;
    uint32_t groupsX=(count+15u)/16u;
    gpu.run(gpu.matRows(codec(w)),groups(groupsX,1,128),{w.data,x,y,ids},
            {w.cols,count,first,w.rows});
}
void Kernels::denseGemm(const Matrix& w, View x, View y, uint32_t rowsM, View bias) {
    denseGemmImpl(w,x,y,rowsM,bias,DenseGemmBackend::Auto,Epilogue::Linear,0,0);
}
void Kernels::denseGemm(const Matrix& w, View x, View y, uint32_t rowsM, Epilogue op,
                        uint32_t first, uint32_t stride, View bias) {
    denseGemmImpl(w,x,y,rowsM,bias,DenseGemmBackend::Auto,op,first,stride);
}
#ifdef Q4IOS_TESTING
void Kernels::denseGemmWithBackend(const Matrix& w, View x, View y, uint32_t rowsM,
                                   View bias, DenseGemmBackend backend, Epilogue op,
                                   uint32_t first, uint32_t stride) {
    denseGemmImpl(w,x,y,rowsM,bias,backend,op,first,stride);
}
#endif
void Kernels::denseGemmImpl(const Matrix& w, View x, View y, uint32_t rowsM,
                            View bias, DenseGemmBackend backend, Epilogue op,
                            uint32_t first, uint32_t stride) {
    Encoding guard{*this};
    using enum DenseGemmBackend;
    const auto n=w.rows, k=w.cols;
    check(rowsM && n && k>=4 && k%4==0,"dense GEMM dimensions");
    check(denseWeight(w),"dense GEMM codec or group size");
    const uint32_t outStride=stride ? stride : n;
    check(outStride>=n && first<=outStride-n,"dense GEMM output stride");
    check(op==Epilogue::Linear || op==Epilogue::MixDown || op==Epilogue::Inject,"dense GEMM epilogue");
    auto needRows=[](const View& v, uint32_t count, size_t stride) {
        check(v.buffer.impl_ && stride<=SIZE_MAX/count,"invalid dense GEMM storage");
        need(v,count*stride);
    };
    needRows(w.data,n,rowBytes(w.codec,k));
    needRows(x,rowsM,sizeof(float)*k);
    needRows(y,rowsM,sizeof(float)*outStride);
    if (bias.bytes) needRows(bias,1,sizeof(float)*n);

    // Metal tensor extents are signed. The base kernels use 64-bit addresses.
    if (std::max({rowsM,outStride,k})>INT32_MAX) {
        check(backend!=Metal4Mpp,"dense GEMM exceeds Metal tensor extents");
        if (backend==Auto) backend=impl_->ctx.hasSimdgroupMatrix() ? SimdgroupMatrix : Scalar;
    }
    const auto& pipeline=impl_->densePipeline(w.codec,backend);
    auto tiles=[](uint32_t count,uint32_t tile) { return 1+(count-1)/tile; };
    Grid grid=backend==Metal4Mpp ? groups(tiles(n,32),tiles(rowsM,64),128) :
              backend==SimdgroupMatrix ? groups(tiles(n,64),tiles(rowsM,32),128) :
              groups(tiles(n,32),rowsM);
    impl_->run(pipeline,grid,{w.data,x,y,bias.bytes ? bias : y},
               {rowsM,n,k,bias.bytes!=0,outStride,first,uint32_t(op),0});
#ifdef Q4IOS_TESTING
    if (test::onDenseGemm) test::onDenseGemm(w,rowsM,backend);
#endif
}
void Kernels::embedding(const Matrix& w, View ids, View out, uint32_t batch, uint32_t first) {
    Encoding guard{*this};
    prefillBatchSize(batch);
    need(w.data,size_t(w.rows)*rowBytes(w.codec,w.cols));
    need(ids,batch*4); need(out,batch*w.cols*4);
    impl_->run(impl_->token_embedding,{w.cols,batch},{w.data,ids,out},{w.cols,codec(w),first,w.rows});
}
void Kernels::embeddingFromDeviceId(const Matrix& w, View deviceId, View out,
                                    View validOut, uint32_t stepIdx,
                                    uint32_t first, uint32_t vocab,
                                    View prevValid, uint32_t prevIdx) {
    Encoding guard{*this};
    const uint32_t totalVocab=vocab ? vocab : first+w.rows;
    check(w.rows && w.cols && first<=totalVocab && w.rows<=totalVocab-first,
          "device embedding geometry");
    need(w.data,size_t(w.rows)*rowBytes(w.codec,w.cols));
    need(deviceId,4);
    need(out,size_t(w.cols)*4);
    need(validOut,(size_t(stepIdx)+1)*4);
    const bool hasPrev=prevValid.bytes!=0;
    if (hasPrev) need(prevValid,(size_t(prevIdx)+1)*4);
    impl_->run(impl_->embed_from_device_id,groups(1,1,256),
               {w.data,deviceId,hasPrev ? prevValid : validOut,validOut,out},
               {w.cols,codec(w),first,w.rows,totalVocab,stepIdx,prevIdx,uint32_t(hasPrev)});
}
void Kernels::embeddingCachedFromDeviceId(View cacheData, Codec c, uint32_t numSlots, uint32_t h,
                                          View hashTable, uint32_t tableSize,
                                          View deviceId, View out,
                                          View validOut, uint32_t stepIdx,
                                          View prevValid, uint32_t prevIdx) {
    Encoding guard{*this};
    check(h && numSlots && tableSize && (tableSize&(tableSize-1))==0,"cached embedding geometry");
    need(cacheData,size_t(numSlots)*rowBytes(c,h));
    need(hashTable,size_t(tableSize)*sizeof(EmbedHashEntry));
    need(deviceId,4);
    need(out,size_t(h)*4);
    need(validOut,(size_t(stepIdx)+1)*4);
    const bool hasPrev=prevValid.bytes!=0;
    if (hasPrev) need(prevValid,(size_t(prevIdx)+1)*4);
    impl_->run(impl_->embed_cache_from_device_id,groups(1,1,256),
               {cacheData,hashTable,deviceId,hasPrev ? prevValid : validOut,validOut,out},
               {h,uint32_t(c),tableSize-1,numSlots,stepIdx,prevIdx,uint32_t(hasPrev),0u});
}
void Kernels::rmsnorm(const Matrix& w, View x, View y, uint32_t width, View gate) {
    Encoding guard{*this};
    check(width && w.flags<=OFFSET_NORM && (w.codec==Codec::BF16 || w.codec==Codec::FP32) && w.cols && w.cols%width==0,"gamma format");
    if (!w.flags) need(gate,x.bytes);
    need(w.data,rowBytes(w.codec,w.cols)); need(y,x.bytes);
    uint32_t totalRows=rows(x,width);
    // Keep Mini's single-simdgroup reduction order for low-RMS GDN heads.
    if (width>=512) {
        size_t gAlign=w.codec==Codec::BF16 ? 8 : 16;
        bool aligned=(width%4==0) && x.offset%16==0 && y.offset%16==0 &&
                     w.data.offset%gAlign==0 && (w.flags || gate.offset%16==0);
        impl_->run(impl_->rmsnorm_mw,groups(totalRows,1,256),{x,w.data,y,w.flags ? x : gate},
                   {width,w.cols,codec(w),w.flags | (aligned ? 2u : 0u)});
        return;
    }
    impl_->run(impl_->rmsnorm,groups(totalRows),{x,w.data,y,w.flags ? x : gate},
               {width,w.cols,codec(w),w.flags});
}
void Kernels::mhc_pre_mix(View n, View gates, View mixed, uint32_t h) {
    Encoding guard{*this};
    need(gates,n.bytes); need(mixed,n.bytes/4);
    impl_->run(impl_->mhc_pre_mix,{h,rows(n,4*h)},{n,gates,mixed},{h});
}
void Kernels::mhc_post_inject(View raw, View branch, View scale, View out, uint32_t h,
                              Broadcast mode) {
    Encoding guard{*this};
    uint32_t b=rows(branch,h);
    need(out,4*branch.bytes);
    if (mode!=Broadcast::Replicate) need(raw,4*branch.bytes);
    if (mode==Broadcast::Inject) need(scale,4*b*4);
    impl_->run(impl_->mhc_post_inject,{b*4*h},{mode==Broadcast::Replicate ? branch : raw,
               branch,mode==Broadcast::Inject ? scale : branch,out},{h,uint32_t(mode)});
}
void Kernels::mhc_post_norm(View raw, View branch, View scale, const Matrix& gamma,
                            View out, View normalized, uint32_t h) {
    Encoding guard{*this};
    uint32_t totalRows=rows(raw,h);
    check(totalRows%4==0,"HC post norm row count");
    uint32_t b=totalRows/4;
    check(gamma.flags==OFFSET_NORM && gamma.cols==4*h && (gamma.codec==Codec::BF16 || gamma.codec==Codec::FP32),"HC norm format");
    need(branch,size_t(b)*h*4);
    need(scale,size_t(totalRows)*4);
    need(gamma.data,rowBytes(gamma.codec,gamma.cols));
    need(out,raw.bytes);
    need(normalized,raw.bytes);
    if (h>=512) {
        size_t gAlign=gamma.codec==Codec::BF16 ? 8 : 16;
        bool aligned=(h%4==0) && raw.offset%16==0 && branch.offset%16==0 &&
                     out.offset%16==0 && normalized.offset%16==0 && gamma.data.offset%gAlign==0;
        impl_->run(impl_->mhc_post_norm_mw,groups(totalRows,1,256),
                   {raw,branch,scale,gamma.data,out,normalized},{h,codec(gamma),aligned ? 1u : 0u,0u});
        return;
    }
    impl_->run(impl_->mhc_post_norm,groups(totalRows),
               {raw,branch,scale,gamma.data,out,normalized},{h,codec(gamma)});
}
void Kernels::causal_conv4(const Matrix& w, View x, View ring, View y, uint32_t past,
                           uint32_t dilation, bool save, bool narrow, uint32_t slot) {
    Encoding guard{*this};
    check(w.cols==4 && (w.codec==Codec::BF16 || w.codec==Codec::FP32) && (dilation==1 || dilation==3),"conv geometry");
    uint32_t n=w.rows, b=rows(x,n);
    save ? batchSize(b) : prefillBatchSize(b);
    need(w.data,n*rowBytes(w.codec,4)); need(y,x.bytes);
    check(slot<16,"invalid ring slot");
    need(ring,std::max(save ? b : 1u,slot+1)*(dilation==1 ? 4 : 9)*n*(narrow ? 2 : 4));
    impl_->run(impl_->causal_conv4,{n},{x,w.data,ring,y},{n,b,past,save,dilation,codec(w),narrow,slot});
}
void Kernels::ple_hash(View ids, View sizes, View offsets, View out, View history,
                       uint32_t vocab, uint32_t eos, bool save, uint32_t slot) {
    Encoding guard{*this};
    uint32_t b=rows(ids,1);
    save ? batchSize(b) : prefillBatchSize(b);
    need(sizes,128); need(offsets,128); need(out,128*b); check(slot<16,"invalid ID history slot");
    need(history,16*std::max(save ? b : 1u,slot+1));
    impl_->run(impl_->ple_hash,groups(1),{ids,sizes,offsets,out,history},{vocab,eos,b,(slot<<1)|uint32_t(save)});
}
void Kernels::ple_decode(const ReadTicket& ticket, const Header& h, View out, uint32_t row) {
    Encoding guard{*this};
    check(h.role==Role::Ple && ticket.size()==16*h.recordStride && row<maxPrefillChunk,"PLE binding");
    need(out,(size_t(row)+1)*h.hidden*4);
    wait(ticket);
    ++impl_->pleInFlight;
    auto& t=*ticket.transfer_;
    impl_->run(impl_->ple_decode,{h.hidden},{{t.buffer,t.offset,t.bytes},{t.status,t.statusOffset,4},out},
               {h.hidden/16,h.recordStride,uint32_t(h.codec),row*h.hidden});
}
void Kernels::ple_decode(View staged, Codec c, View out, uint32_t row, uint32_t h) {
    Encoding guard{*this};
    check((c==Codec::PLE_I8 || c==Codec::PLE_Q4) && (h==256 || h==2048) && row<maxPrefillChunk,
          "resident PLE geometry");
    uint32_t stride=c==Codec::PLE_I8 ? sizeof(PleI8Row) : sizeof(PleQ4Row), valid=1;
    need(staged,16*stride); need(out,(row+1)*h*4);
    impl_->run(impl_->ple_decode,{h},{staged,upload(&valid,4),out},{h/16,stride,uint32_t(c),row*h});
}
const GpuRouteStats& Kernels::routeStats() const {
    check(impl_->flight.empty() && !impl_->cmd,"route counters still in use");
    return *impl_->routeCounters.data<GpuRouteStats>();
}
void Kernels::resetRouteStats() {
    check(impl_->flight.empty() && !impl_->cmd,"route counters still in use");
    std::memset(impl_->routeCounters.data<void>(),0,sizeof(GpuRouteStats));
}
void Kernels::moe_router_topk8(View logits, Routes routes, uint32_t batch, uint32_t experts,
                              uint32_t layer, Routes trace, MoeRouteConfig route) {
    Encoding guard{*this};
    prefillBatchSize(batch);
    validateRoute(route);
    check((experts==32 || experts==256) && (layer==UINT32_MAX || layer<41),"router geometry");
    need(logits,batch*experts*4); need(routes.ids,32*batch); need(routes.weights,32*batch);
    bool debug=trace.ids.bytes;
    if (debug) { need(trace.ids,32*batch); need(trace.weights,32*batch); }
    else trace=routes;
    uint32_t adaptiveBits=std::bit_cast<uint32_t>(route.adaptiveMass);
    impl_->run(impl_->moe_router_topk8,groups(batch),
               {logits,routes.ids,routes.weights,impl_->routeCounters,trace.ids,trace.weights},
               {experts,layer,uint32_t(debug),route.topK,std::min(route.adaptiveMinK,route.topK),
                adaptiveBits,0u,0u});
}
ExpertBinding Kernels::expert(const ReadTicket& t, const Header& h, uint32_t id) {
    Encoding guard{*this};
    check(h.role==Role::Routed && id<h.experts && t.size()==h.recordStride,"expert binding");
    size_t gu=h.intermediate*rowBytes(h.codec,h.hidden), down=h.hidden*rowBytes(h.codec,h.intermediate);
    View v{t.transfer_->buffer,t.transfer_->offset,t.transfer_->bytes};
    return {id,v.sub(0,gu),v.sub(gu,gu),v.sub(2*gu,down),t};
}

#ifdef Q4IOS_TESTING
// Exercise the real wait, argument-buffer status pointer and retirement
// failure without constructing an on-disk model or a staging ring.
ReadTicket Kernels::failedExpertTicket(View record) {
    need(record,4);
    auto t=std::make_shared<detail::Transfer>();
    t->buffer=record.buffer;
    t->offset=record.offset;
    t->bytes=record.bytes;
    t->fence=std::make_shared<detail::Fence>();
    t->available=impl_->ctx.event();
    t->generation=1;
    t->status=impl_->ctx.resident(page);
    t->publish(std::make_exception_ptr(std::runtime_error("injected cold expert failure")));
    return ReadTicket(std::move(t));
}
#endif

View Kernels::bindExperts(std::span<const ExpertBinding> bindings, Codec c, uint32_t h,
                          uint32_t i, uint32_t idLimit) {
    std::array<bool,257> seen{};
    for (const auto& e:bindings) {
        check(e.id<idLimit && e.id<seen.size() && !seen[e.id],"duplicate or invalid expert");
        seen[e.id]=true;
        if (e.ticket.size()) wait(e.ticket);
    }
    auto& p=*impl_;
    p.encoder();
    // Consecutive gate/up/down views usually occupy the same allocation.
    __unsafe_unretained id<MTLBuffer> previous=nil;
    uint64_t baseAddress=0;
    auto address=[&](const View& v, size_t bytes) {
        need(v,bytes);
        check(v.offset%16==0 || bytes==4,"unaligned argument buffer address");
        auto b=metal(v);
        if (b!=previous) {
            [p.enc useResource:b usage:MTLResourceUsageRead];
            baseAddress=b.gpuAddress;
            previous=b;
        }
        return baseAddress+v.offset;
    };
    auto table=p.reserve(bindings.size()*sizeof(ArgExpert));
    auto entries=table.data<ArgExpert>();
    size_t gu=i*rowBytes(c,h), down=h*rowBytes(c,i);
    for (const auto& e:bindings) {
        auto t=e.ticket.transfer_;
        uint64_t flag=t && !t->hot ? address({t->status,t->statusOffset,4},4) : 0;
        *entries++={address(e.gate,gu),address(e.up,gu),address(e.down,down),flag,e.id,0};
    }
    return table;
}

void Kernels::bindHotResources(std::span<const MetalBuffer> resources) {
    auto& p=*impl_;
    p.encoder();
    __unsafe_unretained id<MTLResource> chunk[64];
    NSUInteger nChunk=0;
    __unsafe_unretained id<MTLBuffer> prev=nil;
    for (const auto& buf:resources) {
        check(buf.impl_!=nullptr,"empty hot expert resource buffer");
        auto native=(__bridge id<MTLBuffer>)buf.native();
        if (native==prev) continue;
        prev=native;
        chunk[nChunk++]=native;
        if (nChunk==std::size(chunk)) {
            [p.enc useResources:chunk count:nChunk usage:MTLResourceUsageRead];
            nChunk=0;
        }
    }
    if (nChunk) [p.enc useResources:chunk count:nChunk usage:MTLResourceUsageRead];
}

void Kernels::expert_wave(std::span<const ExpertBinding> bindings, Codec c, const Dimensions& d,
                          View x, Routes routes, ExpertWork work, uint32_t batch, bool pinnedLayer) {
    Encoding guard{*this};
    batchSize(batch);
    check(!bindings.empty() && bindings.size()<=d.experts+1,"expert wave size");
    need(routes.ids,batch*32);
    const uint32_t h=d.h, i=d.intermediate, n=uint32_t(bindings.size());
    auto table=bindExperts(bindings,c,h,i,d.experts+1);
    auto& p=*impl_;
    const bool bucketed=batch>=4;
    if (bucketed) {
        uint32_t cap1=std::min(n,8*batch+1);
        uint32_t cap2=std::min(4*n,5*batch+1);
        auto map=p.reserve(64+16*size_t(cap1+cap2));
        auto slots1=map.sub(64,16*size_t(cap1));
        auto slots2=map.sub(64+16*size_t(cap1),16*size_t(cap2));
        uint32_t gSimds=i<=512 ? 2u : 4u, dSimds=h<=512 ? 2u : 4u;
        uint32_t gGroups1=(i+(gSimds*2u)-1)/(gSimds*2u);
        uint32_t dGroups1=(h+(dSimds*4u)-1)/(dSimds*4u);
        uint32_t gGroups2=gGroups1;
        uint32_t dGroups2=dGroups1;
        p.run(p.moe_map_bucketed,groups(1),{table,routes.ids,map,p.routeCounters},
              {batch,d.experts,n,cap1,gGroups1,dGroups1,gGroups2,dGroups2,pinnedLayer,0u,0u,0u});
        need(x,size_t(batch)*h*4);
        need(work.hidden,size_t(batch)*i*9*4);
        need(work.branches,size_t(batch)*h*9*4);
        p.run(p.compactMoe(false,false,uint32_t(c)),groups(gGroups1,1,32*gSimds),
              {x,work.hidden,table,slots1},{h,i,i,0,batch,1},0,map.sub(0,16));
        p.run(p.compactMoe(false,true,uint32_t(c)),groups(gGroups2,1,32*gSimds),
              {x,work.hidden,table,slots2},{h,i,i,0,batch,1},0,map.sub(32,16));
        p.run(p.compactMoe(true,false,uint32_t(c)),groups(dGroups1,1,32*dSimds),
              {work.hidden,work.branches,table,slots1},{i,h,h,0,batch,2},0,map.sub(16,16));
        p.run(p.compactMoe(true,true,uint32_t(c)),groups(dGroups2,1,32*dSimds),
              {work.hidden,work.branches,table,slots2},{i,h,h,0,batch,2},0,map.sub(48,16));
    } else {
        // Full tables need at most 8*B distinct routes plus shared. Small
        // demand waves already contain selected experts and use direct grids.
        bool compact=n>=d.experts || n>8*batch+1;
        uint32_t capacity=compact ? std::min(n,8*batch+1) : n;
        // Two padded indirect grids, then one uint4 per active assignment.
        auto map=p.reserve(32+16*capacity);
        auto slots=map.sub(32,16*capacity);
        p.run(p.moe_map,groups(1),{table,routes.ids,map,p.routeCounters},
              {batch,d.experts,n,compact,MatGrid(i,batch,true).groupsX,MatGrid(h,batch,false).groupsX,pinnedLayer});
        p.mat({bindings[0].gate,c,i,h},x,work.hidden,batch,1,0,i,n,table,slots,
              compact ? map.sub(0,16) : View{});
        p.mat({bindings[0].down,c,h,i},work.hidden,work.branches,batch,2,0,h,n,table,slots,
              compact ? map.sub(16,16) : View{});
    }
#ifdef Q4IOS_TESTING
    if (test::onExpert) for (const auto& e:bindings) test::onExpert(e.id);
#endif
}

HotWavePlan Kernels::probeHotExperts(View hotLayerTable, View routeIds, uint32_t batch,
                                     const Dimensions& d, Codec routedCodec, bool includeShared,
                                     bool pinnedLayer, uint32_t budgetLimit, uint32_t budgetUsed) {
    Encoding guard{*this};
    batchSize(batch);
    check(d.experts && d.experts<=256,"hot probe expert count");
    check(d.h && d.h<=8192 && d.h%4==0 && d.intermediate && d.intermediate<=8192 &&
          d.intermediate%4==0,"hot probe dimensions");
    (void)rowBytes(routedCodec,d.h);
    (void)rowBytes(routedCodec,d.intermediate);
    const uint32_t n=d.experts+uint32_t(includeShared);
    check(hotLayerTable.offset%8==0,"unaligned hot expert table");
    need(hotLayerTable,size_t(n)*sizeof(HotExpertSlot));
    need(routeIds,size_t(batch)*32);
    auto& p=*impl_;
    auto probe=p.reserve(sizeof(ProbeResult));
    if (batch>=4) {
        const uint32_t cap1=std::min(n,8*batch+1);
        const uint32_t cap2=std::min(4*n,5*batch+1);
        auto map=p.reserve(64+16*size_t(cap1+cap2));
        const uint32_t gSimds=d.intermediate<=512 ? 2u : 4u, dSimds=d.h<=512 ? 2u : 4u;
        const uint32_t gGroups=(d.intermediate+(gSimds*2u)-1)/(gSimds*2u);
        const uint32_t dGroups=(d.h+(dSimds*4u)-1)/(dSimds*4u);
        p.run(p.moe_probe_hot_bucketed,groups(1),{hotLayerTable,routeIds,map,probe,p.routeCounters},
              {batch,d.experts,uint32_t(includeShared),cap1,gGroups,dGroups,gGroups,dGroups,
               uint32_t(pinnedLayer),budgetLimit,budgetUsed,0u});
        return {probe,hotLayerTable,map,d,routedCodec,batch,cap1,cap2,includeShared};
    }
    const uint32_t cap1=std::min(n,8*batch+1);
    auto map=p.reserve(32+16*size_t(cap1));
    p.run(p.moe_probe_hot,groups(1),{hotLayerTable,routeIds,map,probe,p.routeCounters},
          {batch,d.experts,uint32_t(includeShared),MatGrid(d.intermediate,batch,true).groupsX,
           MatGrid(d.h,batch,false).groupsX,uint32_t(pinnedLayer),budgetLimit,budgetUsed});
    return {probe,hotLayerTable,map,d,routedCodec,batch,cap1,0u,includeShared};
}

void Kernels::dispatchHotWave(const HotWavePlan& plan, View x, ExpertWork work,
                              std::span<const MetalBuffer> resources) {
    Encoding guard{*this};
    batchSize(plan.batch);
    const uint32_t h=plan.dims.h, i=plan.dims.intermediate, b=plan.batch;
    const uint32_t n=plan.dims.experts+uint32_t(plan.includeShared);
    check(h && h<=8192 && h%4==0 && i && i<=8192 && i%4==0 && plan.dims.experts &&
          plan.dims.experts<=256,"hot wave dimensions");
    check(x.offset%16==0 && work.hidden.offset%16==0 && plan.table.offset%8==0,"unaligned hot wave");
    need(x,size_t(b)*h*4);
    need(work.hidden,size_t(b)*i*9*4);
    need(work.branches,size_t(b)*h*9*4);
    need(plan.table,size_t(n)*sizeof(HotExpertSlot));
    auto& p=*impl_;
    bindHotResources(resources);
    if (b>=4) {
        need(plan.map,64+16*size_t(plan.cap1+plan.cap2));
        auto slots1=plan.map.sub(64,16*size_t(plan.cap1));
        auto slots2=plan.map.sub(64+16*size_t(plan.cap1),16*size_t(plan.cap2));
        const uint32_t gSimds=i<=512 ? 2u : 4u, dSimds=h<=512 ? 2u : 4u;
        const uint32_t gGroups=(i+(gSimds*2u)-1)/(gSimds*2u);
        const uint32_t dGroups=(h+(dSimds*4u)-1)/(dSimds*4u);
        p.run(p.compactMoe(false,false,uint32_t(plan.codec)),groups(gGroups,1,32*gSimds),
              {x,work.hidden,plan.table,slots1},{h,i,i,0,b,1},0,plan.map.sub(0,16));
        p.run(p.compactMoe(false,true,uint32_t(plan.codec)),groups(gGroups,1,32*gSimds),
              {x,work.hidden,plan.table,slots2},{h,i,i,0,b,1},0,plan.map.sub(32,16));
        p.run(p.compactMoe(true,false,uint32_t(plan.codec)),groups(dGroups,1,32*dSimds),
              {work.hidden,work.branches,plan.table,slots1},{i,h,h,0,b,2},0,plan.map.sub(16,16));
        p.run(p.compactMoe(true,true,uint32_t(plan.codec)),groups(dGroups,1,32*dSimds),
              {work.hidden,work.branches,plan.table,slots2},{i,h,h,0,b,2},0,plan.map.sub(48,16));
    } else {
        need(plan.map,32+16*size_t(plan.cap1));
        auto slots=plan.map.sub(32,16*size_t(plan.cap1));
        MatGrid gGrid(i,b,true), dGrid(h,b,false);
        p.run(p.matrix(1,uint32_t(plan.codec),b,gGrid.per),groups(gGrid.groupsX,1,32*gGrid.simds),
              {plan.table,x,work.hidden,plan.table,slots},{h,i,i,0,b,1},0,plan.map.sub(0,16));
        p.run(p.matrix(2,uint32_t(plan.codec),b,dGrid.per),groups(dGrid.groupsX,1,32*dGrid.simds),
              {plan.table,work.hidden,work.branches,plan.table,slots},{i,h,h,0,b,2},0,plan.map.sub(16,16));
    }
}
void Kernels::moe_fused_experts_swiglu(ExpertWork w, Routes r, View gate, ExpertOutput out,
                                      uint32_t b, uint32_t h, bool needDebugOutputs) {
    Encoding guard{*this};
    prefillBatchSize(b);
    need(w.branches,9*b*h*4); need(r.weights,32*b); need(gate,4*b);
    if (!needDebugOutputs) out.routed=out.shared=out.output;
    for (auto v:{out.routed,out.shared,out.output}) need(v,b*h*4);
    impl_->run(impl_->moe_fused_experts_swiglu,{h,b},
               {w.branches,r.weights,gate,out.routed,out.shared,out.output},{h,needDebugOutputs});
}
void Kernels::swigluMul(View gate, View up, View out, uint32_t count) {
    Encoding guard{*this};
    for (const auto& v:{gate,up,out}) need(v,size_t(count)*4);
    impl_->run(impl_->lazy(impl_->swiglu,"swiglu_mul"),{count},{gate,up,out});
}

void Kernels::moePrefillCombine(View routedBranches, View sharedOut, Routes routes, View sharedGate,
                                ExpertOutput out, uint32_t batch, uint32_t h, bool needDebugOutputs) {
    Encoding guard{*this};
    prefillBatchSize(batch);
    check(h && h<=8192,"prefill combine width");
    size_t bytes=size_t(batch)*h*4;
    need(routedBranches,8*bytes);
    need(sharedOut,bytes);
    need(routes.weights,batch*32);
    need(sharedGate,batch*4);
    if (!needDebugOutputs) out.routed=out.shared=out.output;
    for (const auto& v:{out.routed,out.shared,out.output}) need(v,bytes);
    impl_->run(impl_->lazy(impl_->prefillCombine,"moe_prefill_combine"),{h,batch},
               {routedBranches,sharedOut,routes.weights,sharedGate,out.routed,out.shared,out.output},
               {h,needDebugOutputs});
}

GroupedWavePlan Kernels::sortAndProbeGroupedExperts(View hotLayerTable, View routeIds, uint32_t batch,
                                                    const Dimensions& d, Codec routedCodec, bool pinnedLayer,
                                                    uint32_t gemmThreshold, uint32_t tileM) {
    Encoding guard{*this};
    GroupedGrid grid(d,routedCodec,batch,tileM);
    check(gemmThreshold && !(hotLayerTable.offset%8),"invalid grouped probe parameters");
    need(hotLayerTable,size_t(d.experts)*sizeof(HotExpertSlot));
    need(routeIds,size_t(batch)*32);
    auto& p=*impl_;
    auto probe=p.reserve(sizeof(GroupedProbeResult));
    auto pairs=p.reserve(batch*32);
    auto large=GroupedGrid::capacity(d.experts,batch,tileM);
    auto small=GroupedGrid::capacity(d.experts,batch,4);
    auto map=p.reserve(64+sizeof(GroupedTile)*(large+small));
    p.run(p.lazy(p.groupedProbe,"moe_grouped_sort_probe"),groups(1,1,256),
          {hotLayerTable,routeIds,pairs,map,probe,p.routeCounters},
          {batch,d.experts,gemmThreshold,tileM,large,pinnedLayer,
           grid.gemmGate,grid.gemmDown,grid.smallGate,grid.smallDown});
    return {probe,hotLayerTable,pairs,map,d,routedCodec,batch,large,small,gemmThreshold,tileM};
}

void Kernels::dispatchGroupedHotWave(const GroupedWavePlan& plan, View x, View groupedHidden,
                                     View routedBranches, std::span<const MetalBuffer> resources) {
    Encoding guard{*this};
    GroupedGrid grid(plan.dims,plan.codec,plan.batch,plan.tileM);
    const auto e=plan.dims.experts;
    check(!(plan.table.offset%8) && !(plan.map.offset%16) &&
          plan.maxGemmTiles==GroupedGrid::capacity(e,plan.batch,plan.tileM) &&
          plan.maxSmallTiles==GroupedGrid::capacity(e,plan.batch,4),"invalid grouped hot plan");
    need(plan.table,size_t(e)*sizeof(HotExpertSlot));
    size_t large=plan.maxGemmTiles*sizeof(GroupedTile), small=plan.maxSmallTiles*sizeof(GroupedTile);
    need(plan.map,64+large+small);
    bindHotResources(resources);
    impl_->groupedWave(grid,plan.dims,plan.codec,plan.batch,plan.tileM,x,plan.sortedPairs,
                       groupedHidden,routedBranches,plan.table,
                       plan.map.sub(64,large),plan.map.sub(64+large,small),plan.map);
}

void Kernels::dispatchGroupedWave(std::span<const ExpertBinding> bindings, Codec c, const Dimensions& d,
                                  View x, View sortedPairs, View groupedHidden, View routedBranches,
                                  std::span<const GroupedTile> gemmTiles, std::span<const GroupedTile> smallTiles,
                                  uint32_t batch, uint32_t tileM) {
    Encoding guard{*this};
    GroupedGrid grid(d,c,batch,tileM);
    check(!bindings.empty() && bindings.size()<=d.experts,"grouped expert wave size");
    auto tiles=[&](std::span<const GroupedTile> list, uint32_t step) -> View {
        if (list.empty()) return {};
        check(list.size()<=batch*8,"too many grouped tiles");
        for (const auto& t:list)
            check(t.tableIdx<bindings.size() && t.count && t.count<=step && t.count<=batch*8 &&
                  t.startIdx<=batch*8-t.count,"invalid grouped tile");
        return upload(list.data(),list.size_bytes());
    };
    auto large=tiles(gemmTiles,tileM), small=tiles(smallTiles,4);
    auto table=bindExperts(bindings,c,d.h,d.intermediate,d.experts);
    impl_->groupedWave(grid,d,c,batch,tileM,x,sortedPairs,groupedHidden,routedBranches,table,large,small);
#ifdef Q4IOS_TESTING
    if (test::onExpert) for (const auto& e:bindings) test::onExpert(e.id);
#endif
}

static void checkGdnShape(uint32_t d, uint32_t seqLen) {
    check((d==16 || d==128) && seqLen,"GDN prefill geometry");
}
size_t Kernels::gdnChunkwiseScratchBytes(uint32_t d, uint32_t seqLen) {
    checkGdnShape(d,seqLen);
    const size_t chunks=1+(seqLen-1)/32;
    return chunks*32*32*(2*d+32)*sizeof(float); // U, W, M including the padded tail
}
static void checkGdn(const View& q, const View& k, const View& v, const View& beta, const View& g,
                     const View& prevState, const View& outState, const View& y, uint32_t d, uint32_t seqLen) {
    checkGdnShape(d,seqLen);
    const size_t heads=size_t(seqLen)*32;
    for (auto x:{&q,&k,&v,&y}) need(*x,heads*d*4);
    need(beta,heads*4); need(g,heads*4);
    need(prevState,32*d*d*4); need(outState,32*d*d*4);
    check(!((v.offset|prevState.offset|outState.offset|y.offset)&15),"unaligned GDN view");
}
void Kernels::gatedDeltanetPrefill(View q, View k, View v, View beta, View g, View prevState,
                                   View outState, View y, uint32_t d, uint32_t seqLen,
                                   View scratch, bool forceChunkwise) {
    Encoding guard{*this};
    checkGdn(q,k,v,beta,g,prevState,outState,y,d,seqLen);
    auto& p=*impl_;
    if (!forceChunkwise && !useChunkwiseGdn(d,seqLen)) {
        p.run(seqLen==1 ? p.gated_deltanet_step : p.gated_deltanet_prefill,groups(d/4,32),
              {q,k,v,beta,g,outState,y,prevState},{d,seqLen,0,UINT32_MAX});
        return;
    }
    const auto bytes=gdnChunkwiseScratchBytes(d,seqLen);
#ifdef Q4IOS_TESTING
    if (test::onGdnChunkwise) test::onGdnChunkwise(d,seqLen,scratch);
#endif
    if (!scratch.bytes) scratch=p.scratch(p.gdnScratch,bytes);
    need(scratch,bytes);
    const uint32_t chunks=1+(seqLen-1)/32;
    const size_t block=size_t(chunks)*32*32*d*4;
    auto u=scratch.sub(0,block), w=scratch.sub(block,block), m=scratch.sub(2*block,bytes-2*block);
    p.run(p.gdn_wy_prep_c32,groups(chunks,32,128),{q,k,v,beta,g,u,w,m},{d,seqLen});
    p.run(d==128 ? p.gdn_wy_recur_c32 : p.gdn_wy_recur_c32_d16,
          d==128 ? groups(4,32,256) : groups(1,32,64),
          {q,k,g,u,w,m,prevState,outState,y},{seqLen});
}
#ifdef Q4IOS_TESTING
void Kernels::gatedDeltanetPrefillSerial(View q, View k, View v, View beta, View g, View prevState,
                                         View outState, View y, uint32_t d, uint32_t seqLen) {
    Encoding guard{*this};
    checkGdn(q,k,v,beta,g,prevState,outState,y,d,seqLen);
    impl_->run(impl_->gated_deltanet_prefill,groups(d/4,32),
               {q,k,v,beta,g,outState,y,prevState},{d,seqLen,0,UINT32_MAX});
}
#endif
void Kernels::mrope_angles(View positions, View angles, uint32_t r) {
    Encoding guard{*this};
    check(r==8 || r==64,"rotary width");
    need(angles,rows(positions,3)*r*4);
    impl_->run(impl_->mrope_angles,{r/2,rows(positions,3)},{positions,angles},{r});
}
// Return the padded row stride. Tests time this dispatch separately from the bitonic sort.
uint32_t Kernels::indexScore(const View& q, const View& pooled, const View& scores, const Dimensions& d,
                             uint32_t past, uint32_t b, bool narrow) {
    Encoding guard{*this};
    check(b && past<=UINT32_MAX-b,"index score length");
    uint32_t count=(past+b)/4, stride=std::max(count,1u);
    need(scores,size_t(b)*stride*4);
    if (count) {
        need(q,size_t(b)*4*d.indexDim()*4); need(pooled,size_t(count)*d.indexDim()*(narrow ? 2 : 4));
        bool aligned=d.indexDim()%128==0 && q.offset%16==0 && pooled.offset%(narrow ? 8 : 16)==0;
        impl_->run(impl_->index_score,groups(count,b),{q,pooled,scores},
                   {d.indexDim(),stride,past,uint32_t(narrow) | (aligned ? 2u : 0u)});
    }
    return stride;
}
void Kernels::index_topk(View q, View pooled, View scores, View sel, const Dimensions& d,
                         uint32_t past, uint32_t b, bool narrow, bool computeScores) {
    Encoding guard{*this};
    check(b && past<=UINT32_MAX-b,"index selection length");
    check(d.budget==8 || d.budget==2048,"index budget");
    need(sel,size_t(b)*(d.budget+3)*4);
    const bool score=computeScores || (past+b)/4>d.budget/4;
    auto stride=score ? indexScore(q,pooled,scores,d,past,b,narrow) : 0u;
    impl_->run(impl_->index_topk,groups(b,1,d.budget==8 ? 32 : 256),
               {score ? scores : sel,sel},{past,d.budget,stride,0});
}
void Kernels::attention(View q, View gates, const AttentionState& state, View selection,
                        View attended, View gated, const Dimensions& d, uint32_t b,
                        uint32_t activeSlots, uint32_t causalPast) {
    Encoding guard{*this};
    check(b && (d.head()==32 || d.head()==256) && d.budget && d.budget<=UINT32_MAX-3,
          "attention geometry");
    for (auto v:{q,gates,attended,gated}) need(v,size_t(b)*16*d.head()*4);
    if (canUseFlashCausalAttention(q,gates,state,attended,gated,d,b,causalPast)) {
        const size_t bytes=size_t(causalPast+b)*2*d.head()*(state.narrow ? 2 : 4);
        need(state.keys,bytes);
        need(state.values,bytes);
        impl_->run(impl_->qsa_flash_causal_prefill,groups((b+1)/2,2,256),
                   {q,gates,state.keys,state.values,attended,gated},{b,causalPast,state.narrow,0});
        return;
    }
    need(selection,size_t(b)*(d.budget+3)*4);
    const bool aligned=alignedAttention(q,gates,state,attended,gated,d);
    const uint32_t active=activeSlots ? std::min(activeSlots,d.budget) : d.budget;
    const uint32_t slots=active+3;
    const bool fixedChunk=d.head()==256 && b<=16;
    uint32_t splits=1;
    if (fixedChunk) {
        // Decode and verification must reduce each row in the same order.
        // Give the incomplete group of four its own final split.
        splits=(active+63u)/64u+1u;
    } else if (d.head()==256 && slots>=64) {
        // Two KV groups per query. Keep at least 32 slots per split.
        const uint32_t targetGroups=slots>=512 ? 96u : 32u;
        const uint32_t baseGroups=2u*b;
        if (baseGroups<targetGroups) {
            const uint32_t want=(targetGroups+baseGroups-1u)/baseGroups;
            const uint32_t maxBySlots=std::max(1u,slots/32u);
            splits=std::min({want,maxBySlots,32u});
        }
    }
    // A single pass targets the two final outputs. Split passes use the same
    // bindings for unnormalized O and the (maximum, denominator) pair.
    View out=attended, aux=gated;
    if (splits>1) {
        const size_t rows=b*16*splits, bytes=rows*d.head()*4;
        auto scratch=impl_->scratch(impl_->qsaScratch,bytes+rows*8);
        out=scratch.sub(0,bytes);
        aux=scratch.sub(bytes,rows*8);
    }
    const size_t tileBytes=2*8*d.head()*(aligned && state.narrow ? sizeof(uint16_t) : sizeof(float));
    const uint32_t flags=uint32_t(state.narrow) | (aligned ? 2u : 0u) | (fixedChunk ? 4u : 0u);
    impl_->run(impl_->qsa_gqa8_split,groups(b,2*splits,256),
               {q,gates,state.keys,state.values,selection,out,aux},
               {d.head(),d.budget,active,splits,flags},tileBytes);
    if (splits>1)
        impl_->run(impl_->qsa_gqa8_combine,groups(b*16,1,32),
                   {out,aux,gates,attended,gated},{splits,aligned});
}

uint64_t Cache::singleKeyBytes(Dimensions d, uint32_t capacity, bool narrow) {
    return up(size_t(capacity)*2*d.head()*(narrow ? 2 : 4),page);
}
uint64_t Cache::kvBytes(Dimensions d, uint32_t capacity, bool draft, bool narrow) {
    auto pooled=up(size_t(std::max(1u,capacity/4))*d.indexDim()*(narrow ? 2 : 4),page);
    return (draft ? 1ull : uint64_t(d.layers/4))*(2*singleKeyBytes(d,capacity,narrow)+pooled);
}

Cache::Cache(const MetalContext& m, Dimensions d, uint32_t capacity, bool draft, uint32_t width, bool narrow)
    : dims_(d),draft_(draft),narrow_(narrow),capacity_(capacity),width_(width),history_{d.eos,d.eos} {
    batchSize(width);
    check(capacity && capacity<=UINT32_MAX/(8*d.head()),"invalid cache capacity");
    width=activeWidth();
    auto tensor=[&](size_t n) { return allocate(m,4*n); };
    auto history=[&](size_t n) { return allocate(m,(narrow ? 2 : 4)*n); };
    uint32_t dim=d.indexDim(), tail=3*(dim+d.rotary());
    if (!draft) {
        gdn_.resize(d.layers);
        for (uint32_t i=0;i<d.layers;++i) if (i%4!=3)
            gdn_[i]={history(width*4*d.wide()),tensor(width*32*dim*dim)};
        ple_={history(width*9*d.wide()),tensor(width*4)};
        std::fill_n(ple_.ids.data<uint64_t>(),2,d.eos);
    } else draftTail_=tensor(tail);
    for (uint32_t i=0;i<(draft ? 1 : d.layers/4);++i) {
        size_t kv=size_t(capacity)*2*d.head();
        qsa_.push_back({history(kv),history(kv),history(std::max(1u,capacity/4)*dim),
                        tensor((draft ? 1 : width)*tail),narrow});
    }
}

void Cache::resizeCapacity(const MetalContext& m, uint32_t newCapacity) {
    check(newCapacity && newCapacity>=length_ && newCapacity<=UINT32_MAX/(8*dims_.head()),
          "invalid cache capacity");
    // A failed growth can leave some larger tensors even when the old
    // capacity was the initial tier. Let resetCache repair that layout.
    if (newCapacity==capacity_ && !resizeIncomplete_) return;
    const size_t elem=narrow_ ? 2 : 4;
    const size_t kvRow=2*dims_.head()*elem, poolRow=dims_.indexDim()*elem;
    const size_t kvCopy=length_*kvRow, poolCopy=(length_/4)*poolRow;
    // Release each old buffer before allocating the next. Only complete
    // groups are pooled. The unfinished group lives in the recurrent tail.
    auto replace=[&](View& old,size_t newBytes,size_t copyBytes) {
        @autoreleasepool {
            auto next=allocate(m,newBytes);
            if (copyBytes) std::memcpy(next.data<void>(),old.data<void>(),copyBytes);
            old=std::move(next);
            resizeIncomplete_=true;
        }
    };
    for (auto& a:qsa_) {
        replace(a.keys,newCapacity*kvRow,kvCopy);
        replace(a.values,newCapacity*kvRow,kvCopy);
        replace(a.pooled,std::max(1u,newCapacity/4)*poolRow,poolCopy);
    }
    capacity_=newCapacity;
    resizeIncomplete_=false;
}

template<class F> void Cache::snapshotSlices(F visit) const {
    auto slice=[&](View v,uint32_t layer=UINT32_MAX) {
        auto data=live(v);
        visit(data.data<void>(),data.bytes,layer);
    };
    if (draft_) {
        visit(qsa_[0].tail.data<void>(),qsa_[0].tail.bytes,UINT32_MAX);
        return;
    }
    for (uint32_t i=0;i<gdn_.size();++i) if (gdn_[i].ssm.bytes) {
        slice(gdn_[i].ring);
        slice(gdn_[i].ssm,i);
    }
    slice(ple_.ring);
    slice(ple_.ids);
    for (const auto& a:qsa_) slice(a.tail);
}
size_t Cache::snapshotBytes() const {
    size_t total=0;
    snapshotSlices([&](void*,size_t n,uint32_t) { total+=n; });
    return total;
}
void Cache::saveSnapshot(std::span<std::byte> dst) const {
    check(dst.size()==snapshotBytes() && !batch_,"invalid cache snapshot");
    snapshotSlices([&](const void* data,size_t n,uint32_t layer) {
        if (layer!=UINT32_MAX && !restoredSsm_.empty()) data=restoredSsm_[layer].data<void>();
        std::memcpy(dst.data(),data,n);
        dst=dst.subspan(n);
    });
}
void Cache::restoreSnapshot(std::span<const std::byte> src, uint32_t length,
                            std::array<uint32_t,2> history, int32_t ropeDelta, View backing) {
    check(src.size()==snapshotBytes() && length<=capacity_,"invalid cache snapshot restore");
    slot_=batch_=0;
    journals_.clear();
    restoredSsm_.clear();
    if (backing.bytes) {
        need(backing,src.size());
        check(backing.bytes==src.size() && backing.data<void>()==src.data(),"invalid snapshot backing");
        restoredSsm_.resize(gdn_.size());
    }
    snapshotSlices([&](void* data,size_t n,uint32_t layer) {
        if (layer!=UINT32_MAX && backing.bytes) restoredSsm_[layer]=backing.sub(backing.bytes-src.size(),n);
        else std::memcpy(data,src.data(),n);
        src=src.subspan(n);
    });
    length_=length;
    ropeDelta_=ropeDelta;
    bookmark_=UINT32_MAX;
    feedback_={};
    history_=history;
}

size_t Cache::kvPrefixBytes(uint32_t length) const {
    check(length<=capacity_,"KV prefix exceeds capacity");
    const size_t elem=narrow_ ? 2 : 4;
    const size_t kvRow=2*dims_.head()*elem, poolRow=dims_.indexDim()*elem;
    return qsa_.size()*(2*size_t(length)*kvRow+size_t(length/4)*poolRow);
}
static void visitKvRows(std::span<const AttentionState> layers, Dimensions d, bool narrow,
                        uint32_t length, const auto& visit) {
    const size_t elem=narrow ? 2 : 4;
    const size_t kv=size_t(length)*2*d.head()*elem, pool=size_t(length/4)*d.indexDim()*elem;
    for (const auto& a:layers) {
        if (kv) {
            visit(a.keys.data<void>(),kv);
            visit(a.values.data<void>(),kv);
        }
        if (pool) visit(a.pooled.data<void>(),pool);
    }
}
void Cache::visitKvPrefixSlices(uint32_t length, const std::function<void(void*,size_t)>& visit) {
    check(!batch_ && length<=capacity_,"invalid KV prefix restore");
    visitKvRows(qsa_,dims_,narrow_,length,visit);
}
void Cache::visitKvPrefixSlices(uint32_t length, const std::function<void(const void*,size_t)>& visit) const {
    check(!batch_ && length<=length_,"invalid KV prefix");
    visitKvRows(qsa_,dims_,narrow_,length,visit);
}
void Cache::saveKvPrefix(std::span<std::byte> dst, uint32_t length) const {
    check(dst.size()==kvPrefixBytes(length),"invalid KV prefix size");
    visitKvPrefixSlices(length,[&](const void* data,size_t n) {
        std::memcpy(dst.data(),data,n);
        dst=dst.subspan(n);
    });
}
void Cache::restoreKvPrefix(std::span<const std::byte> src, uint32_t length) {
    check(src.size()==kvPrefixBytes(length),"invalid KV prefix size");
    visitKvPrefixSlices(length,[&](void* data,size_t n) {
        std::memcpy(data,src.data(),n);
        src=src.subspan(n);
    });
}

void Cache::reset() {
    restoredSsm_.clear();
    slot_=length_=batch_=0;
    journals_.clear();
    replayPeak_=0;
    ropeDelta_=0;
    bookmark_=UINT32_MAX;
    feedback_={};
    history_={dims_.eos,dims_.eos};
    // Append-only KV and pooled keys are hidden by length. Only clear the
    // live recurrent slots. Each checkpoint is written before it can be read.
    auto clear=[&](View v) { std::memset(v.data<void>(),0,v.bytes/activeWidth()); };
    for (auto& g:gdn_) if (g.ssm.bytes) { clear(g.ssm); clear(g.ring); }
    if (!draft_) {
        clear(ple_.ring);
        std::fill_n(ple_.ids.data<uint64_t>(),2,dims_.eos);
    }
    for (auto& a:qsa_) std::memset(a.tail.data<void>(),0,a.tail.bytes/activeWidth());
}

View Cache::working(View v) const {
    size_t n=v.bytes/activeWidth();
    return v.sub((activeWidth()-1-slot_)*n,n);
}

// Only the tiny index tails, PLE ring and token IDs use the original
// per-row journal. The GPU writes the final state at row zero.
View Cache::journal(Kernels& gpu, View v, uint32_t b, bool seed) {
    auto input=live(v);
    auto rows=gpu.impl_->reserve(input.bytes*b);
    if (seed) gpu.copy(input,rows.sub(0,input.bytes));
    journals_.push_back({rows,working(v),b});
    return rows;
}

void Cache::commitJournals(Kernels& gpu, uint32_t kept) {
    for (auto& [rows,out,width]:journals_) gpu.copy(rows.sub((kept%width)*out.bytes,out.bytes),out);
}

void Cache::recurrence(Kernels& gpu, uint32_t layer, const StepInputs& in, StepWork w,
                       uint32_t b, uint32_t past, GdnState out, View gdnScratch) {
    const auto& state=gdn_[layer];
    auto ring=live(state.ring);
    if (out.ring.data<void>()!=ring.data<void>()) gpu.copy(ring,out.ring);
    gpu.causal_conv4(in.conv,in.qkv.sub(0,size_t(b)*dims_.wide()*4),out.ring,w.conv,past,1,false,narrow_);
    const auto d=dims_.indexDim();
    auto& p=*gpu.impl_;
    p.run(p.gdn_prepare,groups(b*32),{w.conv,in.a,in.beta,in.log.data,in.dt.data,w.q,w.k,w.v,w.beta,w.decay},
          {d,codec(in.log)});
    auto previous=restoredSsm_.empty() ? live(state.ssm) : restoredSsm_[layer];
    if (useChunkwiseGdn(d,b)) {
        gpu.gatedDeltanetPrefill(w.q,w.k,w.v,w.beta,w.decay,previous,out.ssm,w.y,d,b,gdnScratch);
        return;
    }
    p.run(b==1 ? p.gated_deltanet_step : p.gated_deltanet_prefill,groups(d/4,32),
          {w.q,w.k,w.v,w.beta,w.decay,out.ssm,w.y,previous},{d,b,0,UINT32_MAX});
}

View Cache::crop(Kernels& gpu, uint32_t kept) {
    Encoding guard{gpu};
    check(!draft_ && batch_ && kept<=batch_,"invalid verification crop");
    const auto past=length_-batch_;
    const auto originalBatch=steps_.front().writtenBatch;
    const bool replay=kept<originalBatch || activeWidth()==1;
    if (replay) slot_=activeWidth()-1-slot_; // return to the immutable base
    if (kept && replay) {
        // Only one layer of scratch is needed. A suffix-only trial on a
        // one-slot model also replays a full acceptance into its live slot.
        const size_t heads=kept*32*dims_.indexDim(), scalars=kept*32;
        auto scratch=gpu.impl_->reserve((6*heads+2*scalars)*4);
        auto part=[&](size_t n) {
            auto v=scratch.sub(0,n*4);
            scratch=scratch.sub(n*4,scratch.bytes-n*4);
            return v;
        };
        StepWork work{part(2*heads),part(heads),part(heads),part(heads),part(scalars),part(scalars),part(heads)};
        for (uint32_t i=0;i<gdn_.size();++i)
            if (gdn_[i].ssm.bytes && (activeWidth()==1 || kept<steps_[i].writtenBatch))
                recurrence(gpu,i,steps_[i],work,kept,past,{working(gdn_[i].ring),working(gdn_[i].ssm)});
        if (kept<batch_ || activeWidth()==1) commitJournals(gpu,kept);
        slot_=activeWidth()-1-slot_;
    }
    if (kept) restoredSsm_.clear();
    length_=past+kept;
    history_=kept ? saved_[kept-1] : baseHistory_;
    batch_=0;
    journals_.clear();
    size_t row=dims_.wide()*4;
    return kept ? feedback_.sub((kept-1)*row,row) : View{};
}
void Cache::bookmarkDraft(Kernels& gpu) {
    Encoding guard{gpu};
    check(draft_,"draft bookmark on target");
    gpu.copy(qsa_[0].tail,draftTail_);
    bookmark_=length_;
}
void Cache::restoreDraft(Kernels& gpu) {
    Encoding guard{gpu};
    check(draft_ && bookmark_<=length_,"no draft bookmark");
    gpu.copy(draftTail_,qsa_[0].tail);
    length_=bookmark_;
    bookmark_=UINT32_MAX;
}

// Resolve names and split-slab geometry once. Only tracing needs the
// prefixes after construction. A projection never joins a large matrix.
struct Decoder::Projection {
    uint32_t rows=0, cols=0;
    std::vector<Matrix> parts;
};
struct Decoder::Mixer {
    std::string prefix;
    Matrix gamma;
    Projection down, up, injection;
};
struct Decoder::Parameters {
    // Attribute a forecast to its destination. The next router still decides
    // every demand read. Sample an unprofitable layer every eighth visit.
    struct Forecast {
        float cold=.25f, useful=.5f;
        uint32_t visits=0;
        uint64_t joined=0;
        size_t issued=0;
        bool due() {
            ++visits;
            return (cold>=.04f && useful>=1.f/3) || visits%8==0;
        }
        void observe(uint32_t coldCount, uint32_t uniqueCount, uint64_t totalUseful) {
            if (uniqueCount) cold+=(float(coldCount)/uniqueCount-cold)/8;
            if (issued) {
                useful+=(float(totalUseful-joined)/issued-useful)/8;
                issued=0;
            }
        }
    };
    struct Layer {
        Forecast forecast;
        std::string prefix;
        Mixer attention, mlp;
        struct {
            Projection qkv, z, a, b, out;
            Matrix conv, log, dt, gamma;
        } gdn;
        struct {
            Projection q, k, v, qk, out;
            Matrix qNorm, kNorm, iqNorm, ikNorm;
        } qsa;
        Projection router, sharedGate;
        ExpertBinding shared;
        Codec sharedCodec;
    };
    std::vector<Layer> layers;
    struct {
        Matrix sizes, offsets, keyNorm, queryNorm, convNorm, conv;
        Projection key, value;
    } ple;
    Projection embedding, head, fcEmbedding, fcHidden;
    Codec embeddingCodec;
    Matrix embeddingNorm, hiddenNorm;
    Mixer targetMix, draftMix;
};

Decoder::Decoder(Kernels& g, Arena& a, const ModelFiles& f, const ResidentCoreLoader& core,
                 ExpertStreamer& experts, PleStreamer& ple, Trace* trace, RouteStats* stats, MoeRouteConfig route)
    : gpu_(g),arena_(a),files_(f),core_(core),experts_(experts),ple_(ple),trace_(trace),stats_(stats),
      route_(route),d_(Dimensions::from(f.header(Role::Core))),params_(std::make_unique<Parameters>()) {
    validateRoute(route_);
    cold_.reserve(8*16);
    auto& w=*params_;
    const std::string embedding=std::string(base)+"embed_tokens.weight";
    w.embedding=projection(embedding);
    w.embeddingCodec=files_.find(embedding).codec();
    w.head=projection("lm_head.weight");
    w.fcEmbedding=projection("mtp.fc_embedding.weight");
    w.fcHidden=projection("mtp.fc_hidden.weight");
    w.embeddingNorm=weight("mtp.pre_fc_norm_embedding.weight");
    w.hiddenNorm=weight("mtp.pre_fc_norm_hidden.weight");
    w.targetMix=mixer(std::string(base)+"hyper_connection_mixer.",false);
    w.draftMix=mixer("mtp.hyper_connection_mixer.",false);
    w.layers.resize(d_.layers+1);
    for (uint32_t i=0;i<=d_.layers;++i) {
        auto& l=w.layers[i];
        l.prefix=i==d_.layers ? "mtp.layers.0." : std::string(base)+"layers."+std::to_string(i)+".";
        l.attention=mixer(l.prefix+"attn_hyper_connection.",true);
        l.mlp=mixer(l.prefix+"mlp_hyper_connection.",true);
        if (i==d_.layers || i%4==3) {
            auto p=l.prefix+"self_attn.", ip=p+"indexer.";
            l.qsa={projection(p+"q_proj.weight"),projection(p+"k_proj.weight"),projection(p+"v_proj.weight"),
                   projection(ip+"index_qk_proj.weight"),projection(p+"o_proj.weight"),
                   weight(p+"q_norm.weight"),weight(p+"k_norm.weight"),
                   weight(ip+"q_layernorm.weight"),weight(ip+"k_layernorm.weight")};
        } else {
            auto p=l.prefix+"linear_attn.";
            l.gdn={projection(p+"in_proj_qkv.weight"),projection(p+"in_proj_z.weight"),
                   projection(p+"in_proj_a.weight"),projection(p+"in_proj_b.weight"),
                   projection(p+"out_proj.weight"),weight(p+"conv1d.weight"),
                   weight(p+"A_log"),weight(p+"dt_bias"),weight(p+"norm.weight")};
        }
        auto p=l.prefix+"mlp.", shared=p+"shared_expert.";
        l.router=projection(p+"gate.weight");
        l.sharedGate=projection(p+"shared_expert_gate.weight");
        auto gate=weight(shared+"gate_proj.weight");
        auto up=weight(shared+"up_proj.weight");
        auto down=weight(shared+"down_proj.weight");
        // One expert wave decodes all three matrices with one codec.
        check(gate.codec==up.codec && gate.codec==down.codec,"inconsistent shared expert codecs");
        l.sharedCodec=gate.codec;
        l.shared={d_.experts,gate.data,up.data,down.data,{}};
        if (l.sharedCodec==f.header(Role::Routed).codec)
            experts_.setSharedExpert(i,gate.data,up.data,down.data);
    }
    auto p=w.layers[pleLayer].prefix+"ple.", hp=p+"ple_embedding.";
    w.ple={weight(hp+"ngram_heads_vocab_sizes"),weight(hp+"ngram_heads_offsets"),
           weight(p+"norm_key.weight"),weight(p+"norm_query.weight"),weight(p+"norm_conv.weight"),
           weight(p+"conv1d.weight"),projection(p+"key_proj.weight"),projection(p+"value_proj.weight")};
    for (auto codec:{w.layers.front().sharedCodec,f.header(Role::Routed).codec}) {
        gpu_.impl_->prepare(1,codec,d_.intermediate);
        gpu_.impl_->prepare(2,codec,d_.h);
    }
    const auto& l0=w.layers.front();
    auto prepPair=[&](const Projection& a, const Projection& b, bool smallRows) {
        uint32_t ca=codec(a.parts.front()), cb=codec(b.parts.front());
        gpu_.impl_->prepareMulti(ca==cb ? std::optional<uint32_t>(ca) : std::nullopt,smallRows);
    };
    prepPair(l0.attention.down,l0.attention.injection,true);
    prepPair(l0.router,l0.sharedGate,true);
    prepPair(l0.gdn.qkv,l0.gdn.z,false);
    prepPair(l0.gdn.a,l0.gdn.b,true);
    if (d_.layers>=4) prepPair(w.layers[3].qsa.q,w.layers[3].qsa.k,false);
}
Decoder::~Decoder()=default;

void Decoder::record(const std::string& key, View v) {
    if (trace_) (*trace_)[key]=v;
}

Matrix Decoder::weight(const std::string& name) {
    const auto& e=files_.find(name);
    auto slices=core_.tensor(name);
    Matrix w{{slices[0].buffer,slices[0].offset,slices[0].length},e.codec(),
             uint32_t(e.length/e.rowBytes),e.dims[e.rank-1],e.flags};
    if (slices.size()==1) return w;
    // Linear and embedding use split dispatches. Only compact parameter
    // vectors, convolution taps and shared-expert pointer targets need joining.
    w.data=allocate(gpu_.impl_->ctx,e.length);
    for (const auto& s:slices)
        std::memcpy(w.data.data<std::byte>()+s.firstRow*e.rowBytes,
                    static_cast<const std::byte*>(s.buffer.contents())+s.offset,s.length);
    return w;
}

Decoder::Projection Decoder::projection(const std::string& name) {
    const auto& e=files_.find(name);
    check(e.rank==2,"expected matrix");
    Projection result{e.dims[0],e.dims[1],{}};
    auto parts=core_.tensor(name);
    result.parts.reserve(parts.size());
    for (const auto& s:parts) {
        auto n=uint32_t(s.length/e.rowBytes);
        result.parts.push_back({{s.buffer,s.offset,s.length},e.codec(),n,e.dims[1]});
        gpu_.impl_->prepare(0,e.codec(),n,e.dims[1]);
    }
    return result;
}

View Decoder::project(const std::string& name, View x, uint32_t b, Epilogue op) {
    Encoding guard{gpu_};
    return project(projection(name),x,b,op);
}
View Decoder::projectRows(View lastStreams, std::span<const uint32_t> rowIds) {
    Encoding guard{gpu_};
    const auto& head=params_->head;
    check(rows(lastStreams,d_.wide())==1 && !rowIds.empty() && rowIds.size()<=UINT32_MAX,
          "candidate projection dimensions");
    for (auto id:rowIds) check(id<head.rows,"candidate ID out of range");
    auto x=mhc_pre_mix(params_->targetMix,lastStreams,false).input;
    if (stats_) ++stats_->heads;
    return headRows(x,gpu_.upload(rowIds.data(),rowIds.size_bytes()));
}
View Decoder::headRows(View x, View ids) {
    const uint32_t count=rows(ids,1);
    auto y=arena_.floats(count);
    uint32_t first=0;
    for (const auto& w:params_->head.parts) {
        gpu_.linearRows(w,x,y,ids,count,first);
        first+=w.rows;
    }
    return y;
}
bool Decoder::useDenseGemm(const Projection& proj, uint32_t b) const {
    return prefillMode_ && b>4 && proj.rows>=64 && proj.cols>=4 &&
        std::all_of(proj.parts.begin(),proj.parts.end(),denseWeight);
}
View Decoder::project(const Projection& proj, View x, uint32_t b, Epilogue op, View dst) {
    // MTP fc_hidden flattens four streams per token.
    check(b && b<=4*maxPrefillChunk && rows(x,proj.cols)==b,"projection dimensions");
    auto y=dst.bytes ? dst : arena_.floats(size_t(b)*proj.rows);
    const bool dense=useDenseGemm(proj,b);
    uint32_t first=0;
    for (const auto& w:proj.parts) {
        if (dense) gpu_.denseGemm(w,x,y,b,op,first,proj.rows);
        else for (uint32_t t=0;t<b;t+=16) {
            auto count=std::min(16u,b-t);
            gpu_.linear(w,x.sub(t*proj.cols*4,count*proj.cols*4),
                        y.sub(t*proj.rows*4,count*proj.rows*4),count,op,first,proj.rows);
        }
        first+=w.rows;
    }
    return y;
}
std::array<View,4> Decoder::projectMulti(std::initializer_list<MultiSpec> specs, View x, uint32_t b) {
    check(specs.size()>=1 && specs.size()<=4,"projectMulti arity");
    // Standalone, unsaved layer calls can also exceed linearMulti's 16 rows.
    const bool chunked=prefillMode_ || b>16;
    if (chunked) check(b && b<=4*maxPrefillChunk,"projectMulti batch");
    else batchSize(b);
    std::array<View,4> outputs{};
    std::vector<Kernels::LinearTarget> targets;
    targets.reserve(8);
    unsigned idx=0;
    for (const auto& s:specs) {
        const auto& proj=*s.proj;
        check(rows(x,proj.cols)==b,"projectMulti dimensions");
        auto y=s.dst.bytes ? s.dst : arena_.floats(size_t(b)*proj.rows);
        outputs[idx++]=y;
        if (useDenseGemm(proj,b)) {
            project(proj,x,b,s.op,y);
            continue;
        }
        uint32_t first=0;
        for (const auto& w:proj.parts) {
            targets.push_back({w,y,s.op,first,proj.rows});
            first+=w.rows;
        }
    }
    if (chunked) {
        // Retain fused small projections, e.g. the two 32-row GDN gates.
        for (size_t first=0;first<targets.size();first+=8) {
            auto group=std::span(targets).subspan(first,std::min<size_t>(8,targets.size()-first));
            const size_t pitch=group.front().w.cols*4;
            std::array<Kernels::LinearTarget,8> part;
            for (uint32_t t=0;t<b;t+=16) {
                auto count=std::min(16u,b-t);
                for (size_t i=0;i<group.size();++i) {
                    const auto& target=group[i];
                    const size_t stride=target.stride*4;
                    part[i]=target;
                    part[i].y=target.y.sub(t*stride,count*stride);
                }
                gpu_.linearMulti({part.data(),group.size()},x.sub(t*pitch,count*pitch),count);
            }
        }
        return outputs;
    }
    if (targets.size()>8) {
        idx=0;
        for (const auto& s:specs) { project(*s.proj,x,b,s.op,outputs[idx]); ++idx; }
        return outputs;
    }
    gpu_.linearMulti(targets,x,b);
    return outputs;
}
View Decoder::norm(const Matrix& gamma, View x, uint32_t width, View gate) {
    View y=arena_.allocate(x.bytes);
    gpu_.rmsnorm(gamma,x,y,width,gate);
    return y;
}

Decoder::Mixer Decoder::mixer(const std::string& p,bool inject) {
    return {p,weight(p+"hc_norm.weight"),projection(p+"input_mix_weight_down.weight"),
            projection(p+"input_mix_weight_up.weight"),
            inject ? projection(p+"block_inject_weight.weight") : Projection{}};
}
Mix Decoder::mhc_pre_mix(const std::string& p, View streams, bool inject) {
    Encoding guard{gpu_};
    return mhc_pre_mix(mixer(p,inject),streams,inject);
}
Mix Decoder::mhc_pre_mix(const Mixer& w, View streams, bool inject) {
    return mixNormalized(w,streams,inject,true);
}
Mix Decoder::mixNormalized(const Mixer& w, View n, bool inject, bool needsNorm) {
    uint32_t b=rows(n,d_.wide());
    const bool reuse=(prefillMode_ || b>16) && !trace_;
    Mix result;
    if (reuse) {
        result.input=arena_.floats(b*d_.h);
        if (inject) result.inject=arena_.floats(b*w.injection.rows);
    }
    auto tmp=arena_.mark();
    if (needsNorm) n=norm(w.gamma,n,d_.h);
    View low;
    if (inject) {
        auto outs=projectMulti({{&w.down,Epilogue::MixDown,{}},{&w.injection,Epilogue::Inject,result.inject}},n,b);
        low=outs[0];
        result.inject=outs[1];
    } else {
        low=project(w.down,n,b,Epilogue::MixDown);
    }
    auto gates=project(w.up,low,b);
    if (!reuse) result.input=arena_.floats(b*d_.h);
    gpu_.mhc_pre_mix(n,gates,result.input,d_.h);
    if (reuse) arena_.rewind(tmp);
    if (trace_) {
        const auto& p=w.prefix;
        record(p+"normalized",n); record(p+"low",low); record(p+"mix",gates); record(p+"input",result.input);
        if (inject) record(p+"injection",result.inject);
    }
    return result;
}

View Decoder::gated_deltanet_step(uint32_t layer, View x, Cache& state) {
    Encoding guard{gpu_};
    check(rows(x,d_.h)==1,"step requires one token");
    return gated_deltanet_prefill(layer,x,state);
}
View Decoder::gated_deltanet_prefill(uint32_t layer, View x, Cache& state, bool save) {
    Encoding guard{gpu_};
    uint32_t b=rows(x,d_.h), d=d_.indexDim();
    save ? batchSize(b) : prefillBatchSize(b);
    check(!state.draft_ && layer%4!=3 && (!save || layer<state.steps_.size()),"GDN cache geometry");
    const bool reuse=(prefillMode_ || b>16) && !save && !trace_;
    View out=reuse ? arena_.allocate(x.bytes) : View{};
    auto tmp=arena_.mark();
    const auto& cache=state.gdn(layer);
    const auto& w=params_->layers.at(layer).gdn;
    Cache::StepInputs local;
    auto& in=save ? state.steps_[layer] : local;
    in.writtenBatch=b;
    if (save) {
        in.qkv=in.qkv.sub(0,b*d_.wide()*4);
        in.a=in.a.sub(0,b*32*4);
        in.beta=in.beta.sub(0,b*32*4);
    }
    auto qkvZ=projectMulti({{&w.qkv,Epilogue::Linear,in.qkv},{&w.z,Epilogue::Linear,{}}},x,b);
    in.qkv=qkvZ[0];
    auto z=qkvZ[1];
    auto ab=projectMulti({{&w.a,Epilogue::Linear,in.a},{&w.b,Epilogue::Linear,in.beta}},x,b);
    in.a=ab[0];
    in.beta=ab[1];
    in.conv=w.conv;
    in.log=w.log;
    in.dt=w.dt;
    View conv=arena_.allocate(in.qkv.bytes);
    auto heads=[&] { return arena_.floats(b*32*d); };
    View q=heads(), k=heads(), v=heads(), y=heads();
    View beta=arena_.floats(b*32), decay=arena_.floats(b*32);
    GdnState dest{state.live(cache.ring),state.live(cache.ssm)};
    if (save) {
        // A suffix-only trial reuses one layer of scratch across the stack.
        dest=state.activeWidth()==1 ?
            GdnState{arena_.allocate(cache.ring.bytes),arena_.allocate(cache.ssm.bytes)} :
            GdnState{state.working(cache.ring),state.working(cache.ssm)};
    }
    const auto scratchMark=arena_.mark();
    View gdnScratch;
    if (reuse && useChunkwiseGdn(d,b)) {
        const auto bytes=gpu_.gdnChunkwiseScratchBytes(d,b);
        if (arena_.remaining()>=bytes+256) gdnScratch=arena_.allocate(bytes);
    }
    state.recurrence(gpu_,layer,in,{conv,q,k,v,beta,decay,y},b,state.length_,dest,gdnScratch);
    if (gdnScratch.bytes) arena_.rewind(scratchMark);
    auto gated=norm(w.gamma,y,d,z);
    out=project(w.out,gated,b,Epilogue::Linear,out);
    if (reuse) arena_.rewind(tmp);
    if (trace_) {
        auto p=params_->layers[layer].prefix+"linear_attn.";
        record(p+"conv",conv); record(p+"q",q); record(p+"k",k); record(p+"v",v);
        record(p+"beta",beta); record(p+"g",decay); record(p+"rule",y);
        record(p+"gated",gated); record(p+"output",out);
    }
    return out;
}

View Decoder::qsa_indexer_and_attn(uint32_t layer, View x, View positions, Cache& state, bool save, bool kvOnly) {
    Encoding guard{gpu_};
    uint32_t b=rows(x,d_.h), d=d_.head(), r=d_.rotary(), m=d_.indexDim();
    uint32_t past=state.length_, left=past%4, stride=m+r, complete=(past+b)/4;
    save ? batchSize(b) : prefillBatchSize(b);
    check((state.draft_ ? layer==d_.layers : layer<d_.layers && layer%4==3) &&
          b<=state.capacity_-past && (!save || !state.draft_) &&
          rows(positions,3)==b,"QSA cache geometry");
    const bool reuse=(prefillMode_ || b>16) && !save && !trace_;
    View out=reuse && !kvOnly ? arena_.allocate(x.bytes) : View{};
    auto tmp=arena_.mark();
    const auto& a=state.qsa(state.draft_ ? 0 : layer);
    const auto& w=params_->layers[layer].qsa;
    View angles=arena_.floats(b*r);
    gpu_.mrope_angles(positions,angles,r);
    View kraw, v, qk, qraw;
    if (!kvOnly) {
        auto outs=projectMulti({{&w.q,Epilogue::Linear,{}},{&w.k,Epilogue::Linear,{}},
                                {&w.v,Epilogue::Linear,{}},{&w.qk,Epilogue::Linear,{}}},x,b);
        qraw=outs[0]; kraw=outs[1]; v=outs[2]; qk=outs[3];
    } else {
        auto outs=projectMulti({{&w.k,Epilogue::Linear,{}},{&w.v,Epilogue::Linear,{}},
                                {&w.qk,Epilogue::Linear,{}}},x,b);
        kraw=outs[0]; v=outs[1]; qk=outs[2];
    }
    const uint32_t bytes=a.narrow ? 2 : 4;
    View keys=a.keys.sub(size_t(past)*2*d*bytes,size_t(b)*2*d*bytes);
    View values=a.values.sub(size_t(past)*2*d*bytes,size_t(b)*2*d*bytes);
    if (a.narrow) gpu_.cacheValues(v,values);
    else gpu_.copy(v,values);
    View q,gate,iq,raw;
    auto rotate=[&](View src, View dst, const Matrix& gamma, uint32_t dim,
                    uint32_t heads, uint32_t pitch, uint32_t mode, bool narrow=false) {
        gpu_.impl_->run(gpu_.impl_->qsa_norm_rope,groups(rows(dst,dim,narrow ? 2 : 4)),
                        {src,angles,gamma.data,dst,mode==1 ? gate : dst},
                        {dim,r,heads,pitch,codec(gamma),gamma.flags,mode,narrow});
    };
    if (!kvOnly) {
        q=arena_.floats(b*16*d);
        gate=arena_.floats(b*16*d);
        iq=arena_.floats(b*4*m);
        if (trace_) raw=arena_.floats(b*m);
        rotate(qraw,q,w.qNorm,d,16,32*d,1);
        rotate(qk,iq,w.iqNorm,m,4,5*m,0);
    }
    rotate(kraw,keys,w.kNorm,d,2,2*d,0,a.narrow);
    auto candidates=arena_.floats((left+b)*stride);
    gpu_.impl_->run(gpu_.impl_->index_append,{stride,b+left},
                    {qk,angles,state.live(a.tail),candidates,raw.bytes ? raw : candidates},
                    {m,r,left,raw.bytes!=0});
    if (auto count=(left+b)/4) {
        auto pool=a.pooled.sub(size_t(past/4)*m*bytes,size_t(count)*m*bytes);
        rotate(candidates,pool,w.ikNorm,m,1,4*stride,2,a.narrow);
    }
    auto tail=save ? state.journal(gpu_,a.tail,b,false) : state.live(a.tail);
    gpu_.impl_->run(gpu_.impl_->index_tail,{3*stride,b},{candidates,tail},{stride,left,b,save});
    if (kvOnly) {
        if (reuse) arena_.rewind(tmp);
        return {};
    }
    // 8 MiB covers a full 256-row tile through 32K tokens (8192 pooled keys).
    constexpr uint32_t maxScores=2'097'152;
    View selection, attended=arena_.allocate(q.bytes), gated=arena_.allocate(q.bytes);
    if (size_t(b)*complete<=maxScores) {
        const uint32_t causalPast=(prefillMode_ && !save) ? past : UINT32_MAX;
        if (trace_ || !canUseFlashCausalAttention(q,gate,a,attended,gated,d_,b,causalPast)) {
            const bool computeScores=complete>d_.budget/4;
            View scores=computeScores ? arena_.floats(size_t(b)*complete) : View{};
            selection=arena_.floats(b*(d_.budget+3));
            gpu_.index_topk(iq,a.pooled,scores,selection,d_,past,b,a.narrow,computeScores);
        }
        gpu_.attention(q,gate,a,selection,attended,gated,d_,b,std::min(past+b,d_.budget),causalPast);
    } else {
        // At this length every strip needs scores and the full slot budget.
        // The keys are already appended. Only the query offset changes.
        const auto sub=std::max(1u,maxScores/complete);
        if (trace_) selection=arena_.floats(b*(d_.budget+3));
        const auto strip=arena_.mark();
        View scores=arena_.floats(size_t(sub)*complete);
        View scratch=trace_ ? View{} : arena_.floats(sub*(d_.budget+3));
        for (uint32_t off=0;off<b;off+=sub) {
            const auto n=std::min(sub,b-off);
            auto part=[&](View v) { return v.sub(off*(v.bytes/b),n*(v.bytes/b)); };
            auto sel=trace_ ? part(selection) : scratch;
            gpu_.index_topk(part(iq),a.pooled,scores,sel,d_,past+off,n,a.narrow);
            gpu_.attention(part(q),part(gate),a,sel,part(attended),part(gated),d_,n);
        }
        if (reuse) arena_.rewind(strip);
    }
    out=project(w.out,gated,b,Epilogue::Linear,out);
    if (reuse) arena_.rewind(tmp);
    if (trace_) {
        auto p=params_->layers[layer].prefix+"self_attn.", ip=p+"indexer.";
        record(p+"q",q); record(p+"k",keys); record(p+"v",v); record(p+"gate",gate);
        record(ip+"q",iq); record(ip+"raw_k",raw); record(ip+"selection",selection);
        record(p+"attended",attended); record(p+"output",out);
    }
    return out;
}

static void stagePle(PleStreamer& ple, std::span<const uint32_t> ids, std::array<uint32_t,2> hist,
                     std::span<ReadTicket> staged) {
    std::array<PleRows,16> requests;
    for (size_t j=0;j<staged.size();++j) {
        requests[j]=ple.rows(ids[j],hist[1],hist[0]);
        hist={hist[1],ids[j]};
    }
    ple.lookup(std::span(requests).first(staged.size()),staged,ids.first(staged.size()));
}

View Decoder::ple_layer1_inject(View streams, std::span<const uint32_t> ids, Cache& state, bool save) {
    return inject(streams,ids,state,save,{});
}
View Decoder::inject(View streams, std::span<const uint32_t> ids, Cache& state, bool save,
                     std::span<ReadTicket> staged) {
    Encoding guard{gpu_};
    const auto& w=params_->ple;
    uint32_t b=rows(streams,d_.wide());
    save ? batchSize(b) : prefillBatchSize(b);
    check(!state.draft_ && ids.size()==b,"PLE cache geometry");
    if (ple_.mode()==PleMode::Zero) {
        auto& hist=state.history_;
        for (uint32_t t=0;t<b;++t) {
            hist={hist[1],ids[t]};
            if (save) state.saved_[t]=hist;
        }
        ple_.recordBypass(uint64_t(b)*16);
        return streams;
    }
    auto& cache=state.ple_;
    // Keep the GPU's record IDs outside recycled layer scratch until
    // completion. The CPU can start reading before the GPU reaches the hash.
    View words=gpu_.upload(ids.data(),ids.size_bytes()), hashes=gpu_.impl_->reserve(b*sizeof(PleRows));
    auto history=save ? state.journal(gpu_,cache.ids,b,true) : state.live(cache.ids);
    gpu_.ple_hash(words,w.sizes.data,w.offsets.data,hashes,history,d_.vocab,d_.eos,save);
    const bool reuse=(prefillMode_ || b>16) && !save && !trace_;
    View out=reuse ? arena_.allocate(streams.bytes) : View{};
    auto tmp=arena_.mark();
    View z=reuse ? arena_.allocate(streams.bytes) : View{};
    auto projectionScratch=arena_.mark();
    auto emb=arena_.floats(b*d_.h);
    std::array<ReadTicket,16> next;
    for (uint32_t t=0;t<b;++t) {
        // A caller may already have encoded earlier batches in this command.
        if (gpu_.impl_->pleInFlight>=ple_.slotCount()) gpu_.submit();
        auto& hist=state.history_;
        if (staged.empty()) {
            auto free=ple_.slotCount()-gpu_.impl_->pleInFlight;
            staged=std::span(next).first(std::min({b-t,free,uint32_t(next.size())}));
            stagePle(ple_,ids.subspan(t),hist,staged);
        }
        auto requested=ple_.rows(ids[t],hist[1],hist[0]);
        auto ticket=std::move(staged.front());
        staged=staged.subspan(1);
        gpu_.impl_->pleChecks.emplace_back(hashes.sub(t*128,128),requested);
        gpu_.ple_decode(ticket,files_.header(Role::Ple),emb,t);
        hist={hist[1],ids[t]};
        if (save) state.saved_[t]=hist;
    }
    // The wide output is free until the final residual. Reuse it for
    // unnormalized keys and then queries in command order.
    auto key=norm(w.keyNorm,project(w.key,emb,b,Epilogue::Linear,out),d_.h);
    auto query=reuse ? out : arena_.allocate(streams.bytes);
    gpu_.rmsnorm(w.queryNorm,streams,query,d_.h);
    auto value=project(w.value,emb,b);
    View gate=arena_.floats(b*4);
    if (!reuse) z=arena_.allocate(streams.bytes);
    gpu_.impl_->run(gpu_.impl_->ple_gate,groups(b*4),{key,query,value,gate,z},{d_.h});
    if (reuse) arena_.rewind(projectionScratch);
    auto n=norm(w.convNorm,z,d_.h);
    View conv=arena_.allocate(n.bytes), branch=reuse ? n : arena_.allocate(n.bytes);
    if (!reuse) out=arena_.allocate(n.bytes);
    auto ring=save ? state.journal(gpu_,cache.ring,b,true) : state.live(cache.ring);
    gpu_.causal_conv4(w.conv,n,ring,conv,state.length_,3,save,state.narrow_);
    gpu_.impl_->run(gpu_.impl_->ple_layer1_inject,{b*d_.wide()},{streams,z,conv,branch,out});
    if (reuse) arena_.rewind(tmp);
    if (trace_) {
        auto p=params_->layers[pleLayer].prefix+"ple.";
        record(p+"rows",hashes); record(p+"embedding",emb); record(p+"gate",gate);
        record(p+"gated",z); record(p+"conv",conv); record(p+"output",branch);
        record(params_->layers[pleLayer].prefix+"after_ple",out);
    }
    return out;
}

uint32_t SpecBudget::prefix(const uint32_t* ids, const HotExpertSlot* table, uint32_t batch) {
    std::array<bool,256> seen{};
    uint32_t cold=0, keep=1, charge=0;
    for (uint32_t row=0;row<batch;++row) {
        for (unsigned i=0;i<8;++i) {
            auto e=*ids++;
            if (e>=256) continue;
            if (row && !seen[e] && !table[e].gate) ++cold;
            seen[e]=true;
        }
        if (uint64_t(used)+cold<=limit) {
            keep=row+1;
            charge=cold;
        }
    }
    used+=charge;
    saved+=cold-charge;
    return keep;
}

View Decoder::prefillMoe(uint32_t layer, View x, uint32_t b) {
    prefillBatchSize(b);
    const auto& l=params_->layers.at(layer);
    const auto& h=files_.header(Role::Routed);
    const auto width=d_.h, inter=d_.intermediate;
    const auto rowsH=size_t(b)*width, rowsI=size_t(b)*inter;
    auto hot=experts_.snapshotLayer(layer);
    ExpertOutput out{{},{},arena_.floats(rowsH)};
    if (trace_) {
        out.routed=arena_.floats(rowsH);
        out.shared=arena_.floats(rowsH);
    }
    const auto tmp=arena_.mark();
    auto projections=projectMulti({{&l.router},{&l.sharedGate}},x,b);
    auto logits=projections[0], gate=projections[1];
    Routes r{arena_.floats(b*8),arena_.floats(b*8)}, ranked;
    if (trace_) ranked={arena_.floats(b*8),arena_.floats(b*8)};
    gpu_.moe_router_topk8(logits,r,b,d_.experts,layer,ranked,route_);
    auto plan=gpu_.sortAndProbeGroupedExperts(hot.layerTable,r.ids,b,d_,h.codec,hot.fullyPinned,8,16);
    // End the probe after the previous layer's slot fences. AGX may defer
    // a mid-command CPU wakeup until after the resident work.
    gpu_.impl_->leases.push_back(hot.lease);
    const auto seq=hot.fullyPinned ? 0 : gpu_.flushWithEvent();
    auto groupedHidden=arena_.floats(8*rowsI), routedBranches=arena_.floats(8*rowsH);
    auto sharedOut=arena_.floats(rowsH);
    if (hot.hasHotRouted) {
        gpu_.dispatchGroupedHotWave(plan,x,groupedHidden,routedBranches,hot.resources);
        if (!hot.fullyPinned) gpu_.impl_->leases.push_back(hot.lease);
    }

    // The shared expert runs even on all-cold layers. The serial queue
    // consumes its scratch before any later wave or layer can reuse it.
    const auto sharedScratch=arena_.mark();
    auto sGate=arena_.floats(rowsI), sUp=arena_.floats(rowsI), sHidden=arena_.floats(rowsI);
    const auto c=l.sharedCodec;
    Matrix gateW{l.shared.gate,c,inter,width}, upW{l.shared.up,c,inter,width};
    Matrix downW{l.shared.down,c,width,inter};
    // Gate and Up have identical geometry. Down groups along the intermediate axis.
    if (inter>=64 && denseWeight(gateW) && denseWeight(downW)) {
        gpu_.denseGemm(gateW,x,sGate,b);
        gpu_.denseGemm(upW,x,sUp,b);
        gpu_.swigluMul(sGate,sUp,sHidden,b*inter);
        gpu_.denseGemm(downW,sHidden,sharedOut,b);
    } else {
        for (uint32_t off=0;off<b;off+=16) {
            auto n=std::min(16u,b-off);
            auto part=[&](View v) { return v.sub(off*(v.bytes/b),n*(v.bytes/b)); };
            gpu_.linear(gateW,part(x),part(sGate),n);
            gpu_.linear(upW,part(x),part(sUp),n);
            gpu_.swigluMul(part(sGate),part(sUp),part(sHidden),n*inter);
            gpu_.linear(downW,part(sHidden),part(sharedOut),n);
        }
    }
    if (!trace_) arena_.rewind(sharedScratch);
    if (hot.fullyPinned) {
#ifdef Q4IOS_TESTING
        if (test::onExpert) gpu_.impl_->groupedProbes.push_back(plan);
#endif
    } else {
        // Queue the resident work before waking for cold reads. The end
        // signal retires only the queue prefix through the probe.
        gpu_.flush();
        gpu_.waitEvent(seq);
        const auto& pr=plan.result();
        experts_.recordHotHits(layer,{pr.hotIds,pr.hotCount});
        if (stats_) {
            stats_->records+=pr.uniqueCount;
            stats_->hot+=pr.hotCount;
            stats_->coldLayers+=pr.coldCount>0;
        }
        hot.lease.reset();
#ifdef Q4IOS_TESTING
        if (test::onExpert) {
            for (uint32_t j=0;j<pr.hotCount;++j) test::onExpert(pr.hotIds[j]);
            test::onExpert(d_.experts);
        }
#endif
        // Give each wave its own completion handler so the final slots
        // can retire independently of the next layer's hot work.
        const auto waveLimit=std::max(1u,experts_.slotCount()/2u);
        struct Release {
            std::vector<ExpertBinding>& wave;
            ~Release() { wave.clear(); }
        } release{cold_};
        std::vector<GroupedTile> gemmTiles, smallTiles;
        for (uint32_t at=0;at<pr.coldCount;at+=waveLimit) {
            const auto waveCount=std::min(waveLimit,pr.coldCount-at);
            gemmTiles.clear();
            smallTiles.clear();
            for (uint32_t j=0;j<waveCount;++j) {
                const auto id=pr.coldIds[at+j];
                cold_.push_back(gpu_.expert(experts_.request(layer,id),h,id));
                const uint32_t count=pr.expertCounts[id], start=pr.expertOffsets[id];
                const bool gemm=count>=plan.gemmThreshold;
                const auto step=gemm ? plan.tileM : 4u;
                auto& tiles=gemm ? gemmTiles : smallTiles;
                for (uint32_t i=0;i<count;i+=step)
                    tiles.push_back({j,start+i,std::min(step,count-i),0});
            }
            gpu_.dispatchGroupedWave(cold_,h.codec,d_,x,plan.sortedPairs,groupedHidden,routedBranches,
                                     gemmTiles,smallTiles,b,plan.tileM);
            cold_.clear();
            gpu_.flush();
        }
    }
    gpu_.moePrefillCombine(routedBranches,sharedOut,r,gate,out,b,width,trace_!=nullptr);
    if (trace_) {
        auto p=l.prefix+"mlp.";
        record(p+"logits",logits); record(p+"ids",ranked.ids); record(p+"weights",ranked.weights);
        record(p+"routed",out.routed); record(p+"shared",out.shared); record(p+"output",out.output);
    } else arena_.rewind(tmp);
    return out.output;
}

View Decoder::moe(uint32_t layer, View x, SpecBudget* budget) {
    Encoding guard{gpu_};
    auto& l=params_->layers.at(layer);
    uint32_t b=rows(x,d_.h);
    if (prefillMode_ && !budget) return prefillMoe(layer,x,b);
    batchSize(b);
    const auto& h=files_.header(Role::Routed);
    auto hot=experts_.snapshotLayer(layer);
    const bool includeShared=l.sharedCodec==h.codec;
    const bool prefetch=!hot.fullyPinned && stats_ && stats_->prefetch && layer<d_.layers;
    const bool wantForecast=prefetch && layer+1<d_.layers && params_->layers[layer+1].forecast.due();
    const uint32_t forecastRows=std::min(b,4u);
    View logits, gate, predicted;
    if (wantForecast && forecastRows==b) {
        auto outs=projectMulti({{&l.router,Epilogue::Linear,{}},
                                {&l.sharedGate,Epilogue::Linear,{}},
                                {&params_->layers[layer+1].router,Epilogue::Linear,{}}},x,b);
        logits=outs[0]; gate=outs[1]; predicted=outs[2];
    } else {
        auto outs=projectMulti({{&l.router,Epilogue::Linear,{}},
                                {&l.sharedGate,Epilogue::Linear,{}}},x,b);
        logits=outs[0]; gate=outs[1];
    }
    Routes r{arena_.floats(b*8),arena_.floats(b*8)}, ranked;
    if (trace_) ranked={arena_.floats(b*8),arena_.floats(b*8)};
    gpu_.moe_router_topk8(logits,r,b,d_.experts,layer,ranked,route_);
    ExpertWork work{arena_.floats(b*9*d_.intermediate),arena_.floats(b*9*d_.h)};
    // Running the predictor alongside the actual router avoids a second
    // readback and the scalar CPU loop over the next BF16 matrix.
    Routes forecast;
    if (wantForecast) {
        if (!predicted.bytes)
            predicted=project(params_->layers[layer+1].router,x.sub(0,forecastRows*d_.h*4),forecastRows);
        forecast={arena_.floats(8*forecastRows),arena_.floats(8*forecastRows)};
        gpu_.moe_router_topk8(predicted,forecast,forecastRows,d_.experts,UINT32_MAX,{},route_);
        ++stats_->forecasts;
    }
    const bool applyBudget=budget && budget->limit && b>1;
    auto plan=gpu_.probeHotExperts(hot.layerTable,r.ids,b,d_,h.codec,includeShared,hot.fullyPinned,
                                   applyBudget ? budget->limit : 0u,applyBudget ? budget->used : 0u);
    if (hot.fullyPinned) {
        gpu_.dispatchHotWave(plan,x,work,hot.resources);
        gpu_.impl_->leases.push_back(hot.lease);
        if (!includeShared) gpu_.expert_wave({&l.shared,1},l.sharedCodec,d_,x,r,work,b);
#ifdef Q4IOS_TESTING
        if (test::onExpert) gpu_.impl_->pinnedProbes.push_back(plan);
#endif
    } else {
        // AGX can defer a mid-command CPU wakeup through the hot wave.
        // End the probe command after the previous layer's slot fences.
        gpu_.impl_->leases.push_back(hot.lease);
        const auto seq=gpu_.flushWithEvent();
        if (hot.hasHotRouted) {
            // Queue both resident projections before the CPU starts cold I/O.
            gpu_.dispatchHotWave(plan,x,work,hot.resources);
            if (!includeShared) {
#ifdef Q4IOS_TESTING
                // Report shared with the routed hits after the first demand wave.
                struct Restore {
                    decltype(test::onExpert) saved=std::exchange(test::onExpert,{});
                    ~Restore() { test::onExpert=std::move(saved); }
                } restore;
#endif
                gpu_.expert_wave({&l.shared,1},l.sharedCodec,d_,x,r,work,b);
            }
            gpu_.impl_->leases.push_back(hot.lease);
            gpu_.flush();
        }
        gpu_.waitEvent(seq);
        const auto& pr=plan.result();
        uint32_t activeB=applyBudget ? pr.activeBatch : b;
        uint32_t hotCount=pr.hotCount, coldCount=pr.coldCount, uniqueCount=pr.uniqueCount;
        const uint32_t* hotIdsPtr=pr.hotIds;
        const uint32_t* coldIdsPtr=pr.coldIds;
        if (applyBudget) {
            budget->used+=pr.budgetCharge;
            budget->saved+=pr.budgetSaved;
        }
#ifdef Q4IOS_TESTING
        std::array<uint32_t,128> filteredHot, filteredCold;
        if (applyBudget && test::forceVerifyWidth) {
            activeB=std::clamp(test::forceVerifyWidth(layer,activeB),1u,activeB);
            if (activeB<pr.activeBatch) {
                const auto* ids=r.ids.data<uint32_t>();
                const auto* table=hot.layerTable.data<HotExpertSlot>();
                std::array<bool,256> selected{};
                for (uint32_t j=0;j<8*activeB;++j)
                    if (ids[j]<d_.experts) selected[ids[j]]=true;
                hotCount=coldCount=0;
                for (uint32_t e=0;e<d_.experts;++e) if (selected[e]) {
                    if (table[e].gate) filteredHot[hotCount++]=e;
                    else filteredCold[coldCount++]=e;
                }
                hotIdsPtr=filteredHot.data();
                coldIdsPtr=filteredCold.data();
                uniqueCount=hotCount+coldCount;
            }
        }
#endif
        experts_.recordHotHits(layer,{hotIdsPtr,hotCount});
        if (stats_) {
            stats_->records+=uniqueCount;
            stats_->hot+=hotCount;
            stats_->coldLayers+=coldCount>0;
        }
        // A shared-only wave stays in the cold command. Its indirect map
        // uses the original batch even when the budget shortens the prefix.
        View origX;
        ExpertWork origWork;
        if (!hot.hasHotRouted && includeShared) {
            origX=x;
            origWork=work;
            gpu_.impl_->leases.push_back(hot.lease);
        }
        hot.lease.reset();
        if (activeB!=b) {
            b=activeB;
            x=x.sub(0,size_t(b)*d_.h*4);
            r={r.ids.sub(0,b*32),r.weights.sub(0,b*32)};
            gate=gate.sub(0,b*4);
            work={work.hidden.sub(0,size_t(b)*9*d_.intermediate*4),
                  work.branches.sub(0,size_t(b)*9*d_.h*4)};
        }
        const auto limit=experts_.slotCount();
        struct Release {
            std::vector<ExpertBinding>& wave;
            ~Release() { wave.clear(); }
        } release{cold_};
        auto request=[&](uint32_t start) {
            for (auto j=start;j<std::min(coldCount,start+limit);++j) {
                auto id=coldIdsPtr[j];
                cold_.push_back(gpu_.expert(experts_.request(layer,id),h,id));
            }
        };
        if (coldCount) request(0);
#ifdef Q4IOS_TESTING
        if (test::onExpert) {
            for (uint32_t j=0;j<hotCount;++j) test::onExpert(hotIdsPtr[j]);
            if (hot.hasHotRouted || includeShared) test::onExpert(d_.experts);
        }
#endif
        if (!hot.hasHotRouted) {
            if (includeShared) gpu_.dispatchHotWave(plan,origX,origWork,hot.resources);
            else gpu_.expert_wave({&l.shared,1},l.sharedCodec,d_,x,r,work,b);
        }
        for (uint32_t at=0;at<coldCount;at+=limit) {
            if (at) {
                gpu_.flush();
                request(at);
            }
            gpu_.expert_wave(cold_,h.codec,d_,x,r,work,b);
            cold_.clear();
        }
        if (prefetch) {
            auto useful=experts_.stats().useful;
            if (!wantForecast && l.forecast.issued) experts_.discardPrefetch();
            l.forecast.observe(coldCount,uniqueCount,useful);
            if (wantForecast) params_->layers[layer+1].forecast.joined=useful;
        }
    }
    ExpertOutput out{{},{},arena_.floats(b*d_.h)};
    if (trace_) {
        out.routed=arena_.floats(b*d_.h);
        out.shared=arena_.floats(b*d_.h);
    }
    gpu_.moe_fused_experts_swiglu(work,r,gate,out,b,d_.h,trace_!=nullptr);
    if (forecast.ids.bytes) {
        auto ids=forecast.ids.data<uint32_t>();
        auto weights=forecast.weights.data<float>();
        std::array<uint32_t,32> ranked;
        size_t count=0;
        constexpr float meanWeight=1.f/8;
        for (uint32_t k=0;k<8;++k)
            for (uint32_t row=0;row<std::min(b,forecastRows);++row)
                if (ids[row*8+k]<d_.experts && weights[row*8+k]>=meanWeight) ranked[count++]=ids[row*8+k];
        params_->layers[layer+1].forecast.issued=experts_.prefetchNext(layer,{ranked.data(),count});
    }
    if (trace_) {
        auto p=l.prefix+"mlp.";
        record(p+"logits",logits); record(p+"ids",ranked.ids); record(p+"weights",ranked.weights);
        record(p+"routed",out.routed); record(p+"shared",out.shared); record(p+"output",out.output);
    }
    return out.output;
}

View Decoder::block(uint32_t layer, View x, View pos, Cache& cache, bool save, View out, SpecBudget* budget) {
    const auto& l=params_->layers[layer];
    auto a=mhc_pre_mix(l.attention,x);
    auto y=(cache.draft_ || layer%4==3) ?
        qsa_indexer_and_attn(layer,a.input,pos,cache,save) :
        gated_deltanet_prefill(layer,a.input,cache,save);
    auto post=arena_.allocate(x.bytes), n=arena_.allocate(x.bytes);
    const auto& gamma=l.mlp.gamma;
    gpu_.mhc_post_norm(x,y,a.inject,gamma,post,n,d_.h);
    if (trace_) record(l.prefix+"after_attention",post);
    auto f=mixNormalized(l.mlp,n,true);
    auto branch=moe(layer,f.input,budget);
    if (out.bytes!=4*branch.bytes) out=out.sub(0,4*branch.bytes);
    gpu_.mhc_post_inject(post,branch,f.inject,out,d_.h);
    if (trace_) record(l.prefix+"streams",out);
    return out;
}

Output Decoder::target(Cache& c, std::span<const uint32_t> ids,
                       std::span<const Position> pos, bool journal, std::span<const VisualScatter> visual,
                       SpecBudget* budget) {
    Encoding guard{gpu_};
    check(!c.draft_,"target requires target cache");
    return forward(c,ids,pos,{},journal,Head::All,visual,nullptr,journal ? budget : nullptr);
}
Output Decoder::prefill(Cache& c, std::span<const uint32_t> ids, bool last,
                        std::span<const Position> pos, std::span<const VisualScatter> visual) {
    Encoding guard{gpu_};
    check(!c.draft_,"prefill requires target cache");
    return forward(c,ids,pos,{},false,last ? Head::Last : Head::None,visual);
}
void Decoder::rebase(Cache& c, std::span<const uint32_t> ids, View previous,
                     std::span<const Position> pos, std::span<const VisualScatter> visual) {
    Encoding guard{gpu_};
    check(c.draft_ && rows(previous,d_.wide())==ids.size(),"draft rebase shape");
    forward(c,ids,pos,previous,false,Head::DraftKV,visual);
}
Output Decoder::mtp(Cache& c, std::span<const uint32_t> following, View previous,
                    std::span<const Position> pos, std::span<const VisualScatter> visual, View shortlistIds) {
    Encoding guard{gpu_};
    check(c.draft_ && rows(previous,d_.wide())==following.size() &&
          (!shortlistIds.bytes || following.size()==1),"MTP pair shape");
    return forward(c,following,pos,previous,false,Head::All,visual,nullptr,nullptr,shortlistIds);
}
Output Decoder::mtpFromDeviceId(Cache& c, View id, View previous, View valid, uint32_t step, View shortlistIds) {
    Encoding guard{gpu_};
    check(c.draft_ && rows(previous,d_.wide())==1 && step,"MTP device pair shape");
    DeviceToken token{id,valid,step};
    return forward(c,{},{},previous,false,Head::All,{},&token,nullptr,shortlistIds);
}
void Decoder::warmEmbedding(uint32_t id) const {
    core_.warmEmbeddings({&id,1});
}
Output Decoder::forward(Cache& c, std::span<const uint32_t> ids, std::span<const Position> positions,
                        View previous, bool journal, Head head, std::span<const VisualScatter> visual,
                        const DeviceToken* token, SpecBudget* budget, View shortlistIds) {
    Encoding guard{gpu_};
    const size_t count=token ? 1 : ids.size();
    const bool isPrefillOrRebase=(head==Head::None || head==Head::Last || head==Head::DraftKV) &&
                                 !journal && !budget;
    check(count && count<=(isPrefillOrRebase ? maxPrefillChunk : 16u) &&
          (positions.empty() || positions.size()==count) &&
          c.dims_.h==d_.h && count<=c.capacity_-c.length_ &&
          (!journal || !c.draft_),"forward shape or capacity");
    struct Restore {
        bool& mode;
        bool previous;
        ExpertStreamer* pool;
        bool frozen;
        ~Restore() {
            mode=previous;
            if (pool) pool->setClockFrozen(frozen);
        }
    };
    // Draft KV rebase can overlap retirement of the final target layer's cold reads.
    const bool freeze=!c.draft_ && isPrefillOrRebase && count>1;
    Restore restore{prefillMode_,prefillMode_,freeze ? &experts_ : nullptr,freeze && experts_.clockFrozen()};
    prefillMode_=isPrefillOrRebase && count>4;
    if (freeze) experts_.setClockFrozen(true);
    // Continuing without an explicit crop accepts the whole previous batch.
    if (c.batch_) c.crop(gpu_,c.batch_);
    auto b=uint32_t(count);
    if (stats_) {
        if (head==Head::DraftKV) {
            ++stats_->rebases;
            stats_->pairs+=b;
        } else {
            if (c.draft_) ++stats_->drafts;
            else {
                ++stats_->targetCalls;
                stats_->targetRows+=b;
                if (journal) stats_->checkpoints+=b-1;
            }
            stats_->heads+=head!=Head::None;
            const uint64_t keys=std::min(c.length_,d_.budget-std::min(d_.budget,b));
            // Two KV heads, K and V, two bytes per BF16 element.
            stats_->historyBytes+=(keys*8*d_.head()+uint64_t(c.length_/4)*2*d_.indexDim())*
                                 (c.draft_ ? 1 : d_.layers/4);
        }
    }
    std::array<Position,maxPrefillChunk> text;
    for (uint32_t i=0;i<b;++i) {
        if (!token) check(ids[i]<d_.vocab,"token outside vocabulary");
        if (positions.empty()) {
            int64_t t=int64_t(c.length_)+int64_t(i)+int64_t(c.ropeDelta_);
            check(t>=0 && t<=UINT32_MAX,"M-RoPE position out of range");
            text[i]={uint32_t(t),uint32_t(t),uint32_t(t)};
        }
    }
    // Schedule all available gathers before embedding and layer zero. A
    // small ring can service the remainder in waves at layer one.
    std::array<ReadTicket,16> tickets;
    std::span<ReadTicket> staged;
    if (!c.draft_ && ple_.mode()!=PleMode::Zero) {
        const auto n=std::min({b,ple_.slotCount(),uint32_t(tickets.size())});
        if (gpu_.impl_->pleInFlight+n>ple_.slotCount()) gpu_.submit();
        staged=std::span(tickets).first(n);
        stagePle(ple_,ids,c.history_,staged);
    }
    auto pos=gpu_.upload(positions.empty() ? text.data() : positions.data(),sizeof(Position)*b);
    auto streams=arena_.floats(b*d_.wide());
    if (journal) {
        c.baseHistory_=c.history_;
        c.journals_.clear();
        c.steps_.resize(d_.layers);
        auto begin=arena_.mark();
        for (uint32_t i=0;i<d_.layers;++i) if (i%4!=3) {
            auto& in=c.steps_[i];
            in.qkv=arena_.floats(b*d_.wide());
            in.a=arena_.floats(b*32);
            in.beta=arena_.floats(b*32);
        }
        c.replayPeak_=std::max<uint64_t>(c.replayPeak_,arena_.mark()-begin);
    }
    size_t mark=arena_.mark();
    auto emb=arena_.floats(b*d_.h);
    const auto& w=*params_;
    if (token && core_.embedRowBytes()) {
        gpu_.impl_->leases.push_back(core_.leaseEmbeddings());
        gpu_.embeddingCachedFromDeviceId(core_.embedCacheData(),w.embeddingCodec,core_.embedCacheSlots(),
                                        d_.h,core_.embedHashTable(),core_.embedHashSize(),token->id,emb,
                                        token->valid,token->step,token->valid,token->step-1);
    } else if (auto stride=core_.embedRowBytes()) {
        // This slab is recycled only after the GPU retires the read. Remap
        // just the embedding lookup, leaving the original IDs for PLE.
        auto packed=gpu_.impl_->reserve(b*stride);
        for (uint32_t off=0;off<b;off+=64) {
            auto n=std::min(64u,b-off);
            core_.gatherEmbeddings(ids.subspan(off,n),{packed.data<std::byte>()+off*stride,n*stride});
        }
        auto local=gpu_.impl_->reserve(ids.size_bytes());
        for (uint32_t i=0;i<b;++i) local.data<uint32_t>()[i]=i;
        gpu_.embedding({packed,w.embeddingCodec,b,d_.h},local,emb,b);
    } else {
        auto tokens=token ? token->id : gpu_.upload(ids.data(),ids.size_bytes());
        uint32_t first=0;
        for (const auto& part:w.embedding.parts) {
            if (token) gpu_.embeddingFromDeviceId(part,tokens,emb,token->valid,token->step,
                                                  first,d_.vocab,token->valid,token->step-1);
            else gpu_.embedding(part,tokens,emb,b,first);
            first+=part.rows;
        }
    }
    // Replace only the activations. PLE must hash the original placeholder IDs.
    if (!visual.empty()) {
        std::vector<std::span<const float>> spans(b);
        std::vector<uint8_t> occupied(b,0);
        for (auto [row,values]:visual) {
            size_t n=values.size()/d_.h;
            check(row<b && n && n<=b-row && !(values.size()%d_.h),"visual scatter shape");
            for (size_t i=row;i<row+n;++i) {
                check(!occupied[i],"overlapping visual rows");
                occupied[i]=1;
            }
            spans[row]=values;
        }
        std::vector<float> joined;
        for (uint32_t i=0;i<b;) {
            if (spans[i].empty()) { ++i; continue; }
            uint32_t start=i;
            auto values=spans[i];
            i+=values.size()/d_.h;
            if (i<b && !spans[i].empty()) {
                joined.assign(values.begin(),values.end());
                while (i<b && !spans[i].empty()) {
                    joined.insert(joined.end(),spans[i].begin(),spans[i].end());
                    i+=spans[i].size()/d_.h;
                }
                values=joined;
            }
            gpu_.copy(gpu_.upload(values.data(),values.size_bytes()),
                      emb.sub(start*d_.h*sizeof(float),values.size_bytes()));
        }
    }
    if (c.draft_) {
        auto eNorm=norm(w.embeddingNorm,emb,d_.h);
        auto hNorm=norm(w.hiddenNorm,previous,d_.wide());
        auto eFc=project(w.fcEmbedding,eNorm,b);
        auto hFc=project(w.fcHidden,hNorm,4*b);
        gpu_.mhc_post_inject(hFc,eFc,{},streams,d_.h,Broadcast::Add);
        if (trace_) record("mtp.fused",streams);
    } else gpu_.mhc_post_inject({},emb,{},streams,d_.h,Broadcast::Replicate);
    if (head==Head::DraftKV) {
        arena_.rewind(mark);
        auto a=mhc_pre_mix(w.layers.back().attention,streams,false);
        qsa_indexer_and_attn(d_.layers,a.input,pos,c,false,true);
#ifdef Q4IOS_TESTING
        if (test::onDraftKV) test::onDraftKV(b);
#endif
        c.length_+=b;
        return {};
    }
    for (uint32_t layer=c.draft_ ? d_.layers : 0;layer<(c.draft_ ? d_.layers+1 : d_.layers);++layer) {
        if (!trace_) arena_.rewind(mark);
        auto x=layer==pleLayer ? inject(streams,ids.first(b),c,journal,staged) : streams;
        // The attention residual has consumed x by the time the MLP
        // injects back into streams. Traces retain each layer separately.
        if (trace_) streams=arena_.allocate(streams.bytes);
        streams=block(layer,x,pos,c,journal,streams,budget);
        if (streams.bytes!=size_t(b)*d_.wide()*4) {
            b=rows(streams,d_.wide());
            pos=pos.sub(0,b*sizeof(Position));
            for (size_t i=b;i<staged.size();++i) tickets[i]={};
        }
    }
    if (!trace_) arena_.rewind(mark);
    View logits;
    if (head!=Head::None) {
        size_t pitch=d_.wide()*4;
        auto features=head==Head::Last ? streams.sub((b-1)*pitch,pitch) : streams;
        auto mix=mhc_pre_mix(c.draft_ ? w.draftMix : w.targetMix,features,false);
        if (shortlistIds.bytes) {
            logits=headRows(mix.input,shortlistIds);
            if (stats_) {
                ++stats_->shortlistHeads;
                stats_->shortlistRows+=shortlistIds.bytes/4;
            }
        } else logits=project(w.head,mix.input,head==Head::Last ? 1 : b);
    }
    c.length_+=b;
    if (!journal) c.restoredSsm_.clear();
    else if (c.activeWidth()==2) {
        c.commitJournals(gpu_,b);
        c.slot_=1-c.slot_;
    }
    c.batch_=journal ? b : 0;
    c.feedback_=journal ? streams : View{};
    if (journal) c.history_=c.saved_[b-1];
    return {logits,streams,b};
}
} // namespace q4ios
