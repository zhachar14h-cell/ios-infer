#import <Foundation/Foundation.h>
#include "q4ios/model.h"
#include "q4ios/prefix_cache.h"
#include "posix_io.h"
#ifdef Q4IOS_TESTING
#include "io_faults.h"
#endif
#include <mach/mach.h>
#include <sys/resource.h>
#if TARGET_OS_OSX
#include <libproc.h>
#endif
#include <chrono>
#include <cstring>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <thread>

namespace q4ios {
using detail::check;
namespace {
using Clock=std::chrono::steady_clock;
constexpr double planDramGBs=92.16, planFlashGBs=3.25, planLatencyUs=50;
constexpr uint64_t phoneCap=7'200'000'000, scratch=32ull<<20, tile=73'121'792;

double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
uint64_t diskReads() {
#if TARGET_OS_OSX
    rusage_info_v4 r{};
    if (!proc_pid_rusage(getpid(),RUSAGE_INFO_V4,reinterpret_cast<rusage_info_t*>(&r)))
        return r.ri_diskio_bytesread;
#endif
    return 0;
}
struct Memory {
    uint64_t rss, peak, footprint, peakFootprint;
    uint64_t charge() const { return std::max(rss,footprint); }
};
Memory processMemory() {
    mach_task_basic_info_data_t m{};
    mach_msg_type_number_t n=MACH_TASK_BASIC_INFO_COUNT;
    check(task_info(mach_task_self(),MACH_TASK_BASIC_INFO,reinterpret_cast<task_info_t>(&m),&n)
          ==KERN_SUCCESS,"task_info failed");
    task_vm_info_data_t vm{};
    n=TASK_VM_INFO_COUNT;
    check(task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&vm),&n)
          ==KERN_SUCCESS,"task_vm_info failed");
    return {m.resident_size,m.resident_size_max,vm.phys_footprint,
            uint64_t(std::max<int64_t>(0,vm.ledger_phys_footprint_peak))};
}

constexpr uint32_t firstTier=1024;

uint64_t totalKvBytes(Dimensions d, uint32_t capacity) {
    return Cache::kvBytes(d,capacity)+Cache::kvBytes(d,capacity,true);
}

// Runtime BF16 rings, FP32 accumulators, PLE and index tails. Each Metal
// buffer is rounded independently, including both draft tail buffers.
uint64_t recurrentBytes(Dimensions d, uint32_t slots) {
    auto gdn=detail::up(slots*32*d.indexDim()*d.indexDim()*4,page)+detail::up(slots*4*d.wide()*2,page);
    auto ple=detail::up(slots*9*d.wide()*2,page)+detail::up(slots*16,page);
    auto tail=3*(d.indexDim()+d.rotary())*4;
    return d.layers/4*(3*gdn+detail::up(slots*tail,page))+ple+2*detail::up(tail,page);
}

IoOptions budget(ModelOptions& o, const ModelFiles& files) {
    check(o.capacity && o.capacity<=maxContextCapacity && o.maxDepth<=16 && o.ioSplit && o.ioSplit<=8,
          "expected context 1..131072, depth 0..16 and io-split 1..8");
    if (o.iphone18Pro) o.ramCapBytes=std::min(phoneCap,o.ramCapBytes);
    IoOptions io;
    io.ramCapBytes=o.ramCapBytes;
    io.ioSplit=o.ioSplit;
    io.noCache=o.noCache;
    io.pinDraft=o.maxDepth>0;
    if (o.profile==Profile::Mini) {
        io.otherBytes=128ull<<20;
        io.guardBytes=16ull<<20;
    } else {
        const auto d=Dimensions::from(files.header(Role::Core));
        // ExpertStreamer charges otherBytes + tileBytes for decode and
        // withholds a further tile at prefill. Count the physical tile once.
        const auto cache=totalKvBytes(d,std::min(o.capacity,firstTier))+recurrentBytes(d,o.maxDepth ? 2 : 1);
        const auto ple=files.header(Role::Ple).recordStride;
        // PLE uses one 4 KiB staging window per slot and a 4096-row cache.
        const auto pleBytes=16*4096+(io.noCache ? 0 : detail::up(4096*ple,page));
        // The process guard is charged separately by ExpertStreamer.
        constexpr uint64_t runtimeOverheadBytes = 256ull << 20;
        io.otherBytes=runtimeOverheadBytes+scratch+detail::up(d.wide()*4,page)+cache+pleBytes-io.tileBytes;
        if (o.maxDepth) {
            constexpr size_t hostIds=maxShortlistIds*sizeof(uint32_t);
            const auto uploadSlab=detail::up(hostIds,2*page);
            io.otherBytes+=hostIds+2*uploadSlab;
        }
    }
    if (!o.plePreloadRows.empty())
        io.otherBytes+=o.plePreloadRows.size()*files.header(Role::Ple).recordStride;
    if (o.guardBytes) io.guardBytes=*o.guardBytes;
    check(io.guardBytes<=io.ramCapBytes,"guard exceeds RAM cap");
    const auto& h=files.header(Role::Routed);
    const auto fixed=static_cast<__int128>(ResidentCoreLoader::plannedBytes(files))+h.headerBytes+
                     files.header(Role::Ple).headerBytes+uint64_t(io.slots)*h.recordStride+
                     ExpertStreamer::hotTableBytes(h)+io.otherBytes+io.tileBytes+io.guardBytes;
    check(fixed<=io.ramCapBytes,"RAM cap cannot fit core, staging, state, scratch and guard");
    if (auto available=availableMemory())
        check(fixed<=*available,"Insufficient Jetsam headroom for the core and inference arenas.");
    return io;
}

struct Snapshot {
    IoStats io;
    PleStats ple;
    uint64_t disk, commands;
    double gpu, stall;
    Clock::time_point clock;
};

PrefixVisualRecord descriptor(const VisualAttachment& v) {
    return {v.tokenOffset,v.t,v.h,v.w,0,v.contentHash};
}

bool validVisuals(std::span<const VisualAttachment> visuals,size_t length) {
    size_t end=0;
    for (const auto& v:visuals) {
        if (!v.t || !v.h || !v.w || v.tokenOffset<end || v.tokenOffset>=length ||
            size_t(v.h)*v.w>(length-v.tokenOffset)/v.t) return false;
        end=v.tokenOffset+size_t(v.t)*v.h*v.w;
    }
    return true;
}

struct Prefix {
    bool hasDraft=false;
    int32_t ropeDelta=0;
    Position lastPosition{};
    std::vector<uint32_t> tokens;
    std::vector<PrefixVisualRecord> visuals;

    bool matches(std::span<const uint32_t> prompt,std::span<const VisualAttachment> images,bool needDraft) const {
        if (tokens.empty() || (needDraft && !hasDraft) || prompt.size()<tokens.size() ||
            !std::equal(tokens.begin(),tokens.end(),prompt.begin())) return false;
        size_t i=0;
        for (const auto& v:images) {
            if (v.tokenOffset>=tokens.size()) break;
            if (i==visuals.size() || visuals[i++]!=descriptor(v)) return false;
        }
        return i==visuals.size();
    }
};

// The target consumes the token at each position. The draft consumes that
// position's feature together with the embedding of the following token.
struct PromptLayout {
    std::span<const VisualAttachment> visuals;
    std::vector<Position> positions;
    int32_t ropeDelta;
    uint32_t hidden;

    PromptLayout(std::span<const VisualAttachment> images,size_t start,size_t length,
                 int32_t previousDelta,uint32_t width) : visuals(images),hidden(width) {
        positions.reserve(length-start);
        int64_t s=int64_t(start)+(start ? int64_t(previousDelta) : 0);
        auto textUntil=[&](size_t end) {
            while (start+positions.size()<end) {
                auto p=uint32_t(s++);
                positions.push_back({p,p,p});
            }
        };
        for (const auto& v:images) {
            if (v.tokenOffset<start) continue;
            textUntil(v.tokenOffset);
            for (uint32_t ft=0;ft<v.t;++ft)
                for (uint32_t r=0;r<v.h;++r)
                    for (uint32_t c=0;c<v.w;++c)
                        positions.push_back({uint32_t(s+ft),uint32_t(s+r),uint32_t(s+c)});
            s+=std::max({v.t,v.h,v.w});
        }
        textUntil(length);
        ropeDelta=int32_t(s-int64_t(length));
    }

    std::vector<VisualScatter> scatter(size_t first,size_t count) const {
        std::vector<VisualScatter> rows;
        auto it=std::lower_bound(visuals.begin(),visuals.end(),first,[](const auto& v,size_t i) {
            return v.tokenOffset+size_t(v.t)*v.h*v.w<=i;
        });
        for (;it!=visuals.end() && it->tokenOffset<first+count;++it) {
            size_t start=std::max(first,it->tokenOffset);
            size_t end=std::min(first+count,it->tokenOffset+size_t(it->t)*it->h*it->w);
            rows.push_back({uint32_t(start-first),std::span(it->embeddings).subspan(
                            (start-it->tokenOffset)*hidden,(end-start)*hidden)});
        }
        return rows;
    }
};

// Price the actual batch widths, distinct routes and committed output under
// the analytical roofline model. Do not infer phone speed from Mac wall time.
void roofline(RooflinePhase& t, const RouteStats& r, const ModelFiles& files) {
    if (!t.tokens || files.header(Role::Core).hidden!=2048) return;
    const double stride=files.header(Role::Routed).recordStride;
    constexpr double flash=planFlashGBs*1e9, dram=planDramGBs*1e9, latency=planLatencyUs*1e-6;
    const double misses=t.demandRecords-t.hotRecords;
    const double f=misses*stride+double(page)*t.ple.misses;
    const auto& head=files.find("lm_head.weight");
    const auto& emb=files.find("model.language_model.embed_tokens.weight");
    double target=0,draft=0;
    for (const auto& e:files.entries()) {
        std::string_view name(e.name);
        if (name.starts_with("mtp.")) draft+=e.length;
        else if (&e!=&head && &e!=&emb && e.codec()!=Codec::I64) target+=e.length;
    }
    const double d=f+t.demandRecords*stride+r.targetCalls*(target+2*62'914'560)+
        (r.heads-r.shortlistHeads)*head.length+r.shortlistRows*head.rowBytes+
        r.drafts*draft+(r.targetRows+r.drafts+r.pairs)*emb.rowBytes+
        r.checkpoints*65'050'640.+r.historyBytes+r.rebases*13'587'200.+r.pairs*2112.;
    const double w=(t.predictions-t.useful)*stride, hidden=t.onTime*stride;
    const double router=r.forecasts*1'048'576.;
    const double exposed=std::min<double>(r.coldLayers,std::max(0.,misses-t.onTime));
    double serial=d/dram+f/flash+r.coldLayers*latency;
    double adjusted=std::max((f+w)/flash,(d+w+router)/dram+(f+w-hidden)/flash+exposed*latency);
    if (serial>0 && adjusted>0) {
        t.serialTokPerSec=t.tokens/serial;
        t.adjustedTokPerSec=t.tokens/adjusted;
        t.serialPct=100*serial/t.seconds;
        t.adjustedPct=100*adjusted/t.seconds;
    }
}
} // namespace

double physicalFootprintMB() { return processMemory().footprint/1e6; }

RoutingHistogram RoutingHistogram::empty(const Header& h) {
    return {h.layers,h.mtpLayers,h.experts,0,0,std::vector<uint64_t>((h.layers+h.mtpLayers)*h.experts)};
}

void RoutingHistogram::accumulate(const GpuRouteStats& counters) {
    totalRoutes+=counters.routes;
    totalActiveExperts+=counters.activeExperts;
    for (uint32_t l=0;l<layers+mtpLayers;++l)
        for (uint32_t e=0;e<experts;++e)
            counts[l*experts+e]+=counters.frequencies[l][e];
}

std::vector<HotExpert> readHotRanking(const std::filesystem::path& path) {
    std::ifstream in(path);
    std::string line;
    auto readLine=[&] {
        if (!std::getline(in,line)) return false;
        if (line.ends_with('\r')) line.pop_back();
        return true;
    };
    if (!readLine() || line!="layer\texpert\tcount") throw std::runtime_error("invalid ranking header");
    std::vector<HotExpert> entries;
    while (readLine()) {
        HotExpert r;
        std::istringstream row(line);
        if (line.find('-')!=line.npos || !(row>>r.layer>>r.expert>>r.count) || !(row>>std::ws).eof())
            throw std::runtime_error("invalid hot expert row");
        entries.push_back(r);
    }
    if (entries.empty()) throw std::runtime_error("empty hot ranking");
    return entries;
}

void ModelOptions::configureRanking(ExpertStreamer& pool, const ModelFiles& files,
                                    const std::filesystem::path& root) const {
    if (!ranking.empty()) return pool.setRanking(ranking);
    const auto& h=files.header(Role::Core);
    auto uuid=[[NSUUID alloc] initWithUUIDBytes:h.generation.data()].UUIDString;
    auto path=root/("hot-"+std::string(uuid.UTF8String)+".tsv");
    if (std::filesystem::exists(path)) return pool.setRanking(readHotRanking(path));
    if (files.ranking().front().count) return;
    std::vector<HotExpert> ranks;
    for (uint16_t e=0;e<h.experts;++e)
        for (uint16_t l=0;l<=h.layers;++l) ranks.push_back({l,e,0});
    pool.setRanking(ranks);
}

struct Qwen4Model::Impl {
    ModelOptions options;
    ModelFiles files;
    IoOptions io;
    Dimensions d;
    const uint32_t initialCapacity=std::min(options.capacity,firstTier);
    const uint64_t baseKvBytes=totalKvBytes(d,initialCapacity);
    MetalContext metal;
    ResidentCoreLoader core;
    ExpertStreamer experts;
    PleStreamer ple;
    Kernels gpu;
    Cache target, draft;
    uint32_t peakWrittenKvTokens=0;
    Arena arena;
    View last;
    RouteStats routes;
    RoutingHistogram hist_;
    Prefix live;
    struct PreReplySnapshot : Prefix {
        uint32_t length=0;
        std::array<uint32_t,2> history{};
        View targetState, logits, winner;
        std::vector<std::byte> draftState, lastState;
    } lastPreReplySnapshot_;
    std::unique_ptr<PrefixCacheStore> prefixStore_;

    Impl(const std::filesystem::path& path, ModelOptions o)
        : options(std::move(o)), files(path,options.profile), io(budget(options,files)),
          d(Dimensions::from(files.header(Role::Core))), metal{"src/shaders/qwen4_kernels.metal",options.gpuGate},
          core(files,metal), experts(files,metal,io),
          ple(files,metal,options.ioSplit,16,options.noCache,options.pleMode,options.pleTopK), gpu(metal),
          target(metal,d,initialCapacity,false,options.maxDepth ? 16 : 1), draft(metal,d,initialCapacity,true,1),
          arena(metal,scratch,true), last{metal.resident(detail::up(d.wide()*4,page)),0,d.wide()*4} {
        if (!options.plePreloadRows.empty() || options.pleResidentOnly)
            ple.prewarm(options.plePreloadRows,options.pleResidentOnly);
        if (options.collectRoutingHist) hist_=RoutingHistogram::empty(files.header(Role::Core));
        options.configureRanking(experts,files,path);
        experts.setPendingBytes(0);
        if (options.profile!=Profile::Mini && !options.noCache) core.prewarmTopRows();
        if (!options.prefixCacheDir.empty())
            prefixStore_=std::make_unique<PrefixCacheStore>(options.prefixCacheDir,
                prefixIdentity(),options.prefixCacheMaxBytes);
    }

    PrefixModelIdentity prefixIdentity() const {
        return {files,d,target.narrow(),{options.moeRoute,options.pleMode,options.pleTopK,
                                         options.pleResidentOnly,options.plePreloadRows}};
    }

    uint64_t extraKvBytes(uint64_t bytes) const {
        return bytes>baseKvBytes ? bytes-baseKvBytes : 0;
    }
    Memory memory() const {
#ifdef Q4IOS_TESTING
        if (test::processCharge) {
            const auto bytes=test::processCharge(experts.hotCount());
            return {bytes,bytes,bytes,bytes};
        }
#endif
        return processMemory();
    }
    uint64_t unfaultedKvBytes() const {
        const auto cap=target.capacity();
        if (options.profile==Profile::Mini || !cap || peakWrittenKvTokens>=cap) return 0;
        const auto total=totalKvBytes(d,cap);
        return total-uint64_t(static_cast<__int128>(total)*peakWrittenKvTokens/cap);
    }
    uint64_t transientReserveBytes() const {
        if (options.profile==Profile::Mini) return 0;
        // KV rows fault in as the context fills. Embeddings, PLE and Metal
        // can also grow between a pool resize and the next GPU fence.
        return std::min<uint64_t>(128ull<<20,options.ramCapBytes/64)+unfaultedKvBytes();
    }
    uint64_t snapshotBytes(size_t tokens,size_t images,bool needDraft) const {
        return detail::up(target.snapshotBytes(),page)+detail::up((d.vocab+1)*4,page)+
               detail::up(last.bytes,page)+(needDraft ? detail::up(draft.snapshotBytes(),page) : 0)+
               detail::up(tokens*sizeof(uint32_t)+images*sizeof(PrefixVisualRecord),page);
    }
    void prepareVision(uint64_t bytes=0) {
        if (!files.hasVisual()) {
            auto issue=files.visualIssue();
            throw std::runtime_error(issue.empty() ? "Missing visual_encoder.q4moe" :
                                    "Cannot use visual_encoder.q4moe ("+std::string(issue)+")");
        }
        bytes=std::max(bytes,files.header(Role::Visual).fileBytes+scratch);
        const auto required=static_cast<__int128>(bytes)+io.guardBytes;
        const auto stride=files.header(Role::Routed).recordStride;
        const size_t hot=experts.hotCount();
        const auto reclaimable=static_cast<__int128>(hot)*stride;
        auto free=static_cast<__int128>(options.ramCapBytes)-memory().charge();
        check(free+reclaimable>required,"Insufficient RAM cap for the vision encoder.");
        if (auto available=availableMemory()) {
            check(*available+reclaimable>required,"Insufficient Jetsam headroom for the vision encoder.");
            free=std::min<__int128>(free,*available);
        }
        size_t keep=std::min<__int128>(hot,(free+reclaimable-required-1)/stride);
        if (options.iphone18Pro) {
            // Also honor the phone ledger when part of the KV allocation is still untouched.
            const size_t slots=(bytes+stride-1)/stride, budget=experts.budget().decode;
            keep=std::min<size_t>(keep,budget>slots ? budget-slots : 0);
        }
        if (keep<hot) {
            experts.resize(Phase::Decode,keep,[]{return true;});
            check(memory().charge()+required<options.ramCapBytes,"Insufficient RAM cap after vision eviction.");
            if (auto available=availableMemory())
                check(*available>required,"Insufficient Jetsam headroom after vision eviction.");
        }
    }
    EncodedImage encodeImage(std::span<const uint8_t> bytes,const std::filesystem::path* path,
                             const VisionOptions& limits) {
        @autoreleasepool {
            prepareVision();
            // Recheck the actual decode and resized grid separately. Rounding
            // a very narrow image up to a patch block can exceed maxPixels.
            return VisionEncoder::encodeImage(files,metal,bytes,path,limits,
                                              [&](uint64_t needed) { prepareVision(needed); });
        }
    }
    void clearSession(bool shrink) {
        live={};
        lastPreReplySnapshot_={};
        target.reset();
        draft.reset();
        if (shrink) {
            target.resizeCapacity(metal,initialCapacity);
            draft.resizeCapacity(metal,initialCapacity);
            peakWrittenKvTokens=0;
            experts.setExtraBytes(0);
        }
    }
    const Prefix* match(std::span<const uint32_t> prompt,std::span<const VisualAttachment> visuals,
                        bool needDraft) const {
        // Only the saved prompt has logits for its final ID.
        if (prompt.size()>live.tokens.size() && live.matches(prompt,visuals,needDraft)) return &live;
        const auto& saved=lastPreReplySnapshot_;
        if (saved.length && saved.matches(prompt,visuals,needDraft)) return &saved;
        return nullptr;
    }
    void reuse(const Prefix* prefix) {
        const auto& saved=lastPreReplySnapshot_;
        if (!prefix) {
            clearSession(false);
            return;
        }
        if (prefix==&saved) {
            auto state=saved.targetState;
            target.restoreSnapshot({state.data<std::byte>(),state.bytes},saved.length,saved.history,
                                   saved.ropeDelta,state);
            if (saved.hasDraft) draft.restoreSnapshot(saved.draftState,saved.length-1,saved.history,saved.ropeDelta);
            else draft.reset();
            std::memcpy(last.data<void>(),saved.lastState.data(),last.bytes);
        }
        // An interrupted suffix can dirty the live slots, but all writes
        // still start after the saved prompt's append-only KV rows.
        live={};
    }
    void prepareSnapshot(bool needDraft) {
        auto& saved=lastPreReplySnapshot_;
        saved.length=0;
        if (!saved.targetState.bytes) {
            auto n=target.snapshotBytes();
            saved.targetState={metal.resident(detail::up(n,page)),0,n};
        }
        if (!saved.logits.bytes) {
            size_t n=d.vocab*sizeof(float);
            saved.logits={metal.resident(detail::up(n+4,page)),0,n};
            saved.winner={saved.logits.buffer,n,4};
        }
        if (needDraft) saved.draftState.resize(draft.snapshotBytes());
        saved.lastState.resize(last.bytes);
    }
    void savePrefill(std::span<const uint32_t> prompt, bool needDraft, const PromptLayout& layout,
                     View logits, View winner) {
        // Reuse the snapshot storage across turns. The prefill tile has
        // already retired, so the SSM copy can use its memory headroom.
        prepareSnapshot(needDraft);
        auto& saved=lastPreReplySnapshot_;
        std::memcpy(saved.logits.data<void>(),logits.data<void>(),logits.bytes);
        *saved.winner.data<uint32_t>()=*winner.data<uint32_t>();
        saved.tokens.assign(prompt.begin(),prompt.end());
        saved.visuals.clear();
        for (const auto& v:layout.visuals) saved.visuals.push_back(descriptor(v));
        saved.ropeDelta=layout.ropeDelta;
        saved.lastPosition=layout.positions.back();
        target.saveSnapshot({saved.targetState.data<std::byte>(),saved.targetState.bytes});
        if (needDraft) draft.saveSnapshot(saved.draftState);
        std::memcpy(saved.lastState.data(),last.data<void>(),last.bytes);
        saved.history=target.history();
        saved.hasDraft=needDraft;
        saved.length=uint32_t(prompt.size());
    }

    PrefixSnapshotIO diskSnapshot() const {
        const auto& saved=lastPreReplySnapshot_;
        PrefixSnapshotIO io;
        io.meta={saved.tokens,saved.visuals,saved.ropeDelta,saved.lastPosition,saved.history,
                 *saved.winner.data<uint32_t>(),saved.hasDraft,true};
        auto& src=io.source;
        src.targetRecurrent={saved.targetState.data<std::byte>(),saved.targetState.bytes};
        src.targetKv=[this,n=saved.length](const auto& visit) { target.visitKvPrefixSlices(n,visit); };
        src.last=saved.lastState;
        src.logits={saved.logits.data<std::byte>(),saved.logits.bytes};
        if (saved.hasDraft) {
            src.draftRecurrent=saved.draftState;
            src.draftKv=[this,n=saved.length-1](const auto& visit) { draft.visitKvPrefixSlices(n,visit); };
        }
        return io;
    }

    uint32_t tier(uint32_t needed) const {
        uint32_t capacity=initialCapacity;
        while (capacity<needed) capacity=std::min(options.capacity,capacity*2);
        return capacity;
    }
    bool evictForHeadroom(Phase phase, size_t keep, __int128 required, const GenerationControl& control) {
        const auto stride=files.header(Role::Routed).recordStride;
        unsigned waits=0;
        for (;;) {
            const auto before=experts.hotCount();
            // Only evict, even across the draft pinning threshold.
            @autoreleasepool { experts.resize(phase,keep,[]{ return true; }); }
            if (control.cancelled && control.cancelled()) return false;
            const auto liveHot=experts.hotCount();
            auto current=memory().charge();
            // GPU-used slots can stay charged briefly after their last owner
            // releases them. Wait only for a real process-cap deficit.
            unsigned stalled=0;
            while (liveHot<before && current+required>options.ramCapBytes && waits<8 && stalled<2) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                ++waits;
                if (control.cancelled && control.cancelled()) return false;
                const auto next=memory().charge();
                stalled=next<current ? 0 : stalled+1;
                current=next;
            }
            if (!liveHot || (keep<before && liveHot>=before)) break;
            uint64_t deficit=current+required>options.ramCapBytes ? uint64_t(current+required-options.ramCapBytes) : 0;
            if (auto avail=availableMemory(); avail && *avail<required)
                deficit=std::max<uint64_t>(deficit,uint64_t(required-*avail));
            if (!deficit) break;
            const auto drop=std::max<size_t>(1,(deficit+stride-1)/stride);
            keep=drop<liveHot ? liveHot-drop : 0;
        }
        return true;
    }
    bool growContext(uint32_t capacity, const GenerationControl& control, RooflineTelemetry& t, Phase phase) {
        auto start=Clock::now();
        const auto oldKv=totalKvBytes(d,target.capacity()), newKv=totalKvBytes(d,capacity);
        const auto deltaKv=newKv-oldKv;
        // AGX can retain every old KV buffer until the entire new tier is
        // resident. Leave room for decode scratch and pipeline allocations too.
        const auto oldKey=Cache::singleKeyBytes(d,target.capacity());
        const auto kvOverlap=options.profile==Profile::Mini ? oldKey :
                             oldKv+std::max<uint64_t>(oldKey,16ull<<20);
        const auto peakExtra=std::max(phase==Phase::Prefill ? tile : 0,kvOverlap);
        const auto stride=files.header(Role::Routed).recordStride;
        const auto hot=experts.hotCount();
        const auto reclaimable=uint64_t(hot)*stride;
        const auto free=static_cast<__int128>(options.ramCapBytes)-memory().charge()+reclaimable;
        const auto required=static_cast<__int128>(deltaKv)+peakExtra+io.guardBytes;
        check(free>=required,"Insufficient RAM cap to expand the context KV cache.");
        if (auto avail=availableMemory())
            check(static_cast<__int128>(*avail)+reclaimable>=required,
                  "Insufficient Jetsam headroom to expand the context KV cache.");

        // Cancellation during growth leaves the previous prompt available.
        const auto& saved=lastPreReplySnapshot_;
        const auto retained=saved.length ? snapshotBytes(saved.length,saved.visuals.size(),saved.hasDraft) : 0;
        struct Reservation {
            ExpertStreamer& experts;
            uint64_t extra;
            ~Reservation() {
                experts.setPendingBytes(0);
                experts.setExtraBytes(extra);
            }
        } reservation{experts,extraKvBytes(oldKv)+retained};
        experts.setExtraBytes(extraKvBytes(newKv)+retained);
        experts.setPendingBytes(deltaKv+peakExtra);
        const size_t keep=free>required ? std::min<__int128>(hot,(free-required)/stride) : 0;
        if (!evictForHeadroom(phase,keep,required,control)) return false;
        check(memory().charge()+required<=options.ramCapBytes,
              "Insufficient RAM after evicting experts for KV growth.");
        if (auto available=availableMemory())
            check(*available>=required,"Insufficient Jetsam headroom to expand the context KV cache.");
        try {
            target.resizeCapacity(metal,capacity);
            draft.resizeCapacity(metal,capacity);
            peakWrittenKvTokens=target.length();
        } catch (...) {
            reservation.extra=0;
            clearSession(true);
            throw;
        }
        reservation.extra=extraKvBytes(newKv)+retained;
        t.resizeSeconds+=elapsed(start);
        return true;
    }

    bool loadDisk(const std::filesystem::path& path, RooflineTelemetry& t, Phase phase,
                  const PrefixCacheStore::Candidate* candidate=nullptr) {
        auto& saved=lastPreReplySnapshot_;
        auto prepare=[&](const PrefixSnapshotIO::Metadata& m,PrefixSnapshotIO::Targets& dst) {
            // Generation has already preflighted the entire requested prompt.
            // An explicit load only needs room for this file's token count.
            if (!m.hasLogits || m.tokens.size()>options.capacity) return false;
            const auto n=uint32_t(m.tokens.size());
            if (n>target.capacity() && !growContext(tier(n),{},t,phase)) return false;
            const auto bytes=snapshotBytes(n,m.visuals.size(),m.hasDraft);
            const auto retained=saved.length ? snapshotBytes(saved.length,saved.visuals.size(),saved.hasDraft) : 0;
            const auto needed=io.guardBytes+(bytes>retained ? bytes-retained : 0);
            experts.setExtraBytes(extraKvBytes(totalKvBytes(d,target.capacity()))+bytes);
            if (!evictForHeadroom(phase,experts.hotCount(),needed,{})) return false;
            if (memory().charge()+needed>options.ramCapBytes) return false;
            if (auto available=availableMemory(); available && *available<needed) return false;
            live={};
            prepareSnapshot(m.hasDraft);
            saved.tokens.assign(m.tokens.begin(),m.tokens.end());
            saved.visuals.assign(m.visuals.begin(),m.visuals.end());
            saved.ropeDelta=m.ropeDelta;
            saved.lastPosition=m.lastPosition;
            saved.history=m.history;
            saved.hasDraft=m.hasDraft;
            *saved.winner.data<uint32_t>()=m.winner;
            dst.targetRecurrent={saved.targetState.data<std::byte>(),saved.targetState.bytes};
            dst.targetKv=[this,n](const auto& visit) { target.visitKvPrefixSlices(n,visit); };
            dst.last=saved.lastState;
            dst.logits={saved.logits.data<std::byte>(),saved.logits.bytes};
            if (saved.hasDraft) {
                dst.draftRecurrent=saved.draftState;
                dst.draftKv=[this,n](const auto& visit) { draft.visitKvPrefixSlices(n-1,visit); };
            }
            return true;
        };
        try {
            bool loaded=candidate ? prefixStore_->load(*candidate,prepare,t.prefixCacheReadBytes) :
                PrefixCacheStore::loadFile(path,prefixIdentity(),prepare);
            if (loaded) {
                saved.length=uint32_t(saved.tokens.size());
                reuse(&saved);
                return true;
            }
        } catch (const std::exception&) {
            // Never publish a partially restored snapshot.
        }
        clearSession(false);
        experts.setExtraBytes(extraKvBytes(totalKvBytes(d,target.capacity())));
        return false;
    }

    size_t hotCapacity(uint64_t charge, __int128 reserve) const {
        const auto stride=files.header(Role::Routed).recordStride;
        const auto hot=experts.hotCount();
        const auto headroom=static_cast<__int128>(options.ramCapBytes)-charge-reserve;
        if (headroom>=0) return hot+size_t(headroom/stride);
        const auto drop=size_t((-headroom+stride-1)/stride);
        return drop<hot ? hot-drop : 0;
    }
    void resize(Phase phase, RooflineTelemetry& t, size_t maximum,
                const std::function<bool()>& interrupt) {
        auto begin=Clock::now();
        const auto reserve=static_cast<__int128>(io.guardBytes)+(phase==Phase::Prefill ? tile : 0)
                           +transientReserveBytes();
        const auto cap=hotCapacity(memory().charge(),reserve);
        @autoreleasepool { experts.resize(phase,std::min(cap,maximum),interrupt); }
        // Metal allocation overhead and page rounding are not in recordStride.
        const auto charge=memory().charge();
        if (charge+reserve>options.ramCapBytes && experts.hotCount())
            evictForHeadroom(phase,hotCapacity(charge,reserve),reserve,{});
        t.resizeSeconds+=elapsed(begin);
        sampleMemory(t,phase,true);
    }
    Memory sampleMemory(RooflineTelemetry& t, Phase phase=Phase::Decode, bool allowTrim=false) {
        auto m=memory();
        const auto hardLimit=options.ramCapBytes-io.guardBytes;
        // Only trim at a fence, when no command still owns a hot expert.
        if (allowTrim && experts.hotCount()) {
            const auto softMargin=options.profile==Profile::Mini ? 0 :
                                  std::min<uint64_t>(32ull<<20,options.ramCapBytes/256);
            const auto trimTarget=hardLimit>softMargin ? hardLimit-softMargin : 0;
            if (m.charge()>trimTarget) {
                const auto start=Clock::now();
                const auto restoreMargin=options.profile==Profile::Mini ? 0 :
                                         std::min<uint64_t>(64ull<<20,options.ramCapBytes/128);
                const auto reserve=static_cast<__int128>(io.guardBytes)+restoreMargin;
                evictForHeadroom(phase,hotCapacity(m.charge(),reserve),reserve,{});
                m=memory();
                // A second fault during reclamation may consume the margin.
                // Fall back to the mandatory guard if slots are still available.
                if (restoreMargin && m.charge()>hardLimit && experts.hotCount()) {
                    evictForHeadroom(phase,hotCapacity(m.charge(),io.guardBytes),io.guardBytes,{});
                    m=memory();
                }
                t.resizeSeconds+=elapsed(start);
            }
        }
        t.peakRssMB=std::max(t.peakRssMB,m.peak/1e6);
        t.peakFootprintMB=std::max(t.peakFootprintMB,m.peakFootprint/1e6);
        check(m.charge()<=hardLimit,"process footprint or RSS reached guarded RAM cap");
        if (auto bytes=availableMemory()) {
            t.availableMB=*bytes/1e6;
            if (t.minAvailableMB<0 || t.availableMB<t.minAvailableMB) t.minAvailableMB=t.availableMB;
        }
        return m;
    }
    Snapshot begin(bool decode) {
        routes={};
        routes.prefetch=decode && options.prefetch;
        routes.segmented=options.segmented;
        gpu.resetRouteStats();
        return {experts.stats(),ple.pleStats(),diskReads(),gpu.submissions(),gpu.gpuSeconds(),gpu.stallSeconds(),Clock::now()};
    }
    RooflinePhase finish(Snapshot start, size_t tokens, RooflineTelemetry& telemetry, Phase phase,
                         bool final=true) {
        RooflinePhase t;
        t.seconds=elapsed(start.clock);
        auto ioEnd=experts.stats();
        t.tokens=tokens;
        t.targetCalls=routes.targetCalls;
        t.commands=gpu.submissions()-start.commands;
        auto disk=diskReads();
        t.diskReadBytes=disk>=start.disk ? disk-start.disk : 0;
        peakWrittenKvTokens=std::max(peakWrittenKvTokens,target.length());
        auto mem=sampleMemory(telemetry,phase,true);
        t.hotSlots=experts.hotCount();
        t.residentMB=mem.rss/1e6;
        t.footprintMB=mem.footprint/1e6;
        t.diskGBs=t.diskReadBytes/1e9/t.seconds;
        t.predictions=ioEnd.speculative-start.io.speculative;
        t.useful=ioEnd.useful-start.io.useful;
        t.onTime=ioEnd.onTime-start.io.onTime;
        const auto& counters=gpu.routeStats();
        t.routes=counters.routes;
        t.activeExperts=counters.activeExperts;
        t.meanActiveK=t.routes ? double(t.activeExperts)/t.routes : 0.0;
        // Progress callbacks see cumulative counters. Add each phase only once.
        if (final && options.collectRoutingHist) hist_.accumulate(counters);
        t.entropySum=counters.entropySum;
        t.top1Sum=counters.top1Sum;
        t.demandRecords=routes.records+counters.pinnedRecords;
        t.hotRecords=routes.hot+counters.pinnedRecords;
        t.dynamicHits=ioEnd.dynamicHits-start.io.dynamicHits;
        t.promotions=ioEnd.promotions-start.io.promotions;
        t.evictions=ioEnd.evictions-start.io.evictions;
        auto pleEnd=ple.pleStats();
        t.ple={pleEnd.hits-start.ple.hits,pleEnd.misses-start.ple.misses,pleEnd.diskBytes-start.ple.diskBytes,
               pleEnd.bypassed-start.ple.bypassed};
        t.readBytes=ioEnd.readBytes-start.io.readBytes;
        auto ns=ioEnd.busyNs-start.io.busyNs;
        if (ns) t.effectiveGBs=double(t.readBytes)/ns;
        if (t.predictions) t.prefetchPct=100.*t.useful/t.predictions;
        if (t.demandRecords) t.hotPct=100.*t.hotRecords/t.demandRecords;
        if (tokens) {
            t.tokPerSec=tokens/t.seconds;
            t.coldBytesPerTok=double(t.demandRecords-t.hotRecords)*files.header(Role::Routed).recordStride/tokens;
            t.coldFlashMBPerTok=t.coldBytesPerTok/1e6;
            t.dramRoutedMBPerTok=double(t.demandRecords)*files.header(Role::Routed).recordStride/tokens/1e6;
            t.gpuMsPerTok=(gpu.gpuSeconds()-start.gpu)*1000/tokens;
            t.exposedIoMsPerTok=(gpu.stallSeconds()-start.stall)*1000/tokens;
            t.wallMsPerTok=t.seconds*1000/tokens;
            t.hostOverheadMsPerTok=t.wallMsPerTok-t.gpuMsPerTok-t.exposedIoMsPerTok;
            t.hostOverheadPct=100*t.hostOverheadMsPerTok/t.wallMsPerTok;
            if (phase==Phase::Decode) roofline(t,routes,files);
        }
        return t;
    }

    Generation run(std::span<const uint32_t> prompt, std::span<const VisualAttachment> visuals,
                   uint32_t limit, uint32_t depth,
                   const Sampling& sampling, const GenerationControl& control) {
        const auto activeCap=control.contextLimit.value_or(options.capacity);
        check(activeCap && activeCap<=options.capacity,"context limit exceeds model capacity");
        check(!prompt.empty() && prompt.size()<=activeCap && limit<=activeCap-prompt.size()
              && depth<=options.maxDepth,"empty prompt, context overflow or invalid MTP depth");
        check(validVisuals(visuals,prompt.size()),"invalid, unsorted or overlapping visual runs");
        Generation g;
        auto& t=g.telemetry;
        t.moeTopK=options.moeRoute.topK;
        t.moeAdaptiveMass=options.moeRoute.adaptiveMass;
        t.moeAdaptiveMinK=options.moeRoute.adaptiveMinK;
        t.pleMode=ple.mode();
        t.pleTopK=ple.topK();
        t.pleResidentBytes=ple.residentBytes();
        t.guardBytes=io.guardBytes;
        t.residentCoreBytes=core.allocatedBytes();
        t.embedCacheBytes=core.embedCacheBytes();
        t.ssmSlots=target.activeWidth();
        for (uint32_t i=0;i<d.layers;++i) if (i%4!=3) {
            t.ssmBytes+=target.gdn(i).ssm.buffer.size();
            t.convBytes+=target.gdn(i).ring.buffer.size();
        }
        t.depth=depth;
        t.ngramDraftDepth=sampling.ngramDraftDepth;
        t.maxSpecColdRecords=sampling.matchSeed ? 0 : sampling.maxSpecColdRecords;
        t.ioSplit=options.ioSplit;
        t.capacity=activeCap;
        t.allocatedCapacity=target.capacity();
        t.capMB=options.ramCapBytes/1e6;
        t.noCache=options.noCache;
        t.prefetch=control.prefetch.value_or(options.prefetch);
        t.segmented=options.segmented;
        t.iphone18Pro=options.iphone18Pro;
        gpu.discard();
        auto cancelled=[&] { return control.cancelled && control.cancelled(); };
        bool session=control.reusePrefix;
        size_t maximum=options.hotLimit;
        // No growth after a memory pressure event in this request, including when
        // switching from the prefill tile to the larger decode pool.
        auto tune=[&](Phase phase) {
            bool warning=control.memoryWarning && control.memoryWarning();
            auto pressure=control.pressure ? control.pressure(t.availableMB) : Pressure::Normal;
            if (session && (warning || pressure==Pressure::Critical)) {
                session=false;
                lastPreReplySnapshot_={};
                experts.setExtraBytes(extraKvBytes(totalKvBytes(d,target.capacity())));
            }
            if (pressure==Pressure::Normal) return;
            if (pressure==Pressure::ThermalCritical) {
                depth=0;
                t.depth=0;
                return;
            }
            bool critical=pressure==Pressure::Critical;
            depth=critical || !depth ? 0 : depth-1;
            t.depth=depth;
            auto count=experts.hotCount();
            // Never re-pin a different set while shrinking across the
            // all-or-nothing draft-layer threshold.
            maximum=critical || count/2<d.experts ? 0 : count/2;
            if (count) {
                auto start=Clock::now();
                experts.resize(phase,maximum);
                t.resizeSeconds+=elapsed(start);
                auto mem=sampleMemory(t,phase,true);
                auto& current=phase==Phase::Prefill ? t.prefill : t.decode;
                current.footprintMB=mem.footprint/1e6;
                current.residentMB=mem.rss/1e6;
            }
        };
        auto enter=[&](Phase phase) {
            if (control.pressure) {
                sampleMemory(t,phase,true);
                tune(phase);
            }
            resize(phase,t,maximum,control.interruptFill);
            tune(phase);
        };
        if (cancelled()) return g;
        const bool needDraft=session ? options.maxDepth>0 : depth>0;
        const auto* prefix=session ? match(prompt,visuals,needDraft) : nullptr;
        const auto requested=uint32_t(prompt.size());
        if (session && prefixStore_) {
            const auto memLen=prefix ? prefix->tokens.size() : 0;
            std::vector<PrefixVisualRecord> records;
            for (const auto& v:visuals) records.push_back(descriptor(v));
            auto candidates=prefixStore_->findCandidates(prompt,records,needDraft);
            if (!candidates.empty() && candidates.front().tokenCount>memLen) {
                if (requested>target.capacity() && !growContext(tier(requested),control,t,Phase::Prefill)) return g;
                auto start=Clock::now();
                for (const auto& c:candidates) {
                    if (c.tokenCount<=memLen) break;
                    if (cancelled()) return g;
                    // A failed streaming read may already have overwritten the
                    // old KV. loadDisk clears both prefixes before we retry.
                    prefix=nullptr;
                    // An exact hit skips the tile and can keep a decode-sized pool.
                    const auto phase=c.tokenCount==requested ? Phase::Decode : Phase::Prefill;
                    if (loadDisk(c.path,t,phase,&c)) {
                        prefix=&lastPreReplySnapshot_;
                        t.prefixCacheHit=true;
                        break;
                    }
                }
                t.prefixCacheLoadSeconds=elapsed(start);
                if (cancelled()) return g;
            }
        }
        const size_t startPos=prefix ? prefix->tokens.size() : 0;
        const auto lastPosition=prefix ? prefix->lastPosition : Position{};
        for (const auto& v:visuals) {
            // A fully cached image needs only its descriptor on follow-up turns.
            if (v.tokenOffset<startPos && v.embeddings.empty()) continue;
            check(v.embeddings.size()==size_t(v.t)*v.h*v.w*d.h,"visual embedding shape mismatch");
        }
        PromptLayout layout(visuals,startPos,prompt.size(),prefix ? prefix->ropeDelta : 0,d.h);
        // Preflight growth before touching either prefix. For smaller
        // requests, choose the prefix first so we can discard stale rows.
        const bool growing=requested>target.capacity();
        const bool exact=startPos==prompt.size();
        auto restore=[&] {
            if (t.prefixCacheHit) {
                if (exact) t.prefill.seconds=t.prefixCacheLoadSeconds;
                return;
            }
            auto start=Clock::now();
            reuse(prefix);
            if (exact) t.prefill.seconds=elapsed(start);
        };
        if (!growing) restore();
        const auto keepFloor=std::max(requested,lastPreReplySnapshot_.length);
        const auto desiredCap=tier(keepFloor);
        if (growing) {
            if (!growContext(desiredCap,control,t,Phase::Prefill)) return g;
            restore();
        } else if (desiredCap<target.capacity()) {
            auto start=Clock::now();
            try {
                target.resizeCapacity(metal,desiredCap);
                draft.resizeCapacity(metal,desiredCap);
                peakWrittenKvTokens=0;
            } catch (...) {
                clearSession(true);
                throw;
            }
            t.resizeSeconds+=elapsed(start);
        }
        experts.setExtraBytes(extraKvBytes(totalKvBytes(d,target.capacity()))+
                              (session ? snapshotBytes(prompt.size(),visuals.size(),needDraft) : 0));
        t.reusedTokens=startPos;
        auto updateCache=[&] {
            t.allocatedCapacity=target.capacity();
            t.kvBytes=totalKvBytes(d,target.capacity());
            t.cacheBytes=t.kvBytes+recurrentBytes(d,t.ssmSlots);
        };
        updateCache();
        View initial, logits, winner;
        if (exact) {
            initial=sampling.greedy ? lastPreReplySnapshot_.winner : lastPreReplySnapshot_.logits;
            t.contextTokens=prompt.size();
            auto mem=sampleMemory(t,Phase::Decode,true);
            t.prefill.hotSlots=experts.hotCount();
            t.prefill.footprintMB=mem.footprint/1e6;
            t.prefill.residentMB=mem.rss/1e6;
        }
        // Drain temporary Metal owners before charging the recurrent
        // snapshot or filling the decode pool, even for a long-lived caller.
        else @autoreleasepool {
            struct PendingTile {
                ExpertStreamer& experts;
                bool active=true;
                explicit PendingTile(ExpertStreamer& e) : experts(e) { experts.setPendingBytes(tile); }
                void clear() { experts.setPendingBytes(0); active=false; }
                ~PendingTile() { if (active) clear(); }
            } pending(experts);
            enter(Phase::Prefill);
            if (cancelled()) return g;
            if (auto bytes=availableMemory())
                check(*bytes>=tile+io.guardBytes,
                      "Insufficient Jetsam headroom for a prefill tile.");
            arena.rewind();
            Arena work(metal,tile);
            pending.clear();
            Decoder decoder(gpu,work,files,core,experts,ple,nullptr,&routes,options.moeRoute);
            auto start=begin(false);
            if (needDraft && startPos) {
                // The draft ends one pair earlier than the target. Pair
                // the cached feature with the first new token exactly once.
                work.rewind();
                decoder.rebase(draft,prompt.subspan(startPos,1),last,{&lastPosition,1},layout.scatter(startPos,1));
                gpu.submit();
                if (cancelled()) return g;
            }
            for (size_t pos=startPos;pos<prompt.size();pos+=defaultPrefillChunk) {
                @autoreleasepool {
                    work.rewind();
                    auto n=std::min<size_t>(defaultPrefillChunk,prompt.size()-pos);
                    bool final=pos+n==prompt.size();
                    auto positions=std::span(layout.positions).subspan(pos-startPos,n);
                    auto y=decoder.prefill(target,prompt.subspan(pos,n),final,positions,layout.scatter(pos,n));
                    auto pairs=n-size_t(final);
                    size_t pitch=d.wide()*4;
                    if (needDraft && pairs)
                        decoder.rebase(draft,prompt.subspan(pos+1,pairs),y.streams.sub(0,pairs*pitch),
                                       positions.first(pairs),layout.scatter(pos+1,pairs));
                    if (final) {
                        gpu.copy(y.streams.sub((n-1)*pitch,pitch),last);
                        // A saved prompt can be sampled again with different
                        // settings. Stateless top-k needs only the pairs.
                        const bool gpuTopK=limit && sampling.usesGpuTopK();
                        if (session || (limit && !sampling.greedy && !gpuTopK)) {
                            logits=arena.floats(d.vocab);
                            gpu.copy(y.logits,logits);
                        }
                        if (gpuTopK) {
                            initial=gpu.topkLogits(y.logits,d.vocab,sampling.topK);
                            // The first unmasked pair is also the greedy winner.
                            if (session) winner=initial.sub(0,sizeof(uint32_t));
                        } else {
                            if (sampling.greedy || session) winner=gpu.argmax(y.logits,d.vocab);
                            initial=sampling.greedy ? winner : logits;
                        }
                    }
                    gpu.submit();
#ifdef Q4IOS_TESTING
                    if (test::onPrefillChunk) test::onPrefillChunk(n,work.peakMark(),y.logits);
#endif
                    if (control.progress || control.pressure || control.memoryWarning) {
                        t.contextTokens=pos+n;
                        t.prefill=finish(start,pos+n-startPos,t,Phase::Prefill,false);
                        tune(Phase::Prefill);
                        t.prefill.hotSlots=experts.hotCount();
                        if (control.progress) control.progress({},t);
                    }
                    if (cancelled()) {
                        if (options.collectRoutingHist) t.prefill=finish(start,pos+n-startPos,t,Phase::Prefill);
                        return g;
                    }
                }
            }
            t.prefill=finish(start,prompt.size()-startPos,t,Phase::Prefill);
            t.contextTokens=prompt.size();
        }
        target.setRopeDelta(layout.ropeDelta);
        draft.setRopeDelta(layout.ropeDelta);
        if (session && !exact) {
            if (cancelled()) return g;
            // A target-only model can extend a disk prefix made with MTP.
            // The old draft stops at the original prefix and is now stale.
            if (!needDraft && draft.length()) draft.reset();
            savePrefill(prompt,needDraft,layout,logits,winner);
            if (prefixStore_ && prompt.size()>=options.prefixCacheMinTokens) {
                // The prefill commands have retired. Decode has not yet appended
                // a single row to either the target or the one-pair-short draft.
                check(target.length()==requested && draft.length()==(needDraft ? requested-1 : 0),
                      "inconsistent prefill KV length");
                auto start=Clock::now();
                t.prefixCacheSaved=prefixStore_->save(diskSnapshot(),t.prefixCacheWriteBytes);
                t.prefixCacheSaveSeconds=elapsed(start);
            }
        }
        if (!limit) {
            if (session) live=lastPreReplySnapshot_;
            return g;
        }
        enter(Phase::Decode);
        if (cancelled()) return g;
        Decoder decoder(gpu,arena,files,core,experts,ple,nullptr,&routes,options.moeRoute);
        auto start=begin(true);
        routes.prefetch=t.prefetch;
        MtpSpeculative mtp(gpu,arena,decoder,target,draft,d);
        auto snapshot=[&](const DecodeResult& r,bool final) {
            // Initial stops and pending bonuses have no decoder input.
            t.emitted=r.tokens.size();
            t.contextTokens=prompt.size()+t.emitted;
            t.decode=finish(start,r.steps+r.accepted,t,Phase::Decode,final);
            t.steps=r.steps;
            t.proposed=r.proposed;
            t.accepted=r.accepted;
            t.ngramProposed=r.ngramProposed;
            t.ngramAccepted=r.ngramAccepted;
            t.truncatedRounds=r.truncatedRounds;
            t.truncatedRows=r.truncatedRows;
            t.specColdRecords=r.specColdRecords;
            t.specColdSaved=r.specColdSaved;
            t.shortlistHeads=routes.shortlistHeads;
            t.shortlistRows=routes.shortlistRows;
            t.rejected=r.rejected;
            t.verified=r.verified;
            t.rebased=r.rebased;
            check(t.steps==t.decode.targetCalls,"unexpected target replay");
            if (t.steps) {
                t.meanAccepted=double(r.accepted)/t.steps;
                t.meanProgress=1+t.meanAccepted;
            }
        };
        MtpSpeculative::Commit commit;
        if (control.progress || control.pressure || control.memoryWarning || control.cancelled) {
            commit=[&](const DecodeResult& r,uint32_t& nextDepth) {
                auto first=t.emitted;
                snapshot(r,false);
                tune(Phase::Decode);
                nextDepth=depth;
                t.decode.hotSlots=experts.hotCount();
                if (control.progress) control.progress(std::span(r.tokens).subspan(first),t);
                return !cancelled();
            };
        }
        auto grow=[&](uint32_t needed) {
            check(needed<=activeCap,"decode exceeds context limit");
            if (!growContext(tier(needed),control,t,Phase::Decode)) return false;
            updateCache();
            return true;
        };
        auto result=mtp.generate(last,initial,limit,depth,sampling,commit,session,prompt,grow);
        t.replayBytes=target.replayBytes();
        experts.discardPrefetch();
        snapshot(result,true);
        g.tokens=std::move(result.tokens);
        t.allocatedCapacity=target.capacity();
        if (session && !cancelled()) {
            // A pending bonus or correction may be visible to the caller
            // without ever having been consumed by the target.
            const size_t committed=target.length()-prompt.size();
            check(committed<=g.tokens.size(),"invalid committed prefix length");
            Prefix next=lastPreReplySnapshot_;
            next.tokens.insert(next.tokens.end(),g.tokens.begin(),g.tokens.begin()+committed);
            next.hasDraft=needDraft && draft.length()+1==target.length();
            if (committed) {
                auto p=uint32_t(int64_t(target.length())-1+next.ropeDelta);
                next.lastPosition={p,p,p};
            }
            live=std::move(next);
        }
        (t.proposed || depth ? t.mtpTokPerSec : t.b1TokPerSec)=t.decode.tokPerSec;
        return g;
    }
};

Qwen4Model::Qwen4Model(const std::filesystem::path& root, ModelOptions o)
    : impl_(std::make_unique<Impl>(root,std::move(o))) {}
Qwen4Model::~Qwen4Model()=default;
bool Qwen4Model::hasVision() const { return impl_->files.hasVisual(); }
std::string Qwen4Model::visualIssue() const { return std::string(impl_->files.visualIssue()); }
uint64_t Qwen4Model::liveVisualBytes() const { return impl_->files.liveVisualBytes(); }
EncodedImage Qwen4Model::encodeImageData(std::span<const uint8_t> bytes,const VisionOptions& options) {
    return impl_->encodeImage(bytes,nullptr,options);
}
EncodedImage Qwen4Model::encodeImageFile(const std::filesystem::path& path,const VisionOptions& options) {
    return impl_->encodeImage({},&path,options);
}
EncodedImage Qwen4Model::encodePatches(std::span<const float> patches,uint32_t t,uint32_t h,uint32_t w) {
    @autoreleasepool {
        impl_->prepareVision(VisionEncoder::workingBytes(impl_->files,t,uint64_t(h)*w));
        return VisionEncoder::encodePatches(impl_->files,impl_->metal,patches,t,h,w);
    }
}
void Qwen4Model::resetCache() { impl_->clearSession(true); }
bool Qwen4Model::savePrefixToDisk(const std::filesystem::path& path) const {
    const auto& p=*impl_;
    if (!p.lastPreReplySnapshot_.length) return false;
    return PrefixCacheStore::saveFile(path,p.prefixIdentity(),p.diskSnapshot());
}
bool Qwen4Model::loadPrefixFromDisk(const std::filesystem::path& path) {
    RooflineTelemetry telemetry;
    return impl_->loadDisk(path,telemetry,Phase::Prefill);
}
uint32_t Qwen4Model::allocatedCapacity() const { return impl_->target.capacity(); }
void Qwen4Model::releaseHotExperts() { impl_->experts.resize(Phase::Decode,0); }
RoutingHistogram Qwen4Model::routingHistogram() const { return impl_->hist_; }
void Qwen4Model::resetRoutingHistogram() {
    auto& hist=impl_->hist_;
    hist.totalRoutes=hist.totalActiveExperts=0;
    std::fill(hist.counts.begin(),hist.counts.end(),0);
}
Generation Qwen4Model::generate(std::span<const uint32_t> ids, uint32_t n, uint32_t k, const Sampling& s,
                                const GenerationControl& control) {
    return generate(ids,{},n,k,s,control);
}
bool Qwen4Model::canReusePrefix(std::span<const uint32_t> prompt,std::span<const VisualAttachment> visuals,
                                bool needDraft) const {
    return prompt.size()<=impl_->options.capacity && validVisuals(visuals,prompt.size()) &&
           impl_->match(prompt,visuals,needDraft);
}
Generation Qwen4Model::generate(std::span<const uint32_t> ids, std::span<const VisualAttachment> visuals,
                                uint32_t n, uint32_t k, const Sampling& s, const GenerationControl& control) {
    @autoreleasepool {
        try { return impl_->run(ids,visuals,n,k,s,control); }
        catch (...) { impl_->gpu.discard(); impl_->experts.discardPrefetch(); throw; }
    }
}

std::vector<HotExpert> Qwen4Model::calibrate(std::span<const std::vector<uint32_t>> prompts) {
    auto& p=*impl_;
    check(!prompts.empty(),"empty calibration set");
    std::vector<uint64_t> counts((p.d.layers+1)*p.d.experts);
    struct Cleanup {
        Impl& p;
        ~Cleanup() {
            p.gpu.discard();
            p.experts.discardPrefetch();
        }
    } cleanup{p};
    for (const auto& prompt:prompts) {
        @autoreleasepool { p.run(prompt,{},0,0,{},{}); }
        const auto& stats=p.gpu.routeStats();
        for (uint32_t layer=0;layer<=p.d.layers;++layer)
            for (uint32_t id=0;id<p.d.experts;++id)
                counts[layer*p.d.experts+id]+=stats.frequencies[layer][id];
    }
    std::vector<HotExpert> ranks;
    for (size_t j=0;j<counts.size();++j)
        ranks.push_back({uint16_t(j/p.d.experts),uint16_t(j%p.d.experts),uint32_t(std::min<uint64_t>(UINT32_MAX,counts[j]))});
    std::stable_sort(ranks.begin(),ranks.end(),[](auto a,auto b){return a.count>b.count;});
    return ranks;
}

std::string RooflineTelemetry::json() const {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o<<std::setprecision(10)<<std::boolalpha;
    auto pleStats=[&](PleStats p) {
        auto total=p.hits+p.misses;
        o<<",\"ple_bytes\":"<<p.diskBytes<<",\"ple_hits\":"<<p.hits<<",\"ple_misses\":"<<p.misses
         <<",\"ple_hit_pct\":"<<(total ? 100.*p.hits/total : 0)<<",\"ple_bypassed\":"<<p.bypassed;
    };
    auto phase=[&](const RooflinePhase& v) {
        o<<"{\"tokens\":"<<v.tokens<<",\"seconds\":"<<v.seconds<<",\"tok_s\":"<<v.tokPerSec
         <<",\"commands\":"<<v.commands<<",\"commands_tok\":"<<(v.tokens ? double(v.commands)/v.tokens : 0)
         <<",\"target_calls\":"<<v.targetCalls
         <<",\"routes\":"<<v.routes<<",\"entropy_sum\":"<<v.entropySum<<",\"top1_sum\":"<<v.top1Sum
         <<",\"hot_slots\":"<<v.hotSlots<<",\"hot_pct\":"<<v.hotPct
         <<",\"demand_records\":"<<v.demandRecords<<",\"hot_records\":"<<v.hotRecords
         <<",\"clock_hits\":"<<v.dynamicHits<<",\"clock_promotions\":"<<v.promotions
         <<",\"clock_evictions\":"<<v.evictions
         <<",\"predictions\":"<<v.predictions<<",\"useful\":"<<v.useful<<",\"timely\":"<<v.onTime
         <<",\"prefetch_hit_pct\":"<<v.prefetchPct<<",\"cold_expert_bytes_tok\":"<<v.coldBytesPerTok
         <<",\"staging_bytes\":"<<v.readBytes<<",\"process_disk_bytes\":"<<v.diskReadBytes
         <<",\"effective_nvme_gb_s\":"<<v.effectiveGBs<<",\"process_disk_gb_s\":"<<v.diskGBs
         <<",\"io_stall_ms_tok\":"<<v.exposedIoMsPerTok<<",\"footprint_mb\":"<<v.footprintMB
         <<",\"gpu_ms_tok\":"<<v.gpuMsPerTok<<",\"resident_mb\":"<<v.residentMB
         <<",\"wall_ms_tok\":"<<v.wallMsPerTok<<",\"host_overhead_ms_tok\":"<<v.hostOverheadMsPerTok
         <<",\"host_overhead_pct\":"<<v.hostOverheadPct
         <<",\"active_experts\":"<<v.activeExperts<<",\"mean_active_k\":"<<v.meanActiveK
         <<",\"cold_flash_mb_tok\":"<<v.coldFlashMBPerTok<<",\"dram_routed_mb_tok\":"<<v.dramRoutedMBPerTok;
        pleStats(v.ple);
        auto plan=[&](const char* name,double value) {
            o<<",\""<<name<<"\":";
            if (v.serialTokPerSec>0) o<<value; else o<<"null";
        };
        plan("serial_tok_s",v.serialTokPerSec);
        plan("adjusted_tok_s",v.adjustedTokPerSec);
        plan("vs_iphone18pro_plan_serial_pct",v.serialPct);
        plan("vs_iphone18pro_plan_adjusted_pct",v.adjustedPct);
        o<<"}";
    };
    o<<"{\"mtp\":"<<depth<<",\"io_split\":"<<ioSplit<<",\"no_cache\":"<<noCache
     <<",\"plan_ref\":{\"dram_gb_s\":"<<planDramGBs<<",\"flash_gb_s\":"<<planFlashGBs
     <<",\"latency_us\":"<<planLatencyUs<<"}"
     <<",\"prefetch_enabled\":"<<prefetch<<",\"segmented\":"<<segmented<<",\"capacity\":"<<capacity
     <<",\"allocated_capacity\":"<<allocatedCapacity<<",\"context_tokens\":"<<contextTokens
     <<",\"reused_tokens\":"<<reusedTokens
     <<",\"prefix_cache_hit\":"<<prefixCacheHit<<",\"prefix_cache_saved\":"<<prefixCacheSaved
     <<",\"prefix_cache_load_seconds\":"<<prefixCacheLoadSeconds<<",\"prefix_cache_save_seconds\":"<<prefixCacheSaveSeconds
     <<",\"prefix_cache_read_bytes\":"<<prefixCacheReadBytes<<",\"prefix_cache_write_bytes\":"<<prefixCacheWriteBytes
     <<",\"guard_bytes\":"<<guardBytes<<",\"resident_core_bytes\":"<<residentCoreBytes
     <<",\"embed_cache_bytes\":"<<embedCacheBytes<<",\"kv_bytes\":"<<kvBytes
     <<",\"ssm_slots\":"<<ssmSlots<<",\"ssm_bytes\":"<<ssmBytes<<",\"conv_bytes\":"<<convBytes
     <<",\"cache_bytes\":"<<cacheBytes<<",\"replay_bytes\":"<<replayBytes
     <<",\"iphone18pro_profile\":"<<iphone18Pro<<",\"cap_mb\":"<<capMB<<",\"cache_bits\":16,\"ssm_bits\":32"
     <<",\"emitted\":"<<emitted<<",\"steps\":"<<steps<<",\"proposed\":"<<proposed<<",\"accepted\":"<<accepted
     <<",\"rejected\":"<<rejected<<",\"verified_rows\":"<<verified<<",\"rebased_rows\":"<<rebased
     <<",\"ngram_draft\":"<<ngramDraftDepth<<",\"ngram_proposed\":"<<ngramProposed
     <<",\"ngram_accepted\":"<<ngramAccepted
     <<",\"max_spec_cold\":"<<maxSpecColdRecords<<",\"spec_cold_records\":"<<specColdRecords
     <<",\"spec_cold_saved\":"<<specColdSaved<<",\"truncated_rounds\":"<<truncatedRounds
     <<",\"truncated_rows\":"<<truncatedRows
     <<",\"shortlist_heads\":"<<shortlistHeads<<",\"shortlist_rows\":"<<shortlistRows
     <<",\"mean_accepted\":"<<meanAccepted<<",\"mean_progress\":"<<meanProgress
     <<",\"b1_tok_s\":"<<b1TokPerSec<<",\"mtp_tok_s\":"<<mtpTokPerSec<<",\"peak_rss_mb\":"<<peakRssMB
     <<",\"peak_footprint_mb\":"<<peakFootprintMB<<",\"resize_seconds\":"<<resizeSeconds<<",\"min_os_available_mb\":";
    if (minAvailableMB<0) o<<"null"; else o<<minAvailableMB;
    o<<",\"moe_topk\":"<<moeTopK<<",\"moe_adaptive_mass\":"<<moeAdaptiveMass
     <<",\"moe_adaptive_min_k\":"<<moeAdaptiveMinK<<",\"ple_mode\":\""<<pleModeName(pleMode)<<"\""
     <<",\"ple_top_k\":"<<pleTopK<<",\"ple_resident_bytes\":"<<pleResidentBytes;
    pleStats({prefill.ple.hits+decode.ple.hits,prefill.ple.misses+decode.ple.misses,
              prefill.ple.diskBytes+decode.ple.diskBytes,prefill.ple.bypassed+decode.ple.bypassed});
    o<<",\"prefill\":"; phase(prefill);
    o<<",\"decode\":"; phase(decode);
    return o.str()+"}";
}
} // namespace q4ios
