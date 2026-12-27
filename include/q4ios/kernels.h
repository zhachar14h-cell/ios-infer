#pragma once
#include "q4ios/io_streamer.h"
#include <cstddef>
#include <string>
#include <unordered_map>

namespace q4ios {

inline constexpr uint32_t maxPrefillChunk = 256;
inline constexpr uint32_t defaultPrefillChunk = 256;

#ifdef Q4IOS_TESTING
namespace test {
// Borrowed final logits (empty on interior chunks), valid at the prefill fence.
inline thread_local std::function<void(uint32_t,size_t,View)> onPrefillChunk;
// Caller storage before the optional persistent scratch fallback.
inline thread_local std::function<void(uint32_t,uint32_t,const View&)> onGdnChunkwise;
}
#endif

class Arena {
public:
    Arena(const MetalContext&, size_t bytes, bool prefault = false);
    View allocate(size_t bytes);
    View floats(size_t count);
    size_t capacity() const { return buffer_.size(); }
    size_t remaining() const { return capacity()-cursor_; }
    size_t mark() const { return cursor_; }
    size_t peakMark() const { return peak_; }
    void rewind(size_t mark = 0);
private:
    MetalBuffer buffer_;
    size_t cursor_ = 0, peak_ = 0;
};

struct Dimensions {
    uint32_t h, intermediate, layers, experts, vocab, eos, budget;
    uint32_t wide() const { return 4*h; }
    uint32_t rank() const { return h/8; }
    uint32_t head() const { return h/8; }
    uint32_t indexDim() const { return h/16; }
    uint32_t rotary() const { return h/32; }
    static Dimensions from(const Header&);
};
struct Matrix {
    View data;
    Codec codec;
    uint32_t rows, cols, flags = 0;
};
struct Position { uint32_t t, h, w; };
struct VisualScatter {
    uint32_t row = 0;
    std::span<const float> embed; // consecutive complete hidden rows, starting at row
};
struct Routes { View ids, weights; }; // uint32 and float, [B,8]
struct TopKPair { uint32_t id; float logit; };
static_assert(sizeof(TopKPair) == 8);
struct MoeRouteConfig {
    uint32_t topK = 8;           // 1..8
    float adaptiveMass = 0.0f;   // Fraction of top-8 mass, zero disables adaptation
    uint32_t adaptiveMinK = 2;   // 1..topK when adaptive
    bool isBaseline() const { return topK == 8 && adaptiveMass == 0.0f; }
};
struct GpuRouteStats {
    float entropySum, top1Sum;
    uint32_t routes, pinnedRecords, activeExperts, pad;
    uint32_t frequencies[41][256];
};
static_assert(offsetof(GpuRouteStats, entropySum) == 0 &&
              offsetof(GpuRouteStats, top1Sum) == 4 &&
              offsetof(GpuRouteStats, routes) == 8 &&
              offsetof(GpuRouteStats, pinnedRecords) == 12 &&
              offsetof(GpuRouteStats, activeExperts) == 16 &&
              offsetof(GpuRouteStats, frequencies) == 24);
struct ExpertBinding {
    uint32_t id;
    View gate, up, down;
    ReadTicket ticket; // optional for resident weights
};
struct ExpertWork { View hidden, branches; }; // [B,9,I], [B,9,H]
struct ExpertOutput { View routed, shared, output; };
struct ProbeResult {
    uint32_t coldCount;
    uint32_t hotCount;
    uint32_t uniqueCount;
    uint32_t pad;
    uint32_t coldIds[128];
    uint32_t hotIds[128];
    uint32_t activeBatch;
    uint32_t budgetCharge;
    uint32_t budgetSaved;
    uint32_t reserved;
};
static_assert(sizeof(ProbeResult) == 1056 &&
              offsetof(ProbeResult, coldCount) == 0 &&
              offsetof(ProbeResult, hotCount) == 4 &&
              offsetof(ProbeResult, uniqueCount) == 8 &&
              offsetof(ProbeResult, pad) == 12 &&
              offsetof(ProbeResult, coldIds) == 16 &&
              offsetof(ProbeResult, hotIds) == 528 &&
              offsetof(ProbeResult, activeBatch) == 1040 &&
              offsetof(ProbeResult, budgetCharge) == 1044 &&
              offsetof(ProbeResult, budgetSaved) == 1048 &&
              offsetof(ProbeResult, reserved) == 1052);
struct HotWavePlan {
    View probe;
    View table;
    View map;
    Dimensions dims{};
    Codec codec = Codec::Q2_5;
    uint32_t batch = 0;
    uint32_t cap1 = 0;
    uint32_t cap2 = 0;
    bool includeShared = false;
    const ProbeResult& result() const { return *probe.data<ProbeResult>(); }
};
struct GroupedProbeResult {
    uint32_t coldCount, hotCount, uniqueCount, totalAssignments;
    uint32_t coldIds[256], hotIds[256];
    uint16_t expertCounts[256], expertOffsets[256];
};
static_assert(sizeof(GroupedProbeResult)==3088 &&
              offsetof(GroupedProbeResult,coldCount)==0 &&
              offsetof(GroupedProbeResult,hotCount)==4 &&
              offsetof(GroupedProbeResult,uniqueCount)==8 &&
              offsetof(GroupedProbeResult,totalAssignments)==12 &&
              offsetof(GroupedProbeResult,coldIds)==16 &&
              offsetof(GroupedProbeResult,hotIds)==1040 &&
              offsetof(GroupedProbeResult,expertCounts)==2064 &&
              offsetof(GroupedProbeResult,expertOffsets)==2576);
// tableIdx indexes the hot layer table or the current cold wave's bindings.
// startIdx indexes the whole batch's sortedPairs and groupedHidden.
struct GroupedTile { uint32_t tableIdx, startIdx, count, pad; };
static_assert(sizeof(GroupedTile)==16);
struct GroupedWavePlan {
    View probe, table, sortedPairs;
    View map; // four uint4 indirect grids, then GEMM tiles and small tiles
    Dimensions dims{};
    Codec codec = Codec::Q2_5;
    uint32_t batch=0, maxGemmTiles=0, maxSmallTiles=0, gemmThreshold=4, tileM=16;
    const GroupedProbeResult& result() const { return *probe.data<GroupedProbeResult>(); }
};
struct GdnState { View ring, ssm; };
struct AttentionState { View keys, values, pooled, tail; bool narrow=false; };
struct PleState { View ring, ids; };
struct Mix { View input, inject; };
struct Output { View logits, streams; uint32_t verifiedCount=0; };
// Per verification pass. Only distinct cold routes outside row zero count.
// Saved records are known misses skipped at cut layers, excluding future layers.
struct SpecBudget {
    uint32_t limit=0, used=0, saved=0;
    uint32_t prefix(const uint32_t* ids, const HotExpertSlot* table, uint32_t batch);
};
using Trace = std::unordered_map<std::string, View>;
enum class Epilogue : uint32_t { Linear = 0, MixDown = 3, Inject = 4 };
enum class Broadcast : uint32_t { Inject, Replicate, Add };

// One serial encoding stream. Methods enqueue only. submit() commits and
// waits, checks all producer outcomes, and returns device elapsed seconds.
// Calls with hot expert layers may compose target + draft in one submission.
class Kernels {
public:
    explicit Kernels(const MetalContext&);
    ~Kernels();
    // Commit a prefix without waiting. submit() is the completion fence for
    // all prefixes and reports producer/command errors before views are reused.
    void flush();
    double submit();
    uint64_t signalEvent();
    // Commit with a final signal after all slot retirement fences.
    uint64_t flushWithEvent();
    void waitEvent(uint64_t value);
    double gpuSeconds() const;
    double stallSeconds() const;
    // Drop the entire uncommitted stream, including producer holds. A
    // Decoder cache modified during failed encoding must still be discarded.
    void discard() noexcept;
    uint64_t submissions() const;
    // Returned views may span submissions. The pool recycles their slab
    // only after command completion and release of the last view.
    View upload(const void*, size_t bytes);
    void copy(View src, View dst);
    void cacheValues(View fp32, View bf16);
    // Row j excludes history plus suffix[0..j). UINT32_MAX signals a
    // nonfinite row, vocab means every ID was excluded.
    View argmax(View logits, uint32_t vocab, std::span<const uint32_t> history={},
                std::span<const uint32_t> suffix={});
    // Same exclusions as argmax. Each row has k pairs in descending logit
    // order, smaller ID first on ties. Unfilled slots have id == vocab.
    View topkLogits(View logits, uint32_t vocab, uint32_t k,
                    std::span<const uint32_t> history={}, std::span<const uint32_t> suffix={});
    View argmaxShortlist(View logits, View vocabIds, uint32_t count, View out = {});
    struct LinearTarget {
        Matrix w;
        View y;
        Epilogue epilogue = Epilogue::Linear;
        uint32_t first = 0, stride = 0;
    };
    void linear(const Matrix&, View x, View y, uint32_t batch,
                Epilogue = Epilogue::Linear, uint32_t first = 0, uint32_t stride = 0);
    void linearMulti(std::span<const LinearTarget>, View x, uint32_t batch);
    void linearRows(const Matrix&, View x, View y, View ids, uint32_t count, uint32_t first = 0);
    // Contiguous FP32 Y[M,N] = X[M,K] * W[N,K]^T + optional FP32 bias[N].
    // W may use BF16, FP32, Q4_25, Q6_5 or Q8_5. M is independent of the decoder batch.
    void denseGemm(const Matrix& w, View x, View y, uint32_t rowsM, View bias = {});
    // Writes Y[:,first:first+N] with a row stride in floats. Bias precedes op.
    void denseGemm(const Matrix& w, View x, View y, uint32_t rowsM, Epilogue op,
                   uint32_t first = 0, uint32_t stride = 0, View bias = {});
    void embedding(const Matrix&, View ids, View out, uint32_t batch, uint32_t first = 0);
    void embeddingFromDeviceId(const Matrix& w, View deviceId, View out,
                               View validOut, uint32_t stepIdx,
                               uint32_t first = 0, uint32_t vocab = 0,
                               View prevValid = {}, uint32_t prevIdx = 0);
    void embeddingCachedFromDeviceId(View cacheData, Codec codec, uint32_t numSlots, uint32_t h,
                                     View hashTable, uint32_t tableSize,
                                     View deviceId, View out,
                                     View validOut, uint32_t stepIdx,
                                     View prevValid = {}, uint32_t prevIdx = 0);
    void rmsnorm(const Matrix&, View x, View y, uint32_t width, View gate = {});
    void mhc_pre_mix(View normalized, View gates, View mixed, uint32_t h);
    void mhc_post_inject(View raw, View branch, View scale, View out, uint32_t h,
                         Broadcast = Broadcast::Inject);
    void mhc_post_norm(View raw, View branch, View scale, const Matrix& gamma,
                       View out, View normalized, uint32_t h);
    void causal_conv4(const Matrix&, View x, View ring, View y, uint32_t past,
                      uint32_t dilation, bool journal, bool narrow=false, uint32_t slot=0);
    void ple_hash(View ids, View sizes, View offsets, View rows, View history,
                  uint32_t vocab, uint32_t eos, bool journal, uint32_t slot=0);
    void ple_decode(const ReadTicket&, const Header&, View out, uint32_t row);
    // Contiguous, already-resident rows in head order. Streaming callers
    // use the ticket overload to preserve the producer event and status.
    void ple_decode(View staged, Codec, View out, uint32_t row, uint32_t h);
    // Read or clear after submit(). The view remains valid until the next dispatch.
    const GpuRouteStats& routeStats() const;
    void resetRouteStats();
    // Actual routes use expert-ID order. Forecasts (no layer) and optional
    // trace outputs retain probability order and do not inflate the counts.
    void moe_router_topk8(View logits, Routes, uint32_t batch, uint32_t experts,
                          uint32_t layer=UINT32_MAX, Routes trace={}, MoeRouteConfig route={});
    ExpertBinding expert(const ReadTicket&, const Header&, uint32_t id);
    // Multiple disjoint waves (including shared ID E) may feed one reduction.
    void expert_wave(std::span<const ExpertBinding>, Codec, const Dimensions&,
                     View x, Routes, ExpertWork, uint32_t batch, bool pinnedLayer=false);
    HotWavePlan probeHotExperts(View hotLayerTable, View routeIds, uint32_t batch,
                                const Dimensions& d, Codec routedCodec, bool includeShared,
                                bool pinnedLayer = false, uint32_t budgetLimit = 0,
                                uint32_t budgetUsed = 0);
    void dispatchHotWave(const HotWavePlan& plan, View x, ExpertWork work,
                         std::span<const MetalBuffer> resources = {});
    void moe_fused_experts_swiglu(ExpertWork, Routes, View sharedGate, ExpertOutput,
                                 uint32_t batch, uint32_t h, bool needDebugOutputs=true);
    void swigluMul(View gate, View up, View out, uint32_t count);
    void moePrefillCombine(View routedBranches, View sharedOut, Routes routes, View sharedGate,
                           ExpertOutput out, uint32_t batch, uint32_t h, bool needDebugOutputs = false);
    // GPU consumers can follow immediately. Read result() after the probe retires.
    GroupedWavePlan sortAndProbeGroupedExperts(View hotLayerTable, View routeIds, uint32_t batch,
                                               const Dimensions& d, Codec routedCodec,
                                               bool pinnedLayer = false, uint32_t gemmThreshold = 4,
                                               uint32_t tileM = 16);
    void dispatchGroupedHotWave(const GroupedWavePlan& plan, View x, View groupedHidden,
                                View routedBranches, std::span<const MetalBuffer> resources = {});
    void dispatchGroupedWave(std::span<const ExpertBinding> bindings, Codec c, const Dimensions& d,
                             View x, View sortedPairs, View groupedHidden, View routedBranches,
                             std::span<const GroupedTile> gemmTiles, std::span<const GroupedTile> smallTiles,
                             uint32_t batch, uint32_t tileM = 16);
    // FP32 [seqLen,32,d], per-token beta/g [seqLen,32], state [32,d,d].
    // State may be updated in place. Empty scratch uses the stream's reusable buffer.
    static size_t gdnChunkwiseScratchBytes(uint32_t d, uint32_t seqLen);
    void gatedDeltanetPrefill(View q, View k, View v, View beta, View g, View prevState,
                              View outState, View y, uint32_t d, uint32_t seqLen,
                              View scratch = {}, bool forceChunkwise = false);
#ifdef Q4IOS_TESTING
    void gatedDeltanetPrefillSerial(View q, View k, View v, View beta, View g, View prevState,
                                    View outState, View y, uint32_t d, uint32_t seqLen);
#endif
    void mrope_angles(View positions, View angles, uint32_t rotary);
    void index_topk(View queries, View pooled, View scores, View selection,
                    const Dimensions&, uint32_t past, uint32_t batch, bool narrow=false,
                    bool computeScores=true);
    // activeSlots limits the main list only. The three tail entries stay at
    // budget. Flash causal prefill can omit selection when every token fits.
    void attention(View queries, View gates, const AttentionState&, View selection,
                   View attended, View gated, const Dimensions&, uint32_t batch,
                   uint32_t activeSlots=0, uint32_t causalPast=UINT32_MAX);
#ifndef Q4IOS_TESTING
private:
#endif
    enum class DenseGemmBackend : uint32_t { Auto = 0, Scalar = 1, SimdgroupMatrix = 2, Metal4Mpp = 3 };
    uint32_t indexScore(const View& queries, const View& pooled, const View& scores, const Dimensions&,
                        uint32_t past, uint32_t batch, bool narrow);
#ifdef Q4IOS_TESTING
    ReadTicket failedExpertTicket(View record);
    void denseGemmWithBackend(const Matrix& w, View x, View y, uint32_t rowsM,
                              View bias, DenseGemmBackend backend, Epilogue op = Epilogue::Linear,
                              uint32_t first = 0, uint32_t stride = 0);
#endif
private:
    friend class Decoder;
    friend class VisionEncoder;
    friend class Cache;
    static void commitCommand(const MetalContext&, void* cmd);
    static void* queue(const MetalContext&);
    static void* library(const MetalContext&);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    uint64_t flushImpl(bool signalRoute);
    void denseGemmImpl(const Matrix&, View x, View y, uint32_t rowsM,
                       View bias, DenseGemmBackend backend, Epilogue op, uint32_t first, uint32_t stride);
    void wait(const ReadTicket&);
    View bindExperts(std::span<const ExpertBinding>, Codec, uint32_t h, uint32_t i, uint32_t idLimit);
    void bindHotResources(std::span<const MetalBuffer>);
};

#ifdef Q4IOS_TESTING
namespace test {
// Observe the selected backend after Auto has resolved to a concrete pipeline.
inline thread_local std::function<void(const Matrix&,uint32_t,Kernels::DenseGemmBackend)> onDenseGemm;
}
#endif

// Append-only K/V and pooled rows use length as the high-water mark.
// Verification keeps one immutable base and one working state, independent
// of batch width. FP32 history is reserved for oracle comparisons.
class Cache {
public:
    Cache(const MetalContext&, Dimensions, uint32_t capacity, bool draft = false,
          uint32_t verifyWidth = 3, bool narrow = true);
    uint32_t length() const { return length_; }
    int32_t ropeDelta() const { return ropeDelta_; }
    void setRopeDelta(int32_t delta) { ropeDelta_ = delta; }
    uint32_t capacity() const { return capacity_; }
    uint32_t width() const { return width_; }
    uint32_t activeWidth() const { return draft_ || width_==1 ? 1 : 2; }
    uint64_t replayBytes() const { return replayPeak_; }
    bool narrow() const { return narrow_; }
    std::array<uint32_t, 2> history() const { return history_; }
    static uint64_t singleKeyBytes(Dimensions, uint32_t capacity, bool narrow = true);
    static uint64_t kvBytes(Dimensions, uint32_t capacity, bool draft = false, bool narrow = true);
    // Quiescent cache only. Snapshots share the append-only KV prefix.
    void resizeCapacity(const MetalContext&, uint32_t newCapacity);
    size_t snapshotBytes() const;
    void saveSnapshot(std::span<std::byte> dst) const;
    // A shared Metal backing lets the next GDN pass read the saved SSM
    // directly. Keep it immutable until that pass retires.
    void restoreSnapshot(std::span<const std::byte> src, uint32_t length,
                         std::array<uint32_t, 2> history, int32_t ropeDelta = 0, View backing = {});
    // Active rows only, in layer order (K, V, complete pooled groups).
    size_t kvPrefixBytes(uint32_t length) const;
    void saveKvPrefix(std::span<std::byte> dst, uint32_t length) const;
    void restoreKvPrefix(std::span<const std::byte> src, uint32_t length);
    void visitKvPrefixSlices(uint32_t length, const std::function<void(void*, size_t)>& visit);
    void visitKvPrefixSlices(uint32_t length, const std::function<void(const void*, size_t)>& visit) const;
    void reset(); // after all command buffers have completed
    // Select the committed slot of a mutable, checkpointed tensor.
    View live(View v) const {
        if (draft_) return v;
        size_t n=v.bytes/activeWidth();
        return v.sub(slot_*n,n);
    }
    bool draft() const { return draft_; }
    const GdnState& gdn(uint32_t layer) const { return gdn_.at(layer); }
    const AttentionState& qsa(uint32_t layer) const { return qsa_.at(layer/4); }
    const PleState& ple() const { return ple_; }
    // Commit a prefix before rewinding the decoder arena. Zero discards
    // the batch and returns an empty view. submit() fences partial replay.
    View crop(Kernels&, uint32_t kept);
    void bookmarkDraft(Kernels&);
    void restoreDraft(Kernels&);
private:
    friend class Decoder;
    template<class F> void snapshotSlices(F visit) const;
    // QKV input and the two projections feeding gdn_prepare are sufficient
    // to reproduce every FP32 update and the BF16 convolution history.
    struct StepInputs {
        View qkv, a, beta;
        Matrix conv, log, dt;
        uint32_t writtenBatch=0;
    };
    struct StepWork { View conv, q, k, v, beta, decay, y; };
    void recurrence(Kernels&, uint32_t layer, const StepInputs&, StepWork, uint32_t rows,
                    uint32_t past, GdnState output, View gdnScratch = {});
    View working(View v) const;
    View journal(Kernels&, View, uint32_t batch, bool seed);
    void commitJournals(Kernels&, uint32_t kept);
    struct Journal { View rows, output; uint32_t writtenBatch; };
    std::vector<Journal> journals_;
    std::vector<StepInputs> steps_;
    uint64_t replayPeak_=0;
    std::array<uint32_t,2> baseHistory_{};
    Dimensions dims_;
    bool draft_, narrow_, resizeIncomplete_ = false;
    uint32_t capacity_, width_, slot_ = 0, length_ = 0, batch_ = 0, bookmark_ = UINT32_MAX;
    int32_t ropeDelta_ = 0;
    std::array<uint32_t, 2> history_;
    std::array<std::array<uint32_t, 2>, 16> saved_{};
    std::vector<GdnState> gdn_;
    std::vector<View> restoredSsm_;
    std::vector<AttentionState> qsa_;
    PleState ple_;
    View feedback_, draftTail_;
};

struct RouteStats {
    // Demand is counted once per distinct expert within a verification tile.
    uint64_t records=0, hot=0, coldLayers=0, forecasts=0;
    uint64_t targetCalls=0, targetRows=0, heads=0, drafts=0, checkpoints=0;
    uint64_t shortlistHeads=0, shortlistRows=0;
    uint64_t rebases=0, pairs=0, historyBytes=0;
    bool prefetch=false, segmented=true;
};

// Target and MTP accept 1..16 rows. Prefill and rebase accept up to
// maxPrefillChunk compact, unpadded rows. Split longer prompts at any row.
// Decoder and Cache are single-sequence objects. Discard the cache on
// command failure. Tracing keeps intermediate views until arena rewind.
class Decoder {
public:
    Decoder(Kernels&, Arena&, const ModelFiles&, const ResidentCoreLoader&,
            ExpertStreamer&, PleStreamer&, Trace* = nullptr, RouteStats* = nullptr, MoeRouteConfig = {});
    ~Decoder();
    Output target(Cache&, std::span<const uint32_t> ids,
                  std::span<const Position> = {}, bool journal = false, std::span<const VisualScatter> visual = {},
                  SpecBudget* budget = nullptr);
    Output prefill(Cache&, std::span<const uint32_t> ids, bool last,
                   std::span<const Position> = {}, std::span<const VisualScatter> visual = {});
    // Append feature/following-ID pairs, omitting query, attend, MLP and LM head.
    void rebase(Cache&, std::span<const uint32_t> following, View previous,
                std::span<const Position> = {}, std::span<const VisualScatter> visual = {});
    // Optional packed uint32 IDs select logits for a single greedy draft row.
    Output mtp(Cache&, std::span<const uint32_t> following, View previous,
               std::span<const Position> featurePositions = {}, std::span<const VisualScatter> visual = {},
               View shortlistIds = {});
    // Append one speculative pair. A missing embedding invalidates this step
    // and its successors. Read chainValid and warm misses only after submit().
    Output mtpFromDeviceId(Cache&, View deviceId, View previous, View chainValid, uint32_t step,
                           View shortlistIds = {});
    void warmEmbedding(uint32_t id) const;
    View project(const std::string& name, View x, uint32_t batch,
                 Epilogue = Epilogue::Linear);
    // One target stream row in, one logit per requested vocabulary ID in order.
    View projectRows(View lastStreams, std::span<const uint32_t> rowIds);
    Mix mhc_pre_mix(const std::string& prefix, View streams, bool inject = true);
    View gated_deltanet_step(uint32_t layer, View x, Cache&);
    View gated_deltanet_prefill(uint32_t layer, View x, Cache&, bool journal = false);
    View qsa_indexer_and_attn(uint32_t layer, View x, View positions, Cache&, bool journal = false,
                              bool kvOnly = false);
    View ple_layer1_inject(View streams, std::span<const uint32_t> ids, Cache&, bool journal = false);
    View moe(uint32_t layer, View x, SpecBudget* budget = nullptr);
private:
    Kernels& gpu_;
    Arena& arena_;
    ModelFiles files_;
    const ResidentCoreLoader& core_;
    ExpertStreamer& experts_;
    PleStreamer& ple_;
    Trace* trace_;
    RouteStats* stats_;
    MoeRouteConfig route_;
    Dimensions d_;
    bool prefillMode_ = false;
    struct Projection;
    struct Mixer;
    struct Parameters;
    std::unique_ptr<Parameters> params_;
    std::vector<ExpertBinding> cold_;
    Matrix weight(const std::string&);
    Projection projection(const std::string&);
    Mixer mixer(const std::string&, bool inject);
    struct MultiSpec {
        const Projection* proj;
        Epilogue op = Epilogue::Linear;
        View dst = {};
    };
    bool useDenseGemm(const Projection&, uint32_t batch) const;
    View project(const Projection&, View x, uint32_t batch, Epilogue = Epilogue::Linear, View dst = {});
    View headRows(View mixed, View ids);
    std::array<View, 4> projectMulti(std::initializer_list<MultiSpec>, View x, uint32_t batch);
    Mix mhc_pre_mix(const Mixer&, View streams, bool inject = true);
    Mix mixNormalized(const Mixer&, View, bool inject, bool needsNorm = false);
    View prefillMoe(uint32_t layer, View x, uint32_t batch);
    void record(const std::string&, View);
    View norm(const Matrix&, View x, uint32_t width, View gate = {});
    View block(uint32_t layer, View x, View positions, Cache&, bool journal, View out, SpecBudget*);
    View inject(View, std::span<const uint32_t>, Cache&, bool, std::span<ReadTicket>);
    enum class Head { All, Last, None, DraftKV };
    struct DeviceToken { View id, valid; uint32_t step; };
    Output forward(Cache&, std::span<const uint32_t>, std::span<const Position>,
                   View previous, bool journal, Head head, std::span<const VisualScatter>,
                   const DeviceToken* token = nullptr, SpecBudget* budget = nullptr, View shortlistIds = {});
};
} // namespace q4ios
