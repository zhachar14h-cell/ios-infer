#pragma once

#include "q4ios/format.h"
#include "q4ios/metal_context.h"
#include <algorithm>
#include <functional>
#include <optional>
#include <vector>

namespace q4ios {
// The OS limit already accounts for resident allocations. Absent on desktop.
std::optional<uint64_t> availableMemory();
namespace detail { struct Transfer; }

// Copies share the same read and hold the slot. CPU pointers are valid only
// while a ticket is held. GPU use goes through MetalContext, never a raw pointer.
class ReadTicket {
public:
    ReadTicket() = default;
    void wait() const;
    bool ready() const;
    const void* data() const;
    std::size_t size() const;
    uint64_t generation() const;
    uint64_t lastGpuUse() const;
    bool pinned() const;
private:
    friend class ExpertStreamer;
    friend class PleStreamer;
    friend class MetalContext;
    friend class Kernels;
    explicit ReadTicket(std::shared_ptr<detail::Transfer> transfer);
    std::shared_ptr<detail::Transfer> transfer_;
};

struct TensorSlice {
    MetalBuffer buffer;
    std::size_t offset, length, firstRow;
};

class ResidentCoreLoader {
public:
    ResidentCoreLoader(const ModelFiles&, const MetalContext&, std::size_t slabLimit = 0);
    static std::size_t plannedBytes(const ModelFiles&, std::size_t slabLimit = 0);
    // Large embeddings have no resident slices. Gather their packed rows
    // straight into caller-owned staging storage, in token order.
    std::span<const TensorSlice> tensor(std::string_view) const;
    std::size_t embedRowBytes() const;
    std::size_t embedCacheBytes() const;
    void gatherEmbeddings(std::span<const uint32_t> ids, std::span<std::byte> dst) const;
    std::size_t allocatedBytes() const { return allocated_; }
private:
    friend class ExpertStreamer;
    struct EmbeddingCache;
    ModelFiles files_;
    std::shared_ptr<ModelFiles::CoreCharge> charge_;
    std::shared_ptr<EmbeddingCache> embedding_;
    std::vector<std::vector<TensorSlice>> bindings_;
    std::size_t allocated_ = 0;
};

struct IoOptions {
    unsigned ioSplit = 4;
    unsigned slots = 48;
    bool noCache = false;
    bool pinDraft = true;
    uint64_t ramCapBytes = 7'200'000'000;
    uint64_t guardBytes = 128ull << 20;
    // Survey ledger excluding core, routed/PLE headers, staging and tile.
    uint64_t otherBytes = 1'076'264'960 - 48*983'040 - 73'121'792;
    uint64_t extraBytes = 0; // KV growth beyond the initial tier and saved snapshots
    uint64_t tileBytes = 73'121'792;
    uint64_t slabSlack = 0; // optional floor, actual live core excess is charged automatically
    // Device-only reservation. Override with the amount still to allocate,
    // including zero when all KV and tile buffers are already live.
    std::optional<uint64_t> pendingBytes;
    uint64_t unallocatedBytes() const {
        return pendingBytes.value_or(otherBytes + std::min(tileBytes, UINT64_MAX-otherBytes));
    }
};
enum class Phase { Decode, Prefill };
struct PoolBudget { std::size_t decode, prefill; };
struct IoStats {
    uint64_t reads, pinnedHits, joined, speculative, useful, onTime, discarded;
    // Successful staging preads and union of their worker intervals. Excludes pool fills.
    uint64_t readBytes, busyNs;
    uint64_t dynamicHits, promotions, evictions;
};

class ExpertStreamer {
public:
    ExpertStreamer(const ModelFiles&, const MetalContext&, IoOptions = {});
    ~ExpertStreamer();
    // Bounded backpressure when all slots have outstanding tickets. Submit
    // layer-major waves no larger than the ring and drop tickets after encoding.
    ReadTicket request(uint32_t layer, uint32_t expert);
    // Lookup without acquiring staging space, even when the ring is full.
    ReadTicket tryPinned(uint32_t layer, uint32_t expert);
    std::size_t prefetchNext(uint32_t currentLayer, std::span<const uint32_t> prediction);
    // Cheap forecast from the current mixed H-vector and the next BF16 router.
    // Authoritative routing still uses the next layer's actual input.
    std::size_t predictNext(uint32_t currentLayer, std::span<const float> mixed,
                            const ResidentCoreLoader& core);
    void discardPrefetch();
    PoolBudget budget() const;
    // Complete priority order, highest first. Install before pinning any records.
    void setRanking(std::span<const HotExpert>);
    // Set the device reservation still outstanding at the next resize().
    // Pass zero once all planned KV and tile buffers are live.
    void setPendingBytes(uint64_t bytes);
    void setExtraBytes(uint64_t bytes);
    // Explicit phase boundary. Refuses to free still-held hot slots.
    std::size_t resize(Phase, std::size_t maximum = SIZE_MAX,
                       const std::function<bool()>& interrupt = {});
    std::size_t hotCount() const;
    unsigned slotCount() const;
    // Atomic snapshot for the all-resident single-command-buffer path.
    std::vector<ReadTicket> pinnedLayer(uint32_t layer) const;
    IoStats stats() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

using PleRows = std::array<uint64_t, 16>;
struct PleStats {
    // Hits and misses count requested rows before deduplication. diskBytes
    // counts successful pread payloads, including cold-mode window padding.
    uint64_t hits, misses, diskBytes;
};
class PleStreamer {
public:
    PleStreamer(const ModelFiles&, const MetalContext&, unsigned ioSplit = 4, unsigned slots = 6,
                bool noCache = false);
    unsigned slotCount() const;
    ~PleStreamer();
    // Call at token entry. The caller supplies the two raw history IDs in
    // newest-first order, initialized to text EOS at a segment boundary.
    PleRows rows(uint32_t token, uint32_t previous, uint32_t older) const;
    ReadTicket tokenEntry(uint32_t token, uint32_t previous, uint32_t older);
    ReadTicket gather(const PleRows&); // contiguous encoded rows in head order
    // One staging ticket per token. A wave must fit in the staging ring.
    void lookup(std::span<const PleRows>, std::span<ReadTicket>);
    PleStats pleStats() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace q4ios
