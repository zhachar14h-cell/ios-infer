#pragma once
#include "q4ios/kernels.h"
#include <type_traits>

namespace q4ios {

using PrefixDigest = std::array<uint8_t,32>;

struct PrefixRuntimeConfig {
    MoeRouteConfig moeRoute{};
    PleMode pleMode = PleMode::Full;
    uint32_t pleTopK = 4096;
    bool pleResidentOnly = false;
    std::span<const uint32_t> plePreloadRows = {};
};

struct PrefixModelIdentity {
    std::array<uint8_t,16> generation;
    std::array<uint8_t,20> revision;
    PrefixDigest configSha, indexSha, coreFileSha, routedFileSha, pleFileSha;
    Dimensions dims;
    bool narrow;
    PrefixDigest modelKeySha;
    PrefixModelIdentity(const ModelFiles&, Dimensions, bool narrow, const PrefixRuntimeConfig& = {});
};

// V1 is little endian. Every byte, including the reserved space, is explicit.
#pragma pack(push, 1)
struct alignas(8) PrefixVisualRecord {
    uint64_t tokenOffset;
    uint32_t t, h, w, pad;
    uint64_t contentHash;
    bool operator==(const PrefixVisualRecord&) const = default;
};

struct alignas(8) PrefixFileHeader {
    std::array<char,8> magic;
    uint32_t version, endian, flags, reserved0;
    std::array<uint8_t,16> generation;
    PrefixDigest coreFileSha, routedFileSha, pleFileSha, modelKeySha;
    uint32_t h, intermediate, layers, experts, vocab, eos, budget;
    uint32_t tokenCount, visualCount;
    int32_t ropeDelta;
    uint32_t lastPosT, lastPosH, lastPosW, history0, history1, winner;
    PrefixDigest tokenPrefixSha;
    uint64_t metaOffset, metaBytes;
    uint64_t targetRecurrentOffset, targetRecurrentBytes;
    uint64_t targetKvOffset, targetKvBytes;
    uint64_t lastStateOffset, lastStateBytes;
    uint64_t logitsOffset, logitsBytes;
    uint64_t draftRecurrentOffset, draftRecurrentBytes;
    uint64_t draftKvOffset, draftKvBytes;
    uint64_t totalFileBytes;
    PrefixDigest headerSha256, payloadSha256;
    std::array<uint8_t,64> padding;
};
#pragma pack(pop)
static_assert(std::endian::native==std::endian::little);
static_assert(sizeof(PrefixVisualRecord)==32 && std::is_trivially_copyable_v<PrefixVisualRecord>);
static_assert(offsetof(PrefixVisualRecord,tokenOffset)==0 && offsetof(PrefixVisualRecord,t)==8 &&
              offsetof(PrefixVisualRecord,h)==12 && offsetof(PrefixVisualRecord,w)==16 &&
              offsetof(PrefixVisualRecord,pad)==20 && offsetof(PrefixVisualRecord,contentHash)==24);
static_assert(sizeof(PrefixFileHeader)==512 && std::is_trivially_copyable_v<PrefixFileHeader>);
#define Q4_PREFIX_OFFSET(field, offset) static_assert(offsetof(PrefixFileHeader,field)==offset)
Q4_PREFIX_OFFSET(magic,0);
Q4_PREFIX_OFFSET(version,8);
Q4_PREFIX_OFFSET(endian,12);
Q4_PREFIX_OFFSET(flags,16);
Q4_PREFIX_OFFSET(reserved0,20);
Q4_PREFIX_OFFSET(generation,24);
Q4_PREFIX_OFFSET(coreFileSha,40);
Q4_PREFIX_OFFSET(routedFileSha,72);
Q4_PREFIX_OFFSET(pleFileSha,104);
Q4_PREFIX_OFFSET(modelKeySha,136);
Q4_PREFIX_OFFSET(h,168);
Q4_PREFIX_OFFSET(intermediate,172);
Q4_PREFIX_OFFSET(layers,176);
Q4_PREFIX_OFFSET(experts,180);
Q4_PREFIX_OFFSET(vocab,184);
Q4_PREFIX_OFFSET(eos,188);
Q4_PREFIX_OFFSET(budget,192);
Q4_PREFIX_OFFSET(tokenCount,196);
Q4_PREFIX_OFFSET(visualCount,200);
Q4_PREFIX_OFFSET(ropeDelta,204);
Q4_PREFIX_OFFSET(lastPosT,208);
Q4_PREFIX_OFFSET(lastPosH,212);
Q4_PREFIX_OFFSET(lastPosW,216);
Q4_PREFIX_OFFSET(history0,220);
Q4_PREFIX_OFFSET(history1,224);
Q4_PREFIX_OFFSET(winner,228);
Q4_PREFIX_OFFSET(tokenPrefixSha,232);
Q4_PREFIX_OFFSET(metaOffset,264);
Q4_PREFIX_OFFSET(metaBytes,272);
Q4_PREFIX_OFFSET(targetRecurrentOffset,280);
Q4_PREFIX_OFFSET(targetRecurrentBytes,288);
Q4_PREFIX_OFFSET(targetKvOffset,296);
Q4_PREFIX_OFFSET(targetKvBytes,304);
Q4_PREFIX_OFFSET(lastStateOffset,312);
Q4_PREFIX_OFFSET(lastStateBytes,320);
Q4_PREFIX_OFFSET(logitsOffset,328);
Q4_PREFIX_OFFSET(logitsBytes,336);
Q4_PREFIX_OFFSET(draftRecurrentOffset,344);
Q4_PREFIX_OFFSET(draftRecurrentBytes,352);
Q4_PREFIX_OFFSET(draftKvOffset,360);
Q4_PREFIX_OFFSET(draftKvBytes,368);
Q4_PREFIX_OFFSET(totalFileBytes,376);
Q4_PREFIX_OFFSET(headerSha256,384);
Q4_PREFIX_OFFSET(payloadSha256,416);
Q4_PREFIX_OFFSET(padding,448);
#undef Q4_PREFIX_OFFSET

// All spans and visitors are borrowed for one synchronous save or load.
// A load writes directly into the supplied storage. Publish it only on success.
struct PrefixSnapshotIO {
    struct Metadata {
        std::span<const uint32_t> tokens;
        std::span<const PrefixVisualRecord> visuals;
        int32_t ropeDelta;
        Position lastPosition;
        std::array<uint32_t,2> history;
        uint32_t winner;
        bool hasDraft, hasLogits;
    };
    template<class Byte> struct Buffers {
        using Pointer=std::conditional_t<std::is_const_v<Byte>,const void*,void*>;
        using Visitor=std::function<void(Pointer,size_t)>;
        std::span<Byte> targetRecurrent, last, logits, draftRecurrent;
        std::function<void(const Visitor&)> targetKv, draftKv;
    };
    using Targets=Buffers<std::byte>;
    using PrepareTargets=std::function<bool(const Metadata&,Targets&)>;
    Metadata meta{};
    Buffers<const std::byte> source;
};

class PrefixCacheStore {
public:
    struct Candidate {
        std::filesystem::path path;
        uint32_t tokenCount;
        bool hasDraft;
        uint64_t totalFileBytes;
        PrefixDigest tokenPrefixSha;
    };
    PrefixCacheStore(std::filesystem::path dir, PrefixModelIdentity identity,
                     uint64_t maxBytes=2ull<<30, size_t maxEntries=64);
    ~PrefixCacheStore();
    void refresh();
    std::vector<Candidate> findCandidates(std::span<const uint32_t> prompt,
                                        std::span<const PrefixVisualRecord> visuals, bool needDraft);
    bool save(const PrefixSnapshotIO&, uint64_t& bytes);
    bool load(const Candidate&, const PrefixSnapshotIO::PrepareTargets&, uint64_t& bytes);

    static bool saveFile(const std::filesystem::path&, const PrefixModelIdentity&,
                         const PrefixSnapshotIO&, uint64_t* bytes=nullptr);
    static bool loadFile(const std::filesystem::path&, const PrefixModelIdentity&,
                         const PrefixSnapshotIO::PrepareTargets&, uint64_t* bytes=nullptr);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace q4ios
