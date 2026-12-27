#pragma once
#include "q4ios/mtp_speculative.h"
#include "q4ios/vision.h"

namespace q4ios {
constexpr uint32_t baseContextCapacity = 8192, maxContextCapacity = 131072;
double physicalFootprintMB();
std::vector<HotExpert> readHotRanking(const std::filesystem::path&);

struct ModelOptions {
    Profile profile=Profile::V1;
    uint32_t capacity=baseContextCapacity, maxDepth=2, ioSplit=4;
    uint64_t ramCapBytes=7'200'000'000;
    bool iphone18Pro=false, noCache=false, prefetch=true, segmented=true;
    size_t hotLimit=SIZE_MAX;
    std::vector<HotExpert> ranking; // explicit ranking overrides hot-<generation>.tsv
    std::optional<uint64_t> guardBytes; // unset uses the profile's default pool guard
    std::shared_ptr<GpuGate> gpuGate;
    std::filesystem::path prefixCacheDir;
    uint64_t prefixCacheMaxBytes=2ull<<30;
    uint32_t prefixCacheMinTokens=1;
    MoeRouteConfig moeRoute{};
    PleMode pleMode = PleMode::Full;
    uint32_t pleTopK = 4096;
    std::vector<uint32_t> plePreloadRows;
    bool pleResidentOnly = false;
    bool collectRoutingHist = false;
    void configureRanking(ExpertStreamer&, const ModelFiles&, const std::filesystem::path&) const;
};

struct RooflinePhase {
    uint64_t tokens=0, targetCalls=0, commands=0, hotSlots=0, diskReadBytes=0;
    uint64_t routes=0;
    double entropySum=0, top1Sum=0;
    uint64_t predictions=0, useful=0, onTime=0, readBytes=0, demandRecords=0, hotRecords=0;
    uint64_t dynamicHits=0, promotions=0, evictions=0;
    PleStats ple{};
    double seconds=0, tokPerSec=0, hotPct=0, prefetchPct=0, coldBytesPerTok=0;
    double effectiveGBs=0, diskGBs=0, exposedIoMsPerTok=0, gpuMsPerTok=0;
    double wallMsPerTok=0, hostOverheadMsPerTok=0, hostOverheadPct=0;
    double residentMB=0, footprintMB=0;
    double serialTokPerSec=0, adjustedTokPerSec=0, serialPct=0, adjustedPct=0;
    uint64_t activeExperts = 0;
    double meanActiveK = 0, coldFlashMBPerTok = 0, dramRoutedMBPerTok = 0;
};

struct RooflineTelemetry {
    RooflinePhase prefill, decode;
    uint32_t depth=0, ioSplit=0, capacity=0, allocatedCapacity=0;
    uint64_t guardBytes=0, residentCoreBytes=0, embedCacheBytes=0;
    uint64_t kvBytes=0, ssmBytes=0, convBytes=0, cacheBytes=0, replayBytes=0;
    uint32_t ssmSlots=0;
    uint64_t contextTokens=0, reusedTokens=0;
    bool prefixCacheHit=false, prefixCacheSaved=false;
    double prefixCacheLoadSeconds=0, prefixCacheSaveSeconds=0;
    uint64_t prefixCacheReadBytes=0, prefixCacheWriteBytes=0;
    uint64_t emitted=0, steps=0, proposed=0, accepted=0, rejected=0, verified=0, rebased=0;
    uint32_t ngramDraftDepth=0;
    uint64_t ngramProposed=0, ngramAccepted=0;
    uint32_t maxSpecColdRecords=0;
    uint64_t truncatedRounds=0, truncatedRows=0, specColdRecords=0, specColdSaved=0;
    uint64_t shortlistHeads=0, shortlistRows=0;
    double meanAccepted=0, meanProgress=0, b1TokPerSec=0, mtpTokPerSec=0;
    double peakRssMB=0, peakFootprintMB=0, minAvailableMB=-1, availableMB=-1, capMB=0, resizeSeconds=0;
    bool noCache=false, prefetch=false, segmented=false, iphone18Pro=false;
    uint32_t moeTopK = 8, moeAdaptiveMinK = 2, pleTopK = 4096;
    double moeAdaptiveMass = 0;
    PleMode pleMode = PleMode::Full;
    uint64_t pleResidentBytes = 0;
    std::string json() const;
};
struct RoutingHistogram {
    uint32_t layers = 0, mtpLayers = 0, experts = 0;
    uint64_t totalRoutes = 0, totalActiveExperts = 0;
    std::vector<uint64_t> counts; // [(layers + mtpLayers) * experts], layer-major
    static RoutingHistogram empty(const Header&);
    void accumulate(const GpuRouteStats&);
};
struct Generation {
    std::vector<uint32_t> tokens;
    RooflineTelemetry telemetry;
};

enum class Pressure { Normal, Reduce, Critical, ThermalCritical };
struct GenerationControl {
    std::optional<bool> prefetch;
    bool reusePrefix=false;
    std::optional<uint32_t> contextLimit;
    // interruptFill is also polled between small batches of pool allocations.
    std::function<bool()> cancelled, interruptFill;
    // A confirmed memory warning drops the pre-reply snapshot independently of thermal throttling.
    std::function<bool()> memoryWarning;
    std::function<Pressure(double availableMB)> pressure;
    // Only new, committed IDs. Empty for prefill updates. Spans are borrowed.
    std::function<void(std::span<const uint32_t>, const RooflineTelemetry&)> progress;
};

// A contiguous run of merged placeholders. The caller supplies a stable
// content identity for prefix reuse, independent of the placeholder IDs.
struct VisualAttachment {
    size_t tokenOffset = 0;
    uint32_t t = 1, h = 0, w = 0;
    uint64_t contentHash = 0;
    std::vector<float> embeddings;
};

// Single-sequence engine. Prefix reuse is opt-in per request.
class Qwen4Model {
public:
    explicit Qwen4Model(const std::filesystem::path&, ModelOptions = {});
    ~Qwen4Model();
    bool hasVision() const;
    std::string visualIssue() const;
    uint64_t liveVisualBytes() const;
    EncodedImage encodeImageData(std::span<const uint8_t> bytes, const VisionOptions& = {});
    EncodedImage encodeImageFile(const std::filesystem::path& path, const VisionOptions& = {});
    EncodedImage encodePatches(std::span<const float> patches, uint32_t t, uint32_t h, uint32_t w);
    bool canReusePrefix(std::span<const uint32_t> prompt, std::span<const VisualAttachment> visuals,
                        bool needDraft = true) const;
    Generation generate(std::span<const uint32_t> prompt, uint32_t maxTokens,
                        uint32_t mtp=0, const Sampling& = {}, const GenerationControl& = {});
    Generation generate(std::span<const uint32_t> prompt, std::span<const VisualAttachment> visuals,
                        uint32_t maxTokens, uint32_t mtp=0, const Sampling& = {}, const GenerationControl& = {});
    // Idle only, on the same owner thread as generate().
    bool savePrefixToDisk(const std::filesystem::path& path) const;
    bool loadPrefixFromDisk(const std::filesystem::path& path);
    void resetCache();
    uint32_t allocatedCapacity() const;
    void releaseHotExperts();
    RoutingHistogram routingHistogram() const;
    void resetRoutingHistogram();
    std::vector<HotExpert> calibrate(std::span<const std::vector<uint32_t>> prompts);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace q4ios
