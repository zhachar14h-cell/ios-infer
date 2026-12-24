#pragma once

#include "q4ios/kernels.h"
#include <functional>
#include <random>

namespace q4ios {
inline constexpr uint32_t maxShortlistIds=18432;
struct Sampling {
    bool greedy = true;
    double temperature = 1, topP = .95, presencePenalty = 0;
    uint32_t topK = 20;
    uint64_t seed = 42;
    // Shared target CDF draws for pathwise comparisons. Default sampling
    // uses maximal acceptance with p/q and positive-residual correction.
    bool matchSeed = false;
    std::vector<uint32_t> extraStops;
    uint32_t thinkingAnswerReserve = 0;
    bool breakThinkingLoops = false;
    // Greedy only. A matched suffix takes precedence over the MTP draft.
    uint32_t ngramDraftDepth = 0;
    // Greedy target verification only. Zero disables the cold record cap.
    uint32_t maxSpecColdRecords = 416;
};

struct Probability { uint32_t id; double mass; };
using Distribution = std::vector<Probability>; // normalized, ascending token ID
Distribution distribution(std::span<const float> logits, const Sampling&,
                          std::span<const uint32_t> generated);
uint32_t draw(const Distribution&, double uniform);
struct Decision { bool accept; uint32_t token; };
Decision rejectSample(const Distribution& p, const Distribution& q, uint32_t proposed,
                      double acceptUniform, double correctionUniform);

struct DecodeResult {
    std::vector<uint32_t> tokens;
    uint64_t steps=0, verified=0, proposed=0, accepted=0, rejected=0, rebased=0;
    uint64_t ngramProposed=0, ngramAccepted=0;
    uint64_t truncatedRounds=0, truncatedRows=0, specColdRecords=0, specColdSaved=0;
};

// The prompt supplies its last feature and either the final logits or a
// reduced greedy ID. Each call consumes a fresh sequence.
class MtpSpeculative {
public:
    // Called only with a verified prefix and no GPU tickets outstanding.
    // Return false to stop. The next round may only reduce its draft depth.
    using Commit = std::function<bool(const DecodeResult&, uint32_t& depth)>;
    // Called at a GPU fence before either cache could cross its current tier.
    using Grow = std::function<bool(uint32_t needed)>;
    MtpSpeculative(Kernels&, Arena&, Decoder&, Cache& target, Cache& draft, Dimensions);
    DecodeResult generate(View last, View initialLogits, uint32_t limit,
                          uint32_t depth, const Sampling&, const Commit& = {}, bool syncFinalState = false,
                          std::span<const uint32_t> prompt = {}, const Grow& = {});
private:
    Kernels& gpu_;
    Arena& arena_;
    Decoder& decoder_;
    Cache& target_;
    Cache& draft_;
    Dimensions d_;
};
} // namespace q4ios
