#pragma once

#include "q4ios/format.h"
#include "q4ios/metal_context.h"
#include <functional>
#include <vector>

namespace q4ios {
// Spatial dimensions are in merged tokens. Only the FP32 rows survive encoding.
struct EncodedImage {
    uint32_t t = 1, h = 0, w = 0, hidden = 0;
    std::vector<float> embeddings;
    uint32_t tokenCount() const { return t * h * w; }
};

struct VisionOptions {
    // Zero selects the profile default (V1 65536..589824, Mini 16..4096).
    uint32_t minPixels = 0, maxPixels = 0;
};

class VisionEncoder {
public:
    static EncodedImage encodeImageData(const ModelFiles&, const MetalContext&,
                                        std::span<const uint8_t> bytes, const VisionOptions& = {});
    static EncodedImage encodeImageFile(const ModelFiles&, const MetalContext&,
                                        const std::filesystem::path& path, const VisionOptions& = {});
    // Input is in 2x2 block order, with pre-merge grid dimensions.
    static EncodedImage encodePatches(const ModelFiles&, const MetalContext&,
                                      std::span<const float> patches, uint32_t t, uint32_t h, uint32_t w);
private:
    friend class Qwen4Model;
    using Reserve = std::function<void(uint64_t)>;
    static EncodedImage encodeImage(const ModelFiles&, const MetalContext&, std::span<const uint8_t>,
                                    const std::filesystem::path*, const VisionOptions&, const Reserve&);
    static uint64_t workingBytes(const ModelFiles&, uint32_t frames, uint64_t framePatches);
    struct Impl;
};
} // namespace q4ios
