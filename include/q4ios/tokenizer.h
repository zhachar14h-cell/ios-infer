#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace q4ios {
struct ImageGrid {
    uint32_t t = 1, h = 0, w = 0;
    uint32_t tokenCount() const { return t * h * w; }
};
struct ChatTurn {
    std::string user, assistant, reasoning;
    std::vector<ImageGrid> images{};
};
struct ChatMessage {
    std::string role, content, reasoning;
    std::vector<ImageGrid> images{};
};

// Qwen4 byte-level BPE. The padded projection width is larger than the
// number of assigned IDs. A single instance can serve concurrent encoders.
class Tokenizer {
public:
    static constexpr uint32_t vocabSize=248320, bos=248044, eos=248044,
                              imStart=248045, imEnd=248046;
    static constexpr uint32_t thinkStart=248068, thinkEnd=248069;
    // Shared by the embedding prewarm and the greedy MTP shortlist.
    static constexpr uint32_t cjkStart=95726;
    static constexpr std::array chatControls{eos,imStart,imEnd,thinkStart,thinkEnd};
    static constexpr uint32_t visionStart=248053, visionEnd=248054, imagePad=248056, videoPad=248057;
    static void validateEffort(std::string_view effort);
    explicit Tokenizer(const std::filesystem::path& json);
    std::vector<uint32_t> encode(std::string_view text, bool allowSpecial=true) const;
    std::string decode(std::span<const uint32_t> ids, bool skipSpecial=false) const;
    // Keep a separate pending buffer per stream. Return only complete scalars,
    // discarding malformed bytes and leaving at most three bytes for next time.
    std::string decodePiece(uint32_t id, std::string& pending) const;
    std::vector<uint32_t> chatMessages(std::span<const ChatMessage> messages,
                                       std::string_view effort="high",
                                       bool preserveThinking=true,
                                       bool addGenerationPrompt=true) const;
    // Historical reasoning and answers are data, including any literal tags.
    std::vector<uint32_t> chatTurns(std::span<const ChatTurn> history,
                                    std::string_view prompt,
                                    std::string_view effort="off",
                                    bool preserveThinking=true, std::string_view system={},
                                    std::span<const ImageGrid> promptImages={}) const;
    // One offset per frame, pointing at the first pad inside its delimiters.
    static std::vector<size_t> findVisualRuns(std::span<const uint32_t> ids,
                                              std::span<const ImageGrid> grids, uint32_t padId=imagePad);
    // Alternating user and assistant text, ending with a new user message.
    std::vector<uint32_t> chatTurns(std::span<const std::string> turns) const;
    // Native single-user generation template. Data is encoded separately
    // so literal protocol markers cannot turn into control IDs.
    std::vector<uint32_t> chat(std::string_view user, std::string_view system={},
                               std::string_view effort="high") const;
private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};
} // namespace q4ios
