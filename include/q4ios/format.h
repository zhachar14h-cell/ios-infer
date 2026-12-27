#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace q4ios {
inline constexpr std::size_t page = 16'384;
inline constexpr std::array<char, 8> magic{'Q','4','M','O','E',0,0,0};
inline constexpr uint16_t version = 1;
inline constexpr uint32_t endianMarker = 0x01020304;
inline constexpr uint32_t OFFSET_NORM = 1;
inline constexpr uint32_t pleLayer = 1;  // zero based
enum class Role : uint16_t { Core = 1, Routed = 2, Ple = 3, Visual = 4 };
enum class Codec : uint32_t {
    Mixed = 0, FP16 = 1, I64 = 2, Q2_5 = 3, Q3_5 = 4, Q4_25 = 5,
    PLE_I8 = 6, PLE_Q4 = 7, BF16 = 8, FP32 = 9,  // FP32 only in Mini fixtures
    Q6_5 = 10, Q8_5 = 11
};
enum class Profile { V1, Mini, SyntheticSubset };

#pragma pack(push, 1)
struct alignas(8) Header {
    std::array<char, 8> magic;
    uint16_t version;
    Role role;
    uint32_t endian, pageBytes, flags;
    uint64_t headerBytes, fileBytes, extent, directoryOffset;
    uint32_t directoryCount, directoryStride;
    Codec codec;
    uint32_t recordStride;
    uint64_t recordCount;
    uint32_t hidden, intermediate, layers, experts, streams, mtpLayers, topK, vocab;
    std::array<uint8_t, 16> generation;
    std::array<uint8_t, 20> revision;
    uint32_t reserved;
    std::array<uint8_t, 32> configSha, indexSha, fileSha;
    uint64_t reservedTail;
};
struct alignas(8) CoreEntry {
    char name[128];
    uint64_t offset, length;
    std::array<uint32_t, 4> dims;
    uint16_t rank, codecId;
    uint32_t group, rowBytes, flags;
    std::array<uint8_t, 16> reserved;
    Codec codec() const { return static_cast<Codec>(codecId); }
};
struct alignas(4) HotExpert {
    uint16_t layer, expert;
    uint32_t count;
};
struct alignas(4) Q2Group { uint16_t scale, bias; uint32_t low[4]; };
struct alignas(4) Q3Group { uint16_t scale, bias; uint32_t low[4], high[2]; };
struct alignas(4) Q4Group { uint16_t scale, bias; uint32_t nibbles[16]; };
struct alignas(4) Q6Group { uint16_t scale, bias; uint32_t low[8], high[4]; };
struct alignas(4) Q8Group { uint16_t scale, bias; uint8_t codes[64]; };
struct alignas(16) PleI8Row { uint16_t scales[8]; int8_t codes[128]; };
struct alignas(16) PleQ4Row { uint16_t scales[8]; uint8_t nibbles[64]; };
#pragma pack(pop)

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(Header) == 256 && sizeof(CoreEntry) == 192 && sizeof(HotExpert) == 8);
#define Q4_OFFSET(type, field, value) static_assert(offsetof(type, field) == value)
Q4_OFFSET(Header, magic, 0);
Q4_OFFSET(Header, version, 8);
Q4_OFFSET(Header, role, 10);
Q4_OFFSET(Header, endian, 12);
Q4_OFFSET(Header, pageBytes, 16);
Q4_OFFSET(Header, flags, 20);
Q4_OFFSET(Header, headerBytes, 24);
Q4_OFFSET(Header, fileBytes, 32);
Q4_OFFSET(Header, extent, 40);
Q4_OFFSET(Header, directoryOffset, 48);
Q4_OFFSET(Header, directoryCount, 56);
Q4_OFFSET(Header, directoryStride, 60);
Q4_OFFSET(Header, codec, 64);
Q4_OFFSET(Header, recordStride, 68);
Q4_OFFSET(Header, recordCount, 72);
Q4_OFFSET(Header, hidden, 80);
Q4_OFFSET(Header, intermediate, 84);
Q4_OFFSET(Header, layers, 88);
Q4_OFFSET(Header, experts, 92);
Q4_OFFSET(Header, streams, 96);
Q4_OFFSET(Header, mtpLayers, 100);
Q4_OFFSET(Header, topK, 104);
Q4_OFFSET(Header, vocab, 108);
Q4_OFFSET(Header, generation, 112);
Q4_OFFSET(Header, revision, 128);
Q4_OFFSET(Header, reserved, 148);
Q4_OFFSET(Header, configSha, 152);
Q4_OFFSET(Header, indexSha, 184);
Q4_OFFSET(Header, fileSha, 216);
Q4_OFFSET(Header, reservedTail, 248);
Q4_OFFSET(CoreEntry, name, 0);
Q4_OFFSET(CoreEntry, offset, 128);
Q4_OFFSET(CoreEntry, length, 136);
Q4_OFFSET(CoreEntry, dims, 144);
Q4_OFFSET(CoreEntry, rank, 160);
Q4_OFFSET(CoreEntry, codecId, 162);
Q4_OFFSET(CoreEntry, group, 164);
Q4_OFFSET(CoreEntry, rowBytes, 168);
Q4_OFFSET(CoreEntry, flags, 172);
Q4_OFFSET(CoreEntry, reserved, 176);
Q4_OFFSET(HotExpert, layer, 0);
Q4_OFFSET(HotExpert, expert, 2);
Q4_OFFSET(HotExpert, count, 4);
Q4_OFFSET(Q2Group, low, 4);
Q4_OFFSET(Q3Group, high, 20);
Q4_OFFSET(Q4Group, nibbles, 4);
Q4_OFFSET(Q6Group, scale, 0);
Q4_OFFSET(Q6Group, bias, 2);
Q4_OFFSET(Q6Group, low, 4);
Q4_OFFSET(Q6Group, high, 36);
Q4_OFFSET(Q8Group, scale, 0);
Q4_OFFSET(Q8Group, bias, 2);
Q4_OFFSET(Q8Group, codes, 4);
static_assert(sizeof(Q6Group)==52 && alignof(Q6Group)==4);
static_assert(sizeof(Q8Group)==68 && alignof(Q8Group)==4);
Q4_OFFSET(PleI8Row, codes, 16);
Q4_OFFSET(PleQ4Row, nibbles, 16);
#undef Q4_OFFSET
static_assert(sizeof(Q2Group)==20 && sizeof(Q3Group)==28 && sizeof(Q4Group)==68);
static_assert(sizeof(PleI8Row)==144 && sizeof(PleQ4Row)==80);
static_assert(page == 16384 && std::has_single_bit(page));
static_assert(3*2048*512/64*sizeof(Q2Group) == 60*page);
static_assert(3*2048*512/64*sizeof(Q3Group) == 84*page);
static_assert(3*2048*512/128*sizeof(Q4Group) == 102*page);
static_assert((256+923*192+page-1)/page == 11);
static_assert((256+10496*8+page-1)/page == 6);

// Validates the text packs and optional vision sidecar without scanning cold payloads. Retains open
// descriptors to the generation. New reader FDs must resolve to the same inodes.
class ModelFiles {
public:
    explicit ModelFiles(const std::filesystem::path&, Profile = Profile::V1);
    const Header& header(Role) const;
    std::span<const CoreEntry> entries() const;
    std::span<const HotExpert> ranking() const;
    const CoreEntry& find(std::string_view) const;
    bool hasVisual() const;
    std::string_view visualIssue() const;
    std::span<const CoreEntry> visualEntries() const;
    const CoreEntry& findVisual(std::string_view) const;
    // Keep the charge alive for exactly the lifetime of the allocated ViT buffers.
    struct VisualCharge;
    std::shared_ptr<VisualCharge> chargeVisual(uint64_t bytes) const;
    uint64_t liveVisualBytes() const;
    uint64_t expertOffset(uint32_t layer, uint32_t expert) const;
    void verifyDigests() const; // optional installation pass
    int openReader(Role, bool noCache = false) const; // caller closes
private:
    friend class ResidentCoreLoader;
    friend class ExpertStreamer;
    struct CoreCharge;
    std::shared_ptr<CoreCharge> chargeCore(uint64_t bytes) const;
    uint64_t liveCoreBytes() const;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};
} // namespace q4ios
