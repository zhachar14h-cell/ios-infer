#include "q4ios/format.h"
#include "posix_io.h"
#include <CommonCrypto/CommonDigest.h>
#include <atomic>
#include <cstring>
#include <map>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace q4ios {
using namespace detail;
namespace {
enum Policy { Hash, Sensitive, HcMix, Projection };
struct Rule {
    const char* name;
    std::array<uint32_t, 4> dims;
    uint16_t rank;
    uint32_t flags;
    Policy policy;
};
#include "qwen4_schema.inc"

constexpr const char* names[] = {"resident_core.q4moe", "routed_experts.q4moe", "ple_layer2.q4moe",
                                 "visual_encoder.q4moe"};
std::size_t indexOf(Role role) {
    check(role >= Role::Core && role <= Role::Visual, "unknown file role");
    return static_cast<unsigned>(role)-1;
}
template<class T> bool zero(const T& bytes) {
    return std::all_of(bytes.begin(), bytes.end(), [](auto b) { return b == 0; });
}
template<std::size_t N> bool matches(const std::array<uint8_t, N>& data, const char* hex) {
    constexpr std::string_view digits = "0123456789abcdef";
    for (auto b : data)
        if (*hex++ != digits[b>>4] || *hex++ != digits[b&15]) return false;
    return true;
}

bool routedAffine(Codec c) { return c >= Codec::Q2_5 && c <= Codec::Q4_25; }
bool wideAffine(Codec c) { return c == Codec::Q6_5 || c == Codec::Q8_5; }
bool validRouted(Codec c, Profile p) {
    return routedAffine(c) || (p == Profile::Mini && (c == Codec::BF16 || c == Codec::FP32));
}
bool validCore(Codec c, Profile p) { return wideAffine(c) || validRouted(c, p); }
uint32_t group(Codec c) {
    return c == Codec::Q4_25 ? 128 : (routedAffine(c) || wideAffine(c)) ? 64 : 1;
}
uint32_t rowBytes(uint32_t width, Codec codec, bool mini) {
    if (mini && codec == Codec::Q4_25 && width == 64) width = 128;
    check(width % group(codec) == 0, "incomplete group");
    switch (codec) {
    case Codec::Q6_5: return width/64*sizeof(Q6Group);
    case Codec::Q8_5: return width/64*sizeof(Q8Group);
    case Codec::Q2_5: return width/64*20;
    case Codec::Q3_5: return width/64*28;
    case Codec::Q4_25: return width/128*68;
    case Codec::I64: return width*8;
    case Codec::BF16: return width*2;
    case Codec::FP32: return width*4;
    default: throw std::runtime_error("unknown scalar or affine codec");
    }
}

void checkHeader(const Header& h, Role role, Profile profile, uint64_t size) {
    const bool mini = profile == Profile::Mini;
    check(h.magic == magic && h.role == role && h.version == version &&
          h.endian == endianMarker && h.pageBytes == page, "wrong Q4MOE prefix");
    check(!h.flags && !h.reserved && !h.reservedTail, "unknown flags or reserved header bytes");
    check(h.hidden == (mini ? 256 : 2048) && h.intermediate == (mini ? 64 : 512) &&
          h.layers == (mini ? 4 : 40) && h.experts == (mini ? 32 : 256) &&
          h.streams == 4 && h.mtpLayers == 1 && h.topK == 8 &&
          h.vocab == (mini ? 512 : 248320), "wrong dimensions");
    check(matches(h.revision, "c93e56b88723044caa5fb44d752795e41f7a0cc8") &&
          !zero(h.generation) && !zero(h.fileSha), "source revision or digest");
    if (!mini) {
        check(matches(h.configSha, "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba") &&
              matches(h.indexSha, "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"),
              "wrong checkpoint");
    }
    check(size == h.fileBytes && h.headerBytes <= size &&
          h.extent <= size-h.headerBytes && up(h.extent, page) == size-h.headerBytes,
          "file size or extent");
    uint64_t count = 0;
    uint32_t stride = 0;
    if (role == Role::Core || role == Role::Visual) {
        count = role == Role::Visual ? (mini ? 33 : 333) :
                (mini ? std::size(miniRules) : std::size(fullRules));
        stride = sizeof(CoreEntry);
        check(h.codec == Codec::Mixed && !h.recordStride && h.recordCount == count,
              role == Role::Visual ? "visual profile" : "core profile");
    } else if (role == Role::Routed) {
        count = (h.layers+1)*h.experts;
        if (profile == Profile::SyntheticSubset) {
            check(h.recordCount >= 2*h.experts && h.recordCount <= count &&
                  h.recordCount % h.experts == 0, "invalid benchmark subset");
            count = h.recordCount;
        }
        stride = sizeof(HotExpert);
        check(h.recordCount == count && validRouted(h.codec, profile), "expert profile");
        auto bytes = 2*h.intermediate*rowBytes(h.hidden, h.codec, mini)
                     + h.hidden*rowBytes(h.intermediate, h.codec, mini);
        check(h.recordStride == up(bytes, page) && h.extent == count*h.recordStride, "expert length");
    } else {
        uint32_t row = 0;
        if (h.codec == Codec::PLE_I8) row = 144;
        if (h.codec == Codec::PLE_Q4) row = 80;
        if (mini && (h.codec == Codec::FP32 || h.codec == Codec::BF16))
            row = rowBytes(16, h.codec, mini);
        check(row && h.recordStride == row && h.recordCount == (mini ? 5120 : 160003584) &&
              h.extent == row*h.recordCount, "PLE profile");
    }
    check(h.directoryOffset == (count ? 256 : 0) && h.directoryCount == count &&
          h.directoryStride == stride && h.headerBytes == up(256+count*stride, page),
          "invalid directory geometry");
}

void checkEntry(const Header& h, const CoreEntry& e, const Rule& r, Codec codec,
                bool mini, uint64_t& end) {
    char expected[128]{};
    std::memcpy(expected, r.name, std::strlen(r.name));
    check(!std::memcmp(expected, e.name, sizeof expected), "unknown, duplicate or unsorted key");
    check(e.dims == r.dims && e.rank == r.rank && zero(e.reserved), "entry shape or reserved bytes");
    check(!(e.flags & ~OFFSET_NORM) && e.flags == r.flags, "invalid OFFSET_NORM or unknown bits");
    check(e.codec() == codec && e.group == group(codec), "wrong tensor codec");
    auto cols = r.dims[r.rank-1];
    if (h.role == Role::Visual && codec == Codec::Q4_25) {
        check(cols % 4 == 0, "unaligned visual projection");
        const auto padded = up(cols, 128); // Only storage includes the final group's unused columns.
        check(padded <= UINT32_MAX, "visual projection width overflow");
        cols = uint32_t(padded);
    }
    const auto row = rowBytes(cols, codec, mini);
    uint64_t bytes = row;
    for (unsigned d = 0; d+1 < r.rank; ++d) bytes *= r.dims[d];
    check(e.rowBytes == row && e.length == bytes && e.offset == up(end, 256) &&
          e.offset <= h.fileBytes && bytes <= h.fileBytes-e.offset,
          h.role == Role::Visual ? "invalid visual record span" : "invalid core record span");
    end = e.offset+bytes;
}

void checkCore(const Header& h, const Header& routed, const Header& ple,
               std::span<const CoreEntry> entries, Profile profile) {
    const bool mini = profile == Profile::Mini;
    std::span<const Rule> rules = mini ? std::span<const Rule>(miniRules) : std::span<const Rule>(fullRules);
    if (mini) check(routedAffine(routed.codec) ? ple.codec == Codec::PLE_I8 || ple.codec == Codec::PLE_Q4 :
                    ple.codec == routed.codec, "inconsistent Mini profile");
    // Only the original all-FP32 Mini parity fixture stores sensitive tensors as FP32.
    const bool fp32Fixture = mini && routed.codec == Codec::FP32 &&
        std::all_of(entries.begin(), entries.end(), [](const auto& e) {
            return e.codec() == Codec::FP32 || e.codec() == Codec::I64;
        });
    const auto sensitive = fp32Fixture ? Codec::FP32 : Codec::BF16;
    uint64_t end = h.headerBytes;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& r = rules[i];
        const auto& e = entries[i];
        auto codec = e.codec();
        switch (r.policy) {
        case Projection: check(validCore(codec, profile), "unsupported core codec"); break;
        case HcMix:
            check(codec == sensitive || wideAffine(codec) || (!mini && codec == Codec::Q4_25),
                  "wrong tensor codec");
            break;
        case Sensitive: codec = sensitive; break;
        case Hash: codec = Codec::I64; break;
        }
        checkEntry(h, e, r, codec, mini, end);
    }
    check(end-h.headerBytes == h.extent, "wrong core extent");
}

void checkVisual(const Header& h, std::span<const CoreEntry> entries, bool mini) {
    const uint32_t width = mini ? 32 : 1152, side = mini ? 4 : 48, patch = mini ? 2 : 16;
    const uint32_t depth = mini ? 2 : 27, intermediate = mini ? 64 : 4304;
    // Match visual_schema in ASCII order, including blocks.10 before blocks.2.
    struct Shape { uint32_t rows, cols; Policy policy; };
    std::map<std::string, Shape> rules;
    auto add = [&](const std::string& name, uint32_t rows, uint32_t cols = 0) {
        rules["model.visual."+name+".bias"] = {rows, 0, Sensitive};
        rules["model.visual."+name+".weight"] = {rows, cols, cols ? Projection : Sensitive};
    };
    for (uint32_t i = 0; i < depth; ++i) {
        const auto p = "blocks."+std::to_string(i)+".";
        add(p+"norm1", width);
        add(p+"norm2", width);
        add(p+"attn.qkv", 3*width, width);
        add(p+"attn.proj", width, width);
        add(p+"mlp.linear_fc1", intermediate, width);
        add(p+"mlp.linear_fc2", width, intermediate);
    }
    add("merger.norm", width);
    add("merger.linear_fc1", 4*width, 4*width);
    add("merger.linear_fc2", h.hidden, 4*width);
    rules["model.visual.pos_embed.weight"] = {side*side, width, Sensitive};
    rules["model.visual.patch_embed.proj.bias"] = {width, 0, Sensitive};
    rules["model.visual.patch_embed.proj.weight"] = {width, 3*2*patch*patch, Sensitive};
    check(rules.size() == entries.size(), "visual directory count");
    Codec projection = Codec::Mixed;
    uint64_t end = h.headerBytes;
    std::size_t i = 0;
    for (const auto& [name, shape] : rules) {
        const auto& e = entries[i++];
        if (shape.policy == Projection && projection == Codec::Mixed) {
            projection = e.codec();
            check(projection == Codec::BF16 || projection == Codec::Q4_25, "unsupported visual codec");
        }
        const Rule r{name.c_str(), {shape.rows, shape.cols}, uint16_t(shape.cols ? 2 : 1), 0, shape.policy};
        checkEntry(h, e, r, r.policy == Projection ? projection : Codec::BF16, mini, end);
    }
    check(end-h.headerBytes == h.extent, "wrong visual extent");
}

const CoreEntry& findEntry(std::span<const CoreEntry> dir, std::string_view name) {
    auto it = std::lower_bound(dir.begin(), dir.end(), name,
                               [](const auto& e, auto key) { return e.name < key; });
    check(it != dir.end() && it->name == name, "unknown tensor");
    return *it;
}
void checkRank(const Header& h, std::span<const HotExpert> ranks) {
    std::vector<bool> seen(ranks.size());
    uint32_t lastCount = UINT32_MAX, lastKey = 0;
    for (const auto& r : ranks) {
        const uint32_t key = r.layer*h.experts + r.expert;
        check(r.expert < h.experts && key < ranks.size() && !seen[key], "invalid ranking permutation");
        check(r.count < lastCount || (r.count == lastCount && (key > lastKey || &r == ranks.data())),
              "unsorted expert ranks");
        seen[key] = true;
        lastKey = key;
        lastCount = r.count;
    }
}
} // namespace

struct ModelFiles::Impl {
    std::filesystem::path root;
    std::array<Header, std::size(names)> headers;
    Fd fds[std::size(names)];
    struct stat identity[std::size(names)];
    std::vector<CoreEntry> entries, visual;
    std::string visualIssue;
    std::vector<HotExpert> ranks;
    std::atomic<uint64_t> liveCore{0}, liveVisual{0};
};

// Copies of a loader share one charge. Independent loaders sharing these
// model files each contribute their actual allocation until released.
struct ModelFiles::CoreCharge {
    std::shared_ptr<Impl> files;
    uint64_t bytes;
    CoreCharge(std::shared_ptr<Impl> f, uint64_t n) : files(std::move(f)), bytes(n) {
        files->liveCore.fetch_add(bytes);
    }
    ~CoreCharge() { files->liveCore.fetch_sub(bytes); }
};
std::shared_ptr<ModelFiles::CoreCharge> ModelFiles::chargeCore(uint64_t bytes) const {
    return std::make_shared<CoreCharge>(impl_, bytes);
}
uint64_t ModelFiles::liveCoreBytes() const { return impl_->liveCore.load(); }

struct ModelFiles::VisualCharge {
    std::shared_ptr<Impl> files;
    uint64_t bytes;
    VisualCharge(std::shared_ptr<Impl> f, uint64_t n) : files(std::move(f)), bytes(n) {
        files->liveVisual.fetch_add(bytes);
    }
    ~VisualCharge() { files->liveVisual.fetch_sub(bytes); }
};
std::shared_ptr<ModelFiles::VisualCharge> ModelFiles::chargeVisual(uint64_t bytes) const {
    check(hasVisual(), "visual encoder unavailable");
    return std::make_shared<VisualCharge>(impl_, bytes);
}
uint64_t ModelFiles::liveVisualBytes() const { return impl_->liveVisual.load(); }

ModelFiles::ModelFiles(const std::filesystem::path& root, Profile profile)
    : impl_(std::make_shared<Impl>()) {
    auto& p = *impl_;
    p.root = std::filesystem::absolute(root);
    const bool mini = profile == Profile::Mini;
    auto load = [&](Role role) {
        const auto i = indexOf(role);
        const bool visual = role == Role::Visual;
        Fd file(::open((p.root/names[i]).c_str(), O_RDONLY|O_CLOEXEC|(visual ? O_NONBLOCK|O_NOFOLLOW : 0)));
        int fd = file.value;
        if (visual && fd < 0 && errno == ENOENT) return;
        if (fd < 0 || fstat(fd, &p.identity[i])) ioError(names[i]);
        if (visual) check(S_ISREG(p.identity[i].st_mode), "visual encoder is not a regular file");
        auto& h = p.headers[i];
        preadAll(fd, &h, sizeof h, 0);
        checkHeader(h, role, profile, p.identity[i].st_size);
        const auto& first = p.headers[0];
        check(first.generation == h.generation && first.revision == h.revision &&
              first.configSha == h.configSha && first.indexSha == h.indexSha, "mixed generations");
        const auto dirBytes = h.directoryStride*h.directoryCount;
        if (role == Role::Core || visual) {
            auto& dir = visual ? p.visual : p.entries;
            dir.resize(h.directoryCount);
            preadAll(fd, dir.data(), dirBytes, 256);
            if (visual) checkVisual(h, dir, mini);
        } else if (role == Role::Routed) {
            p.ranks.resize(h.directoryCount);
            preadAll(fd, p.ranks.data(), dirBytes, 256);
            checkRank(h, p.ranks);
        }
        std::vector<uint8_t> slack(h.headerBytes-256-dirBytes);
        preadAll(fd, slack.data(), slack.size(), 256+dirBytes);
        check(zero(slack), "nonzero header padding");
        p.fds[i].value = std::exchange(file.value, -1);
    };
    for (auto role : {Role::Core, Role::Routed, Role::Ple}) load(role);
    checkCore(p.headers[0], p.headers[1], p.headers[2], p.entries, profile);
    try {
        load(Role::Visual);
    } catch (const std::exception& e) {
        p.visual.clear();
        p.visualIssue = e.what();
    }
}

const Header& ModelFiles::header(Role role) const {
    if (role == Role::Visual) check(hasVisual(), "visual encoder unavailable");
    return impl_->headers[indexOf(role)];
}
std::span<const CoreEntry> ModelFiles::entries() const { return impl_->entries; }
std::span<const HotExpert> ModelFiles::ranking() const { return impl_->ranks; }
const CoreEntry& ModelFiles::find(std::string_view name) const {
    return findEntry(entries(), name);
}
bool ModelFiles::hasVisual() const { return !impl_->visual.empty(); }
std::string_view ModelFiles::visualIssue() const { return impl_->visualIssue; }
std::span<const CoreEntry> ModelFiles::visualEntries() const { return impl_->visual; }
const CoreEntry& ModelFiles::findVisual(std::string_view name) const {
    check(hasVisual(), "visual encoder unavailable");
    return findEntry(visualEntries(), name);
}
uint64_t ModelFiles::expertOffset(uint32_t layer, uint32_t expert) const {
    const auto& h = header(Role::Routed);
    check(expert < h.experts && layer < h.recordCount/h.experts, "expert out of range");
    return h.headerBytes + (uint64_t(layer)*h.experts+expert)*h.recordStride;
}
int ModelFiles::openReader(Role role, bool noCache) const {
    if (role == Role::Visual) check(hasVisual(), "visual encoder unavailable");
    auto i = indexOf(role);
    Fd fd(::open((impl_->root/names[i]).c_str(), O_RDONLY|O_CLOEXEC));
    struct stat s{};
    if (fd.value < 0 || fstat(fd.value, &s)) ioError("open reader");
    auto& expected = impl_->identity[i];
    check(s.st_dev == expected.st_dev && s.st_ino == expected.st_ino && s.st_size == expected.st_size,
          "model replaced during load");
    if (noCache && fcntl(fd.value, F_NOCACHE, 1)) ioError("F_NOCACHE");
    int result = fd.value;
    fd.value = -1;
    return result;
}
void ModelFiles::verifyDigests() const {
    std::vector<uint8_t> block(4u<<20);
    for (auto role : {Role::Core, Role::Routed, Role::Ple, Role::Visual}) {
        if (role == Role::Visual && !hasVisual()) continue;
        const auto i = indexOf(role);
        CC_SHA256_CTX context;
        CC_SHA256_Init(&context);
        const auto& h = impl_->headers[i];
        const auto dir = role == Role::Visual ? visualEntries() : entries();
        std::size_t nextEntry = 0;
        uint64_t previousEnd = h.headerBytes;
        // Scalar Mini fixtures preserve every original row. Quantized tables
        // encode each inaccessible row as eight 1.0h scales and zero codes.
        uint64_t tail = h.fileBytes;
        if (h.role == Role::Ple && (h.codec == Codec::PLE_I8 || h.codec == Codec::PLE_Q4))
            tail = h.headerBytes + uint64_t(h.vocab == 512 ? 4806 : 160003086)*h.recordStride;
        for (uint64_t off = 0; off < h.fileBytes; off += block.size()) {
            const auto n = std::min<uint64_t>(block.size(), h.fileBytes-off);
            preadAll(impl_->fds[i].value, block.data(), n, off);
            if (!off) std::memset(block.data()+216, 0, 32);
            const auto checkFill = [&](uint64_t a, uint64_t b) {
                a = std::max(a, off);
                b = std::min<uint64_t>(b, off+n);
                if (a < b) check(zero(std::span(block).subspan(a-off, b-a)), "nonzero payload padding");
            };
            if (role == Role::Core || role == Role::Visual) {
                while (nextEntry < dir.size()) {
                    const auto& e = dir[nextEntry];
                    checkFill(previousEnd, e.offset);
                    if (e.offset >= off+n) break;
                    previousEnd = e.offset+e.length;
                    ++nextEntry;
                }
            }
            for (auto a = std::max(off, tail); a < std::min(off+n, h.headerBytes+h.extent); ++a) {
                auto col = (a-tail)%h.recordStride;
                check(block[a-off] == (col < 16 && (col&1) ? 0x3c : 0), "invalid PLE tail row");
            }
            checkFill(h.headerBytes+h.extent, h.fileBytes);
            CC_SHA256_Update(&context, block.data(), static_cast<CC_LONG>(n));
        }
        std::array<uint8_t, 32> sha;
        CC_SHA256_Final(sha.data(), &context);
        check(sha == h.fileSha, "file checksum mismatch");
    }
}
} // namespace q4ios
