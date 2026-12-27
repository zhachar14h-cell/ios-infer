#include "q4ios/io_streamer.h"
#include "q4ios/tokenizer.h"
#include "posix_io.h"
#include "transfer.h"
#ifdef Q4IOS_TESTING
#include "io_faults.h"
#endif
#include <TargetConditionals.h>
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR
#include <os/proc.h>
#endif
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <list>
#include <numeric>
#include <thread>
#include <unordered_map>

namespace q4ios {
using namespace detail;
std::size_t detail::rowBytes(Codec c, std::size_t n) {
    switch (c) {
        case Codec::Q2_5: case Codec::Q3_5: case Codec::Q6_5: case Codec::Q8_5:
            check(n%64==0, "incomplete affine group");
            return (n/64)*(c==Codec::Q2_5 ? sizeof(Q2Group) : c==Codec::Q3_5 ? sizeof(Q3Group) :
                           c==Codec::Q6_5 ? sizeof(Q6Group) : sizeof(Q8Group));
        case Codec::Q4_25:
            check(n==64 || n%128==0, "incomplete Q4 group");
            return ((n+127)/128)*68;
        case Codec::BF16: return n*2;
        case Codec::FP32: return n*4;
        default: throw std::runtime_error("unsupported linear codec");
    }
}

std::optional<uint64_t> availableMemory() {
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR
    return os_proc_available_memory();
#elif defined(Q4IOS_TESTING)
    if (test::availableMemory) return test::availableMemory();
#endif
    return std::nullopt;
}
namespace {
using Read = std::shared_ptr<Transfer>;
using Job = std::function<void(int)>;
constexpr unsigned maxWorkers = 8;

Fd openStreamReader(const ModelFiles& files, Role role, bool noCache) {
    Fd fd(files.openReader(role, noCache));
    if (role == Role::Ple && fcntl(fd.value, F_RDAHEAD, 0) < 0) ioError("F_RDAHEAD");
    return fd;
}

// A descriptor per thread, with distinct urgent and prediction queues. Drain
// both on shutdown, including jobs with an already submitted GPU consumer.
class Workers {
    struct Task {
        Job run;
        const Transfer* prediction; // owned by the queued closure
    };
    std::mutex lock_;
    std::condition_variable wake_;
    std::list<Task> demand_, predictions_;
    bool stopping_ = false;
    std::vector<std::thread> threads_;

    void run(Fd fd) {
        for (;;) {
            Job task;
            {
                std::unique_lock hold(lock_);
                wake_.wait(hold, [&] { return stopping_ || !demand_.empty() || !predictions_.empty(); });
                auto& q = demand_.empty() ? predictions_ : demand_;
                if (q.empty()) return;
                task = std::move(q.front().run);
                q.pop_front();
            }
            task(fd.value);
        }
    }
    void stop() {
        {
            std::lock_guard hold(lock_);
            stopping_ = true;
        }
        wake_.notify_all();
        for (auto& t : threads_) t.join();
    }
public:
    Workers(const ModelFiles& files, Role role, unsigned count, bool noCache = false) {
        check(count >= 1 && count <= maxWorkers, "io_split must be 1..8");
        try {
            for (unsigned i = 0; i < count; ++i) {
                threads_.emplace_back(&Workers::run, this, openStreamReader(files, role, noCache));
            }
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Workers() { stop(); }
    void submit(Job job, const Transfer* prediction = nullptr) {
#ifdef Q4IOS_TESTING
        if (test::onSubmit) test::onSubmit(job);
#endif
        {
            std::lock_guard hold(lock_);
            (prediction ? predictions_ : demand_).push_back({std::move(job), prediction});
        }
        wake_.notify_one();
    }
    void promote(const Transfer* read) {
        std::lock_guard hold(lock_);
        auto it = std::find_if(predictions_.begin(), predictions_.end(),
                               [read](const Task& task) { return task.prediction == read; });
        // If a worker already took this job there is nothing left to promote.
        if (it != predictions_.end()) demand_.splice(demand_.end(), predictions_, it);
    }
};

struct Slot {
    MetalBuffer buffer;
    std::size_t offset;
    SharedEvent ready;
    uint64_t generation = 0;
    std::shared_ptr<Fence> fence = std::make_shared<Fence>();
    std::weak_ptr<Transfer> owner;
    uint32_t candidate = UINT32_MAX;

    bool retired() const {
        return owner.expired() && fence->releasedByOwner.load(std::memory_order_acquire)
               && fence->complete();
    }
};

// All mutation of the ring is under its streamer's lock. GPU callbacks and
// readers only release ownership. The sequence counter prevents missed wakeups.
class Ring {
    std::vector<Slot> slots_;
    MetalBuffer status_;
    std::size_t next_ = 0, bytes_;
    uint64_t scanned_ = 0;
public:
    std::shared_ptr<std::atomic<uint64_t>> released = std::make_shared<std::atomic<uint64_t>>(0);
    Ring(const MetalContext& metal, unsigned count, std::size_t bytes, bool ple = false)
        : bytes_(bytes) {
        check(count && count <= 10496, "invalid ring capacity");
        status_ = metal.resident(up(count*4, page));
        MetalBuffer arena;
        if (ple) arena = metal.staging(up(count*4096, page));
        for (unsigned i = 0; i < count; ++i) {
            Slot slot;
            slot.buffer = ple ? arena : metal.staging(bytes);
            slot.offset = ple ? i*4096 : 0;
            slot.ready = metal.event();
            slots_.push_back(std::move(slot));
        }
    }
    void consider(const Read& read, uint32_t key) {
        slots_[read->statusOffset/4].candidate = key;
    }
    template<class Promote>
    void retire(Promote promote) {
        auto epoch = released->load();
        if (scanned_ == epoch) return;
        auto status = static_cast<const uint32_t*>(status_.contents());
        for (size_t i = 0; i < slots_.size(); ++i) {
            auto& s = slots_[i];
            if (s.candidate == UINT32_MAX || !s.retired()) continue;
            if (status[i]) promote(s.candidate, s.buffer);
            s.candidate = UINT32_MAX;
        }
        scanned_ = epoch;
    }
    Read acquire() {
        for (unsigned j = 0; j < slots_.size(); ++j) {
            std::size_t i = next_;
            next_ = (next_+1)%slots_.size();
            auto& s = slots_[i];
            // Expiration includes the pread job, every CPU handle, and every
            // command's completion handler. Never reclaim via generation alone.
            if (s.candidate != UINT32_MAX || !s.retired()) continue;
            if (s.fence->failed) s.fence = std::make_shared<Fence>();
            check(s.generation != UINT64_MAX, "slot generation exhausted");
            auto r = std::make_shared<Transfer>();
            r->buffer = s.buffer;
            r->offset = s.offset;
            r->status = status_;
            r->statusOffset = i*4;
            r->bytes = bytes_;
            r->available = s.ready;
            r->generation = ++s.generation;
            r->fence = s.fence;
            s.fence->releasedByOwner.store(false, std::memory_order_relaxed);
            r->released = released;
            s.owner = r;
            return r;
        }
        return {};
    }
};

struct ReadMeter {
    std::mutex lock;
    uint64_t start=0, active=0, bytes=0, ns=0;
    void begin() {
        std::lock_guard hold(lock);
        if (!active++) start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    }
    void end(size_t count) {
        std::lock_guard hold(lock);
        bytes+=count;
        if (!--active) ns+=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
    }
};
void readExpert(int fd, const Read& r, uint64_t offset, ReadMeter& meter) {
    try {
        check(!r->cancelled, "discarded prediction");
        meter.begin();
        try { preadAll(fd, r->buffer.contents(), r->bytes, offset); }
        catch (...) { meter.end(0); throw; }
        meter.end(r->bytes);
        check(!r->cancelled, "discarded prediction");
    } catch (...) {
        r->publish(std::current_exception());
        return;
    }
    r->publish();
}

uint64_t subtract(uint64_t remaining, uint64_t charge) {
    return remaining > charge ? remaining-charge : 0;
}
int64_t headroomSlots(const IoOptions& options, uint32_t stride) {
    auto available = availableMemory();
    if (!available) return INT64_MAX/stride;
    // Widen the subtraction so even a UINT64_MAX reservation stays a deficit.
    const auto bytes = static_cast<__int128>(*available) - options.guardBytes - options.unallocatedBytes();
    const int64_t delta = std::clamp<__int128>(bytes, INT64_MIN, INT64_MAX);
    // Division truncates toward zero. A partial slot shortfall costs a full slot.
    return delta/stride - (delta%stride < 0);
}
} // namespace

ReadTicket::ReadTicket(Read r) : transfer_(std::move(r)) {}
void ReadTicket::wait() const {
    check(bool(transfer_), "empty read ticket");
    transfer_->published.wait(false, std::memory_order_acquire);
    transfer_->checkPublished();
}
bool ReadTicket::ready() const {
    return transfer_ && transfer_->published.load(std::memory_order_acquire);
}
const void* ReadTicket::data() const {
    wait();
    return static_cast<const std::byte*>(transfer_->buffer.contents())+transfer_->offset;
}
std::size_t ReadTicket::size() const { return transfer_ ? transfer_->bytes : 0; }
uint64_t ReadTicket::generation() const { return transfer_ ? transfer_->generation : 0; }
uint64_t ReadTicket::lastGpuUse() const { return transfer_ ? transfer_->fence->last.load() : 0; }
bool ReadTicket::pinned() const { return transfer_ && transfer_->hot; }

namespace {
// Acquire under the writer's mutex. The command's completion handler may
// release the last reference on any thread, without needing that mutex.
template<class T>
std::shared_ptr<void> gpuLease(const std::shared_ptr<T>& owner) {
    ++owner->readers;
    return {owner.get(), [owner](void*) {
        if (!--owner->readers) owner->readers.notify_all();
    }};
}
constexpr uint32_t embedRows = 24576;
constexpr uint32_t hashSize = 65536, hashMask = hashSize - 1;
static_assert(std::has_single_bit(hashSize) && hashSize >= 2 * embedRows);

struct CoreLayout {
    const ModelFiles& files;
    const CoreEntry* embedding;
    std::size_t limit, bytes;

    CoreLayout(const ModelFiles& f, std::size_t slabLimit)
        : files(f), embedding(&f.find("model.language_model.embed_tokens.weight")),
          limit(slabLimit ? slabLimit : SIZE_MAX), bytes(f.header(Role::Core).fileBytes) {
        limit -= limit%page;
        check(limit >= page, "slab too small");
        bool cache = embedding->dims[0] > embedRows;
#ifdef Q4IOS_TESTING
        cache |= test::cacheMiniEmbeddings;
#endif
        if (cache) bytes -= embedding->length;
        else embedding = nullptr;
    }

    // Plan and load use the same row boundaries, including slack for rows
    // that straddle the device's maximum buffer length.
    std::size_t split(auto bind) const {
        std::size_t cursor = 0, capacity = 0, allocated = 0;
        for (const auto& e : files.entries()) {
            if (&e == embedding) continue;
            check(e.rowBytes <= limit, "single row exceeds buffer cap");
            for (uint64_t pos = 0; pos < e.length;) {
                cursor = up(cursor, 256);
                if (cursor+e.rowBytes > capacity) {
                    auto remaining = files.header(Role::Core).fileBytes-e.offset-pos;
                    if (embedding && e.offset < embedding->offset) remaining -= embedding->length;
                    capacity = std::min<std::size_t>(limit, up(remaining, page));
                    allocated += capacity;
                    cursor = 0;
                }
                auto n = std::min<std::size_t>(e.length-pos, (capacity-cursor)/e.rowBytes*e.rowBytes);
                bind(e, pos, n, cursor, capacity);
                pos += n;
                cursor += n;
            }
        }
        return allocated;
    }
};
} // namespace

struct ResidentCoreLoader::EmbeddingCache {
    Fd fd;
    const CoreEntry& entry;
    std::mutex lock;
    std::atomic<unsigned> readers{0};
    std::array<uint32_t,embedRows> ids;
    std::array<bool,embedRows> referenced{};
    uint32_t hand = 0;
    MetalBuffer data, hash;
    EmbedHashEntry* table;

    static std::size_t bytes(const CoreEntry& e) {
        return up(sizeof(EmbeddingCache),page) + up(embedRows*e.rowBytes,page)
               + up(hashSize*sizeof(EmbedHashEntry),page);
    }
    EmbeddingCache(Fd reader, const CoreEntry& e, const MetalContext& metal)
        : fd(std::move(reader)), entry(e), data(metal.resident(up(embedRows*e.rowBytes,page))),
          hash(metal.resident(up(hashSize*sizeof(EmbedHashEntry),page))),
          table(static_cast<EmbedHashEntry*>(hash.contents())) {
        ids.fill(UINT32_MAX);
        std::fill_n(table, hashSize, EmbedHashEntry{UINT32_MAX,0});
    }
    static uint32_t home(uint32_t id) { return (id*2654435761u)&hashMask; }
    uint32_t find(uint32_t id) const {
        auto i = home(id);
        while (table[i].id != UINT32_MAX && table[i].id != id) i = (i+1)&hashMask;
        return i;
    }
    void erase(uint32_t id) {
        auto hole = find(id);
        // Move back exactly the entries whose linear probe crosses the hole,
        // including clusters that wrap around the end of the table.
        for (auto i = (hole+1)&hashMask; table[i].id != UINT32_MAX; i = (i+1)&hashMask) {
            const auto start = home(table[i].id);
            if (((hole-start)&hashMask) < ((i-start)&hashMask)) {
                table[hole] = table[i];
                hole = i;
            }
        }
        table[hole] = {UINT32_MAX,0};
    }
    const std::byte* row(uint32_t id, std::unique_lock<std::mutex>& hold) {
        check(id < entry.dims[0], "token outside vocabulary");
        auto i = find(id);
        // Never stall a second GPU reader while an earlier command is
        // still being encoded. Another writer can fill this row as we wait.
        while (table[i].id == UINT32_MAX) {
            auto n = readers.load();
            if (!n) break;
            hold.unlock();
            readers.wait(n);
            hold.lock();
            i = find(id);
        }
        auto slot = table[i].slot;
        auto* base = static_cast<std::byte*>(data.contents());
        if (table[i].id == UINT32_MAX) {
            while (referenced[hand]) {
                referenced[hand] = false;
                hand = (hand+1)%embedRows;
            }
            slot = hand;
            hand = (hand+1)%embedRows;
            if (ids[slot] != UINT32_MAX) {
                erase(ids[slot]);
                ids[slot] = UINT32_MAX; // A failed pread can leave a partial row.
                i = find(id);
            }
            preadAll(fd.value,base+slot*entry.rowBytes,entry.rowBytes,
                     entry.offset+uint64_t(id)*entry.rowBytes);
            ids[slot] = id;
            table[i] = {id,slot};
        }
        referenced[slot] = true;
        return base+slot*entry.rowBytes;
    }
};

std::size_t ResidentCoreLoader::plannedBytes(const ModelFiles& files, std::size_t slabLimit) {
    CoreLayout plan(files,slabLimit);
    auto slabs = plan.bytes <= plan.limit ? up(plan.bytes,page) : plan.split([](auto&&...) {});
    return slabs + (plan.embedding ? EmbeddingCache::bytes(*plan.embedding) : 0);
}

ResidentCoreLoader::ResidentCoreLoader(const ModelFiles& files, const MetalContext& metal,
                                       std::size_t slabLimit) : files_(files), bindings_(files.entries().size()) {
    Fd fd(files.openReader(Role::Core));
    CoreLayout plan(files,std::min(metal.maxBufferLength(),slabLimit ? slabLimit : SIZE_MAX));
    MetalBuffer slab;
    if (plan.bytes <= plan.limit) {
        // Two contiguous reads close the hole left by the embedding matrix.
        slab = metal.resident(up(plan.bytes,page));
        auto* dst = static_cast<std::byte*>(slab.contents());
        auto before = plan.embedding ? plan.embedding->offset : plan.bytes;
        preadAll(fd.value,dst,before,0);
        if (plan.embedding)
            preadAll(fd.value,dst+before,plan.bytes-before,before+plan.embedding->length);
        for (const auto& e : files.entries()) {
            if (&e == plan.embedding) continue;
            auto skip = plan.embedding && e.offset > before ? plan.embedding->length : 0;
            bindings_[&e-files.entries().data()].push_back({slab,e.offset-skip,e.length,0});
        }
        allocated_ = slab.size();
    } else {
        allocated_ = plan.split([&](const CoreEntry& e, size_t pos, size_t n, size_t cursor, size_t capacity) {
            if (!cursor) slab = metal.resident(capacity);
            preadAll(fd.value,static_cast<std::byte*>(slab.contents())+cursor,n,e.offset+pos);
            bindings_[&e-files.entries().data()].push_back({slab,cursor,n,pos/e.rowBytes});
        });
    }
    if (plan.embedding) embedding_ = std::make_shared<EmbeddingCache>(std::move(fd),*plan.embedding,metal);
    allocated_ += embedCacheBytes();
    charge_ = files_.chargeCore(allocated_);
}
std::size_t ResidentCoreLoader::embedRowBytes() const {
    return embedding_ ? embedding_->entry.rowBytes : 0;
}
std::size_t ResidentCoreLoader::embedCacheBytes() const {
    return embedding_ ? EmbeddingCache::bytes(embedding_->entry) : 0;
}
View ResidentCoreLoader::embedCacheData() const {
    return embedding_ ? View{embedding_->data,0,embedRows*embedRowBytes()} : View{};
}
View ResidentCoreLoader::embedHashTable() const {
    return embedding_ ? View{embedding_->hash,0,hashSize*sizeof(EmbedHashEntry)} : View{};
}
uint32_t ResidentCoreLoader::embedCacheSlots() const { return embedding_ ? embedRows : 0; }
uint32_t ResidentCoreLoader::embedHashSize() const { return embedding_ ? hashSize : 0; }
std::shared_ptr<void> ResidentCoreLoader::leaseEmbeddings() const {
    if (!embedding_) return {};
    std::lock_guard hold(embedding_->lock);
    return gpuLease(embedding_);
}
void ResidentCoreLoader::warmEmbeddings(std::span<const uint32_t> ids) const {
    if (!embedding_) return;
    std::unique_lock hold(embedding_->lock);
    for (auto id : ids) embedding_->row(id,hold);
}
void ResidentCoreLoader::prewarmTopRows(uint32_t count) const {
    if (!embedding_ || !count) return;
    std::unique_lock hold(embedding_->lock);
    auto& e = *embedding_;
    while (auto n = e.readers.load()) {
        hold.unlock();
        e.readers.wait(n);
        hold.lock();
    }
    const auto n = std::min<uint32_t>({count,embedRows,uint32_t(e.entry.dims[0])});
    if (!n) return;
    if (e.ids[0] == UINT32_MAX && e.hand == 0) {
        constexpr uint32_t baseRows = 18432, cjkRows = 6139;
        constexpr uint32_t controlSlot = baseRows + cjkRows;
        static_assert(controlSlot + Tokenizer::chatControls.size() == embedRows);
        const bool multilingual = n == embedRows && e.entry.dims[0] > Tokenizer::thinkEnd;
        const auto firstRows = multilingual ? baseRows : n;
        const size_t stride = e.entry.rowBytes;
        auto* dst = static_cast<std::byte*>(e.data.contents());
        preadAll(e.fd.value,dst,firstRows*stride,e.entry.offset);
        if (multilingual) {
            preadAll(e.fd.value,dst+baseRows*stride,cjkRows*stride,e.entry.offset+Tokenizer::cjkStart*stride);
            for (size_t i = 0; i < Tokenizer::chatControls.size(); ++i)
                preadAll(e.fd.value,dst+(controlSlot+i)*stride,stride,e.entry.offset+Tokenizer::chatControls[i]*stride);
            // Only publish IDs once all seven reads have succeeded.
            std::iota(e.ids.begin()+baseRows,e.ids.begin()+controlSlot,Tokenizer::cjkStart);
            std::copy(Tokenizer::chatControls.begin(),Tokenizer::chatControls.end(),e.ids.begin()+controlSlot);
        }
        std::iota(e.ids.begin(),e.ids.begin()+firstRows,0u);
        for (uint32_t slot = 0; slot < n; ++slot) {
            const auto id = e.ids[slot];
            e.referenced[slot] = false;
            e.table[e.find(id)] = {id,slot};
        }
        e.hand = n % embedRows;
        return;
    }
    for (uint32_t id = 0; id < n; ++id) e.row(id,hold);
}
void ResidentCoreLoader::gatherEmbeddings(std::span<const uint32_t> ids, std::span<std::byte> dst) const {
    const auto stride = embedRowBytes();
    check(embedding_ && !ids.empty() && ids.size() <= 64 && dst.size() == ids.size()*stride,
          "invalid embedding gather");
    std::unique_lock hold(embedding_->lock);
    for (auto id : ids) {
        std::memcpy(dst.data(),embedding_->row(id,hold),stride);
        dst = dst.subspan(stride);
    }
}
std::span<const TensorSlice> ResidentCoreLoader::tensor(std::string_view name) const {
    return bindings_.at(&files_.find(name)-files_.entries().data());
}

std::size_t ExpertStreamer::hotTableBytes(const Header& h) {
    check(h.role == Role::Routed && h.experts, "invalid hot table dimensions");
    return up((h.recordCount/h.experts)*(h.experts+1)*sizeof(HotExpertSlot),page);
}

struct ExpertStreamer::Impl {
    ModelFiles files;
    MetalContext metal;
    IoOptions options;
    Header h;
    std::mutex lock;
    Ring ring;
    std::vector<std::weak_ptr<Transfer>> active;
    std::vector<Read> hot;
    struct Layer {
        View table;
        std::vector<MetalBuffer> resources;
        std::size_t shared = 0; // shared slabs precede the routed buffers
        std::atomic<unsigned> readers{0};
    };
    MetalBuffer table;
    std::vector<std::shared_ptr<Layer>> layers;
    const std::size_t gateBytes;
    std::vector<uint32_t> pinned, order;
    enum class Recency : uint8_t { Cold, Seen, Admitted, Referenced };
    std::vector<Recency> recency;
    std::vector<uint32_t> clock;
    std::vector<MetalBuffer> vacant;
    size_t hand = 0;
    std::unordered_map<uint32_t, Read> speculative;
    IoStats counters{};
    ReadMeter meter;
    bool allowPrediction = true;
    bool allowClock = true, clockFrozen = false;
    Workers workers;

    Impl(const ModelFiles& f, const MetalContext& m, IoOptions opt)
        : files(f), metal(m), options(opt), h(files.header(Role::Routed)),
          ring(m, opt.slots, h.recordStride), active(h.recordCount), hot(h.recordCount),
          table(m.resident(hotTableBytes(h))), layers(h.recordCount/h.experts),
          gateBytes(h.intermediate*rowBytes(h.codec,h.hidden)), recency(h.recordCount),
          workers(files, Role::Routed, opt.ioSplit, opt.noCache) {
        check(opt.slots <= h.recordCount, "ring larger than expert set");
        const auto stride = (h.experts+1)*sizeof(HotExpertSlot);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            auto layer = std::make_shared<Layer>();
            layer->table = {table,i*stride,stride};
            layer->resources.reserve(h.experts+3);
            auto entries = layer->table.data<HotExpertSlot>();
            for (uint32_t e = 0; e <= h.experts; ++e)
                entries[e] = {0,0,0,0,e,0};
            layers[i] = std::move(layer);
        }
        pinned.reserve(h.recordCount);
        clock.reserve(h.recordCount);
        for (auto rank : files.ranking()) order.push_back(rank.layer*h.experts+rank.expert);
        prioritizeDraft();
    }
    void prioritizeDraft() {
        std::stable_partition(order.begin(), order.end(), [&](uint32_t k) {
            return (k >= h.recordCount-h.experts) == options.pinDraft;
        });
    }
    size_t capacity() const { return pinned.size()+clock.size()+vacant.size(); }
    void install(uint32_t k, Read read) {
        auto& layer = *layers[k/h.experts];
        uint32_t e = k%h.experts;
        auto addr = read->buffer.gpuAddress()+read->offset;
        layer.table.data<HotExpertSlot>()[e] = {addr,addr+gateBytes,addr+2*gateBytes,0,e,0};
        layer.resources.push_back(read->buffer);
        hot[k] = std::move(read);
    }
    void evict(uint32_t k) {
        auto& layer = *layers[k/h.experts];
        uint32_t e = k%h.experts;
        layer.table.data<HotExpertSlot>()[e] = {0,0,0,0,e,0};
        auto& resources = layer.resources;
        auto buffer = hot[k]->buffer.native();
        auto it = std::find_if(resources.begin()+layer.shared,resources.end(),
                               [buffer](const auto& b) { return b.native() == buffer; });
        std::iter_swap(it,resources.end()-1);
        resources.pop_back();
        hot[k].reset();
        recency[k] = Recency::Cold;
    }
    bool clockActive() const { return allowClock && !clockFrozen; }
    void consider(const Read& read, uint32_t k) {
        if (!clockActive()) return;
        if ((!clock.empty() || !vacant.empty()) && k < h.recordCount-h.experts)
            ring.consider(read, k);
    }
    void retire() {
        // Always scan the ring so a completed candidate can release its slot.
        ring.retire([&](uint32_t k, MetalBuffer& buffer) {
            if (!clockActive() || hot[k] || (clock.empty() && vacant.empty())) return;
            if (vacant.empty() && recency[k] == Recency::Cold) {
                recency[k] = Recency::Seen;
                return;
            }
            // Never reserve a staging slot waiting for a leased destination.
            // That layer's own cold wave may need every slot in the ring.
            if (layers[k/h.experts]->readers) return;
            auto read = std::make_shared<Transfer>();
            read->fence = std::make_shared<Fence>();
            if (!vacant.empty()) {
                read->buffer = std::move(vacant.back());
                vacant.pop_back();
                clock.push_back(k);
            } else {
                auto victim = clockVictim(k/h.experts);
                if (!victim) return;
                read->buffer = hot[*victim]->buffer;
                evict(*victim);
                *victim = k;
                ++counters.evictions;
            }
            std::swap(read->buffer, buffer);
            read->bytes = h.recordStride;
            read->hot = true;
            read->publish();
            install(k,std::move(read));
            recency[k] = Recency::Admitted;
            ++counters.promotions;
        });
    }
    bool idle(uint32_t k) const {
        auto& read = hot[k];
        if (layers[k/h.experts]->readers || read.use_count() != 1) return false;
        std::lock_guard hold(read->fence->commit);
        return read->fence->complete();
    }
    uint32_t* clockVictim(uint32_t promoteLayer) {
        const size_t n = clock.size();
        if (!n) return nullptr;
        const size_t targetLayers = layers.size() > 1 ? layers.size()-1 : 1;
        const size_t guard = targetLayers/2;
        auto imminent = [&](uint32_t k) {
            const uint32_t vl = k/h.experts;
            if (!guard || promoteLayer >= targetLayers || vl >= targetLayers) return false;
            const size_t dist = (vl+targetLayers-promoteLayer)%targetLayers;
            return dist >= 1 && dist <= guard;
        };
        // A split command buffer can still hold the next layer. Prefer the
        // far half of the cycle and only spend a second chance on an eligible slot.
        for (int pass = 0; pass < (guard ? 2 : 1); ++pass) {
            for (size_t i = 0; i < 2*n; ++i) {
                if (hand >= n) hand = 0;
                auto& k = clock[hand++];
                if (pass == 0 && imminent(k)) continue;
                if (!idle(k)) continue;
                if (recency[k] == Recency::Referenced) {
                    recency[k] = Recency::Admitted;
                    continue;
                }
                return &k;
            }
        }
        return nullptr;
    }
    void recordHit(uint32_t k) {
        if (hot[k]) {
            ++counters.pinnedHits;
            if (clockActive() && (recency[k] == Recency::Admitted || recency[k] == Recency::Referenced)) {
                recency[k] = Recency::Referenced;
                ++counters.dynamicHits;
            }
        }
    }
    Read hit(uint32_t k) {
        recordHit(k);
        return hot[k];
    }

    uint32_t key(uint32_t layer, uint32_t expert) const {
        (void)files.expertOffset(layer, expert);
        return layer*h.experts+expert;
    }
    Read joinable(uint32_t key) {
        auto read = active[key].lock();
        if (!read || !read->failed()) return read;
        active[key].reset();
        counters.discarded += speculative.erase(key);
        return {};
    }
    void issueRing(uint32_t key, const Read& read, bool prediction) {
        auto off = h.headerBytes+uint64_t(key)*h.recordStride;
        workers.submit([this, read, off](int fd) { readExpert(fd, read, off, meter); },
                       prediction ? read.get() : nullptr);
        active[key] = read;
        if (!prediction) consider(read, key);
        ++counters.reads;
    }
    // A warm-up has no entry in active. Only a successfully completed task
    // hands the transfer to the pool, with no lingering worker reference.
    std::future<Read> warm(uint32_t key) {
        auto off = h.headerBytes+uint64_t(key)*h.recordStride;
        auto buffer = metal.resident(h.recordStride);
        auto job = std::make_shared<std::packaged_task<Read(int)>>([buffer, off](int fd) {
            preadAll(fd, buffer.contents(), buffer.size(), off);
            auto read = std::make_shared<Transfer>();
            read->buffer = buffer;
            read->bytes = buffer.size();
            read->hot = true;
            read->fence = std::make_shared<Fence>();
            read->publish();
            return read;
        });
        auto result = job->get_future();
        workers.submit([job](int fd) { (*job)(fd); });
        ++counters.reads;
        return result;
    }
    void discard() {
        for (auto& [key, r] : speculative) {
            r->cancelled = true;
            active[key].reset();
            ++counters.discarded;
        }
        speculative.clear();
    }
    PoolBudget budget() const {
        uint64_t free = options.ramCapBytes;
        // Standalone I/O callers reserve the full file until a loader owns
        // the slabs. A live loader already accounts for its packed row cache.
        auto live = files.liveCoreBytes();
        auto core = files.header(Role::Core).fileBytes;
        if (live) core = std::min(live,core);
        auto extra = subtract(live,core);
        for (auto cost : {core, h.headerBytes, uint64_t(table.size()),
                          files.header(Role::Ple).headerBytes, options.otherBytes, options.extraBytes, options.tileBytes,
                          std::max(extra, options.slabSlack), options.guardBytes,
                          uint64_t(options.slots)*h.recordStride})
            free = subtract(free, cost);
        const auto decode = std::min(h.recordCount, free/h.recordStride);
        const auto tileSlots = options.tileBytes/h.recordStride + (options.tileBytes%h.recordStride != 0);
        return {decode, subtract(decode, tileSlots)};
    }
    void resize(Phase phase, std::size_t maximum, const std::function<bool()>& interrupt);
};

ExpertStreamer::ExpertStreamer(const ModelFiles& f, const MetalContext& m, IoOptions opt)
    : impl_(std::make_unique<Impl>(f, m, opt)) {}
ExpertStreamer::~ExpertStreamer() = default;
ReadTicket ExpertStreamer::tryPinned(uint32_t layer, uint32_t expert) {
    auto& p = *impl_;
    std::lock_guard lock(p.lock);
    p.retire();
    return ReadTicket(p.hit(p.key(layer,expert)));
}
ReadTicket ExpertStreamer::request(uint32_t layer, uint32_t expert) {
    auto& p = *impl_;
    const auto key = p.key(layer, expert);
    for (;;) {
        std::unique_lock lock(p.lock);
        auto epoch = p.ring.released->load();
        p.retire();
        if (auto hot = p.hit(key)) return ReadTicket(std::move(hot));
        if (auto active = p.joinable(key)) {
            ++p.counters.joined;
            ReadTicket ticket(active);
            if (p.speculative.erase(key)) {
                p.consider(active, key);
                p.workers.promote(active.get());
                ++p.counters.useful;
                p.counters.onTime += ticket.ready();
            }
            return ticket;
        }
        if (auto slot = p.ring.acquire()) {
            try {
                p.issueRing(key, slot, false);
            } catch (...) {
                // A rejected demand job has no worker to signal its event.
                // Publish the same failed ticket as a failed pread.
                slot->publish(std::current_exception());
            }
            return ReadTicket(std::move(slot));
        }
        p.discard();
        lock.unlock();
        p.ring.released->wait(epoch);
    }
}

std::size_t ExpertStreamer::prefetchNext(uint32_t layer, std::span<const uint32_t> prediction) {
    auto& p = *impl_;
    std::lock_guard lock(p.lock);
    if (!p.allowPrediction || layer >= p.h.recordCount/p.h.experts-2) return 0;
    p.retire();
    if (!p.speculative.empty() && p.speculative.begin()->first/p.h.experts != layer+1) p.discard();
    std::size_t issued = 0;
    const auto cap = std::min({8u, std::max(4u, p.options.ioSplit*2), p.options.slots-1});
    for (auto expert : prediction) {
        if (p.speculative.size() >= cap) break;
        auto key = p.key(layer+1, expert);
        if (p.hot[key] || p.joinable(key)) continue;
        auto read = p.ring.acquire();
        if (!read) break;
        p.issueRing(key, read, true);
        p.speculative.emplace(key, read);
        ++p.counters.speculative;
        ++issued;
    }
    return issued;
}
std::size_t ExpertStreamer::predictNext(uint32_t layer, std::span<const float> mixed,
                                        const ResidentCoreLoader& core) {
    const auto& h = impl_->h;
    if (layer >= h.recordCount/h.experts-2) return 0;
    check(mixed.size() == h.hidden && core.files_.header(Role::Core).generation == h.generation,
          "forecast input or core mismatch");
    const auto key = "model.language_model.layers."+std::to_string(layer+1)+".mlp.gate.weight";
    auto codec = core.files_.find(key).codec();
    std::vector<float> scores(h.experts);
    for (const auto& s : core.tensor(key)) {
        auto data = static_cast<const std::byte*>(s.buffer.contents())+s.offset;
        auto width = codec == Codec::BF16 ? 2u : 4u;
        for (std::size_t i = 0; i < s.length/width; ++i) {
            float w = codec == Codec::BF16
                ? std::bit_cast<float>(uint32_t(reinterpret_cast<const uint16_t*>(data)[i]) << 16)
                : reinterpret_cast<const float*>(data)[i];
            scores[s.firstRow+i/h.hidden] += w*mixed[i%h.hidden];
        }
    }
    for (float x : scores) check(std::isfinite(x), "nonfinite forecast");
    std::vector<uint32_t> order(h.experts);
    std::iota(order.begin(), order.end(), 0);
    // Softmax preserves logit order. Resolve ties by expert ID.
    std::partial_sort(order.begin(), order.begin()+h.topK, order.end(), [&](auto a, auto b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    return prefetchNext(layer, std::span<const uint32_t>(order).first(h.topK));
}
void ExpertStreamer::discardPrefetch() {
    std::lock_guard lock(impl_->lock);
    impl_->discard();
}
PoolBudget ExpertStreamer::budget() const {
    std::lock_guard lock(impl_->lock);
    return impl_->budget();
}
void ExpertStreamer::setRanking(std::span<const HotExpert> ranks) {
    auto& p=*impl_;
    std::lock_guard lock(p.lock);
    check(!p.capacity() && ranks.size()==p.h.recordCount,"invalid hot ranking size or live pool");
    std::vector<uint32_t> order;
    std::vector<bool> seen(ranks.size());
    for (auto r:ranks) {
        auto k=p.key(r.layer,r.expert);
        check(!seen[k],"duplicate hot ranking key");
        seen[k]=true;
        order.push_back(k);
    }
    p.order=std::move(order);
    p.prioritizeDraft();
}
void ExpertStreamer::setPendingBytes(uint64_t bytes) {
    std::lock_guard lock(impl_->lock);
    impl_->options.pendingBytes = bytes;
}
void ExpertStreamer::setExtraBytes(uint64_t bytes) {
    std::lock_guard lock(impl_->lock);
    impl_->options.extraBytes = bytes;
}
void ExpertStreamer::setClockFrozen(bool frozen) {
    std::lock_guard lock(impl_->lock);
    if (impl_->clockFrozen && !frozen) impl_->retire();
    impl_->clockFrozen = frozen;
}
bool ExpertStreamer::clockFrozen() const {
    std::lock_guard lock(impl_->lock);
    return impl_->clockFrozen;
}
unsigned ExpertStreamer::slotCount() const { return impl_->options.slots; }
void ExpertStreamer::setSharedExpert(uint32_t layer, View gate, View up, View down) {
    auto& p = *impl_;
    auto address = [](const View& view, std::size_t need) {
        auto base = view.buffer.gpuAddress();
        check(base && view.bytes >= need && view.offset%16 == 0 && view.offset <= view.buffer.size() &&
              view.bytes <= view.buffer.size()-view.offset, "invalid shared expert matrix");
        return base+view.offset;
    };
    HotExpertSlot slot{address(gate,p.gateBytes),address(up,p.gateBytes),
                      address(down,p.h.hidden*rowBytes(p.h.codec,p.h.intermediate)),0,p.h.experts,0};
    std::lock_guard lock(p.lock);
    auto& l = *p.layers.at(layer);
    auto& entry = l.table.data<HotExpertSlot>()[p.h.experts];
    if (entry.gate == slot.gate && entry.up == slot.up && entry.down == slot.down) return;
    check(!l.readers, "hot layer in use during shared binding");
    // These matrices may straddle core slabs. Retain each distinct slab.
    auto& r = l.resources;
    r.erase(r.begin(),r.begin()+l.shared);
    l.shared = 0;
    for (auto* b : {&gate.buffer,&up.buffer,&down.buffer}) {
        auto end = r.begin()+l.shared;
        if (std::none_of(r.begin(),end,[&](const auto& other) { return b->native() == other.native(); })) {
            r.insert(end,*b);
            ++l.shared;
        }
    }
    entry = slot;
}
HotLayerSnapshot ExpertStreamer::snapshotLayer(uint32_t layer) {
    auto& p = *impl_;
    std::lock_guard lock(p.lock);
    const auto& l = p.layers.at(layer);
    p.retire();
    return {l->table,l->resources,l->resources.size() == p.h.experts+l->shared,
            l->resources.size() > l->shared,gpuLease(l)};
}
void ExpertStreamer::recordHotHits(uint32_t layer, std::span<const uint32_t> hotIds) {
    auto& p = *impl_;
    std::lock_guard lock(p.lock);
    for (auto id : hotIds) p.recordHit(p.key(layer,id));
}
std::vector<ReadTicket> ExpertStreamer::pinnedLayer(uint32_t layer) const {
    auto& p = *impl_;
    std::lock_guard lock(p.lock);
    p.retire();
    std::vector<ReadTicket> result;
    for (unsigned i = 0; i < p.h.experts; ++i) {
        const auto& hot = p.hot[p.key(layer,i)];
        if (!hot) return {};
        result.push_back(ReadTicket(hot));
    }
    if (p.clockActive()) for (unsigned i = 0; i < p.h.experts; ++i) {
        auto& state = p.recency[layer*p.h.experts+i];
        if (state == Impl::Recency::Admitted) state = Impl::Recency::Referenced;
    }
    return result;
}

std::size_t ExpertStreamer::hotCount() const {
    std::lock_guard lock(impl_->lock);
    return impl_->capacity();
}
IoStats ExpertStreamer::stats() const {
    std::lock_guard lock(impl_->lock);
    auto& meter=impl_->meter;
    std::lock_guard hold(meter.lock);
    auto copy=impl_->counters;
    copy.readBytes=meter.bytes;
    copy.busyNs=meter.ns+(meter.active ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-meter.start : 0);
    return copy;
}

std::size_t ExpertStreamer::resize(Phase phase, std::size_t maximum,
                                   const std::function<bool()>& interrupt) {
    auto& p = *impl_;
    std::lock_guard lock(p.lock);
    p.resize(phase, maximum, interrupt);
    return p.capacity();
}

void ExpertStreamer::Impl::resize(Phase phase, std::size_t maximum,
                                  const std::function<bool()>& interrupt) {
    // Settle completed reads under the old phase's admission policy.
    if (phase == Phase::Prefill || !allowClock) retire();
    struct Restore {
        Impl& p;
        bool prediction, clock;
        ~Restore() {
            // Inspect the actual prefix. A rejected shrink can leave the
            // previous target-only pool (and its caller-held entries) intact.
            if (p.options.pinDraft && !p.pinned.empty() && p.pinned.size() < p.h.experts &&
                p.pinned.front() >= p.h.recordCount-p.h.experts) {
                for (auto k : p.pinned) p.evict(k);
                p.pinned.clear();
            }
            p.allowPrediction = prediction;
            p.allowClock = clock;
        }
    } restore{*this, allowPrediction, allowClock};
    allowPrediction = false;
    allowClock = false;
    discard();
    const auto limits = budget();
    auto target = std::min(maximum, phase == Phase::Decode ? limits.decode : limits.prefill);
    const auto limit = static_cast<int64_t>(capacity()) + headroomSlots(options, h.recordStride);
    target = std::min<std::size_t>(target, std::max<int64_t>(0, limit));
    // If a draft layer cannot fit, use the budget for targets only.
    auto skip = options.pinDraft && target < h.experts ? h.experts : 0;
    size_t ranked = target;
    if (target >= 512 && !options.noCache) {
        const size_t draft = options.pinDraft ? h.experts : 0;
        ranked = draft+(target-draft)*7/10;
        if (target <= capacity()) ranked = std::max(ranked, std::min(target, pinned.size()));
    }
    auto keep = std::min(ranked, pinned.size());
    if (keep && pinned.front() != order[skip]) keep = 0;
    for (auto i = keep; i < pinned.size(); ++i)
        check(idle(pinned[i]), "hot slot in use at phase boundary");
    for (auto i = target-ranked; i < clock.size(); ++i)
        check(idle(clock[i]), "hot slot in use at phase boundary");
    for (auto i = keep; i < ranked; ++i)
        check(!layers[order[skip+i]/h.experts]->readers, "hot slot in use at phase boundary");
    vacant.resize(std::min<size_t>(vacant.size(), subtract(target-ranked, clock.size())));
    while (clock.size() > target-ranked) {
        evict(clock.back());
        clock.pop_back();
    }
    if (target == ranked) {
        hand = 0;
        std::fill(recency.begin(), recency.end(), Recency::Cold);
    }
    while (pinned.size() > keep) {
        evict(pinned.back());
        pinned.pop_back();
    }
    while (pinned.size() < ranked) {
        if (interrupt && interrupt()) break;
        auto next = order[skip+pinned.size()];
        if (hot[next]) {
            auto it = std::find(clock.begin(), clock.end(), next);
            *it = clock.back();
            clock.pop_back();
            recency[next] = Recency::Cold;
            pinned.push_back(next);
            continue;
        }
        const auto available = headroomSlots(options, h.recordStride);
        if (available <= 0) break;
        auto count = std::min<std::size_t>({ranked-pinned.size(), options.ioSplit, std::size_t(available)});
        for (size_t i = 1; i < count; ++i)
            if (hot[order[skip+pinned.size()+i]]) count = i;
        // Fixed storage makes recording an issued job nonthrowing. Drain all
        // remaining jobs on allocation, submission or pread failure.
        struct Batch {
            std::array<std::future<Read>, maxWorkers> jobs;
            ~Batch() {
                for (auto& job : jobs)
                    if (job.valid()) job.wait();
            }
        } batch;
        std::array<Read, maxWorkers> ready;
        for (std::size_t i = 0; i < count; ++i)
            batch.jobs[i] = warm(order[skip+pinned.size()+i]);
        for (std::size_t i = 0; i < count; ++i)
            ready[i] = batch.jobs[i].get();
        // Install only a complete batch. A staging ticket for the same
        // immutable key remains independent and valid through its last use.
        for (std::size_t i = 0; i < count; ++i) {
            auto k = order[skip+pinned.size()];
            install(k,std::move(ready[i]));
            pinned.push_back(k);
        }
    }
    while (pinned.size() == ranked && capacity() < target) {
        if (interrupt && interrupt()) break;
        const auto available = headroomSlots(options, h.recordStride);
        if (available <= 0) break;
        auto count = std::min<size_t>({target-capacity(), options.ioSplit, size_t(available)});
        for (size_t i = 0; i < count; ++i) vacant.push_back(metal.staging(h.recordStride));
    }
    restore.prediction = phase == Phase::Decode;
    restore.clock = phase == Phase::Decode;
}

const char* pleModeName(PleMode mode) {
    switch (mode) {
        case PleMode::Full: return "full";
        case PleMode::Zero: return "zero";
        case PleMode::CacheOnly: return "cache-only";
        case PleMode::TopFreqK: return "top-freq-k";
    }
    throw std::invalid_argument("invalid PLE mode");
}

namespace {
void zeroPleRow(std::byte* dst, Codec codec, uint32_t stride) {
    std::memset(dst, 0, stride);
    if (codec == Codec::PLE_Q4) std::fill(dst+16, dst+stride, std::byte{0x88});
}

struct PleCache {
    static constexpr unsigned ways = 64, sets = 4096/ways;
    std::array<std::array<uint32_t, ways>, sets> tags;
    std::array<unsigned, sets> next{};
    uint32_t stride;
    std::vector<std::byte> data;

    explicit PleCache(uint32_t stride) : stride(stride), data(sets*ways*stride) {
        for (auto& set : tags) set.fill(UINT32_MAX);
    }
    const std::byte* find(uint32_t row) const {
        const auto& set = tags[row%sets];
        auto it = std::find(set.begin(), set.end(), row);
        if (it == set.end()) return nullptr;
        return data.data()+((row%sets)*ways+(it-set.begin()))*stride;
    }
    void insert(uint32_t row, const std::byte* bytes) {
        if (find(row)) return;
        auto set = row%sets, way = next[set];
        next[set] = (way+1)%ways;
        tags[set][way] = row;
        std::memcpy(data.data()+(set*ways+way)*stride, bytes, stride);
    }
};
struct PleMiss {
    uint32_t row;
    std::byte* out;
};
struct PleBatch {
    std::vector<PleMiss> misses;
    std::vector<Read> pending;
    std::atomic<size_t> remaining;
    std::atomic<uint64_t> bytes{0};
    std::mutex errorLock;
    std::exception_ptr error;

    PleBatch(std::vector<PleMiss> misses, std::vector<Read> pending, size_t shards)
        : misses(std::move(misses)), pending(std::move(pending)), remaining(shards) {}

    void recordError(std::exception_ptr e) {
        std::lock_guard hold(errorLock);
        if (!error && e) error = std::move(e);
    }
};
} // namespace

struct PleStreamer::Impl {
    ModelFiles files;
    Header h;
    uint32_t eos, slots;
    const unsigned split;
    const PleMode mode;
    const uint32_t topK;
    const bool noCache;
    bool residentOnly = false;
    std::unordered_map<uint32_t, uint32_t> residentIndex;
    std::vector<std::byte> residentData;
    std::array<uint64_t, 3> multipliers;
    PleRows sizes, offsets;
    std::mutex ringLock, cacheLock;
    Ring ring;
    std::unique_ptr<PleCache> cache;
    PleStats stats{};
    Workers workers;

    Impl(const ModelFiles& files, const MetalContext& metal, unsigned split, unsigned count, bool noCache,
         PleMode mode, uint32_t topK)
        : files(files), h(files.header(Role::Ple)), eos(h.vocab == 512 ? 510 : 248044), slots(count),
          split(split), mode(mode), topK(topK), noCache(noCache),
          ring(metal, count, 16*h.recordStride, true),
          cache(noCache ? nullptr : std::make_unique<PleCache>(h.recordStride)),
          workers(files, Role::Ple, split, noCache) {
        check(mode != PleMode::TopFreqK || topK > 0, "PLE top-k must be positive");
        Fd fd(files.openReader(Role::Core));
        auto load = [&](auto& arr, std::string suffix) {
            auto& entry = files.find("model.language_model.layers.1.ple.ple_embedding."+suffix);
            check(entry.length == sizeof arr, "hash constant size");
            preadAll(fd.value, arr.data(), entry.length, entry.offset);
        };
        load(multipliers, "layer_multipliers");
        load(sizes, "ngram_heads_vocab_sizes");
        load(offsets, "ngram_heads_offsets");
        for (auto m : multipliers) check(m && m <= INT64_MAX/h.vocab, "invalid hash multiplier");
        uint64_t end = 0;
        for (unsigned i = 0; i < 16; ++i) {
            check(sizes[i] && offsets[i] == end && sizes[i] <= h.recordCount-end, "invalid hash range");
            end += sizes[i];
        }
        check(end == (h.vocab == 512 ? 4806 : 160003086), "invalid PLE extent");
    }

    void fetchShard(int fd, PleBatch& batch, size_t begin, size_t end) {
        uint64_t bytes = 0;
        const auto stride = h.recordStride;
        try {
            for (size_t i = begin; i < end; ++i) {
                auto [row, out] = batch.misses[i];
                auto offset = h.headerBytes+uint64_t(row)*stride;
                if (!cache) {
                    std::array<std::byte, 256> window;
                    auto length = std::min<uint64_t>(window.size(), h.fileBytes-(offset & ~127ull));
                    preadAll(fd, window.data(), length, offset & ~127ull);
                    std::memcpy(out, window.data()+(offset&127), stride);
                    bytes += length;
                } else if (i > begin && row == batch.misses[i-1].row) {
                    std::memcpy(out, batch.misses[i-1].out, stride);
                } else {
                    preadAll(fd, out, stride, offset);
                    bytes += stride;
                }
            }
        } catch (...) {
            batch.recordError(std::current_exception());
        }
        batch.bytes.fetch_add(bytes, std::memory_order_relaxed);
        if (batch.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) finishBatch(batch);
    }

    void finishBatch(PleBatch& batch) {
        // The final decrement acquires every shard's writes, including any submit error.
        const auto error = batch.error;
        const auto bytes = batch.bytes.load(std::memory_order_relaxed);
        {
            std::lock_guard hold(cacheLock);
            stats.diskBytes += bytes;
            if (cache && !error) {
                for (size_t i = 0; i < batch.misses.size(); ++i) {
                    auto [row, out] = batch.misses[i];
                    if (!i || row != batch.misses[i-1].row) cache->insert(row, out);
                }
            }
        }
        for (const auto& read : batch.pending) read->publish(error);
    }
};

PleStreamer::PleStreamer(const ModelFiles& f, const MetalContext& m, unsigned split, unsigned slots, bool noCache,
                         PleMode mode, uint32_t topK)
    : impl_(std::make_unique<Impl>(f, m, split, slots, noCache, mode, topK)) {}
unsigned PleStreamer::slotCount() const { return impl_->slots; }
PleStreamer::~PleStreamer() = default;
PleMode PleStreamer::mode() const { return impl_->mode; }
uint32_t PleStreamer::topK() const { return impl_->topK; }
uint64_t PleStreamer::residentBytes() const {
    std::lock_guard hold(impl_->cacheLock);
    return impl_->residentData.size();
}

void PleStreamer::prewarm(std::span<const uint32_t> rowIds, bool residentOnly) {
    auto& p = *impl_;
    const auto stride = p.h.recordStride;
    std::unordered_map<uint32_t, uint32_t> index;
    for (auto row : rowIds)
        if (row < p.h.recordCount) index.try_emplace(row, uint32_t(index.size()));
    std::vector<std::byte> data(index.size()*stride);
    if (!index.empty()) {
        auto fd = openStreamReader(p.files, Role::Ple, p.noCache);
        // Slots follow first occurrence, preserving read order even for sorted preload lists.
        size_t next = 0;
        for (auto row : rowIds) {
            if (row >= p.h.recordCount || index.at(row) != next) continue;
            preadAll(fd.value, data.data()+next*stride, stride, p.h.headerBytes+uint64_t(row)*stride);
            ++next;
        }
    }
    std::lock_guard hold(p.cacheLock);
    p.residentIndex = std::move(index);
    p.residentData = std::move(data);
    p.residentOnly = residentOnly;
    if (p.cache && p.residentIndex.size() <= PleCache::sets*PleCache::ways)
        for (auto [row, slot] : p.residentIndex)
            p.cache->insert(row, p.residentData.data()+size_t(slot)*stride);
}

void PleStreamer::recordBypass(uint64_t rows) {
    std::lock_guard hold(impl_->cacheLock);
    impl_->stats.bypassed += rows;
}

PleRows PleStreamer::rows(uint32_t token, uint32_t previous, uint32_t older) const {
    const auto& p = *impl_;
    check(std::max({token, previous, older}) < p.h.vocab, "token outside vocabulary");
    if (previous == p.eos) older = p.eos;
    auto b = (token*p.multipliers[0]) ^ (previous*p.multipliers[1]);
    auto g = b ^ (older*p.multipliers[2]);
    PleRows result{};
    for (unsigned i = 0; i < 16; ++i)
        result[i] = p.offsets[i]+(i < 8 ? b : g)%p.sizes[i];
    return result;
}
ReadTicket PleStreamer::tokenEntry(uint32_t token, uint32_t previous, uint32_t older) {
    auto ids = rows(token, previous, older);
    ReadTicket ticket;
    lookup({&ids, 1}, {&ticket, 1}, {&token, 1});
    return ticket;
}
ReadTicket PleStreamer::gather(const PleRows& rows) {
    ReadTicket ticket;
    lookup({&rows, 1}, {&ticket, 1});
    return ticket;
}
PleStats PleStreamer::pleStats() const {
    std::lock_guard hold(impl_->cacheLock);
    return impl_->stats;
}
void PleStreamer::lookup(std::span<const PleRows> rows, std::span<ReadTicket> out,
                         std::span<const uint32_t> tokens) {
    auto& p = *impl_;
    check(rows.size() == out.size() && rows.size() <= p.slots, "PLE batch exceeds slot count");
    check(tokens.empty() || tokens.size() == rows.size(), "PLE token count mismatch");
    for (const auto& ids : rows)
        for (auto row : ids) check(row < p.h.recordCount, "PLE row out of range");
    std::fill(out.begin(), out.end(), ReadTicket{});
    {
        std::lock_guard hold(p.ringLock);
        for (auto& t : out) {
            for (;;) {
                auto epoch = p.ring.released->load();
                if (auto read = p.ring.acquire()) {
                    t = ReadTicket(std::move(read));
                    break;
                }
                p.ring.released->wait(epoch);
            }
        }
    }
    const auto stride = p.h.recordStride;
    if (p.mode == PleMode::Zero) {
        for (auto& ticket : out) {
            auto& read = ticket.transfer_;
            auto dst = static_cast<std::byte*>(read->buffer.contents())+read->offset;
            for (unsigned j = 0; j < 16; ++j) zeroPleRow(dst+j*stride, p.h.codec, stride);
            read->publish();
        }
        recordBypass(rows.size()*16);
        return;
    }
    std::vector<PleMiss> misses;
    std::vector<Read> pending;
    // Select the fast path under the same lock that publishes prewarmed rows.
    std::unique_lock hold(p.cacheLock);
    if (p.mode == PleMode::Full && p.residentIndex.empty() && !p.residentOnly) {
        for (size_t i = 0; i < rows.size(); ++i) {
            auto& read = out[i].transfer_;
            auto dst = static_cast<std::byte*>(read->buffer.contents())+read->offset;
            auto before = misses.size();
            for (uint32_t row : rows[i]) {
                auto hit = p.cache ? p.cache->find(row) : nullptr;
                if (hit) std::memcpy(dst, hit, p.h.recordStride);
                else {
                    if (misses.empty()) {
                        misses.reserve(rows.size()*16);
                        pending.reserve(rows.size());
                    }
                    misses.push_back({row, dst});
                }
                dst += p.h.recordStride;
            }
            if (before == misses.size()) read->publish();
            else pending.push_back(read);
        }
        p.stats.hits += rows.size()*16-misses.size();
        p.stats.misses += misses.size();
    } else {
        uint64_t hits = 0, bypassed = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            auto& read = out[i].transfer_;
            auto dst = static_cast<std::byte*>(read->buffer.contents())+read->offset;
            const bool allowed = p.mode != PleMode::TopFreqK || tokens.empty() || tokens[i] < p.topK;
            const auto before = misses.size();
            for (uint32_t row : rows[i]) {
                const std::byte* hit = nullptr;
                if (allowed) {
                    auto it = p.residentIndex.find(row);
                    if (it != p.residentIndex.end()) hit = p.residentData.data()+size_t(it->second)*stride;
                    else if (p.cache) hit = p.cache->find(row);
                }
                if (hit) {
                    std::memcpy(dst, hit, stride);
                    ++hits;
                } else if (!allowed || p.mode == PleMode::CacheOnly || p.residentOnly) {
                    zeroPleRow(dst, p.h.codec, stride);
                    ++bypassed;
                } else {
                    if (misses.empty()) {
                        misses.reserve(rows.size()*16);
                        pending.reserve(rows.size());
                    }
                    misses.push_back({row, dst});
                }
                dst += stride;
            }
            if (before == misses.size()) read->publish();
            else pending.push_back(read);
        }
        p.stats.hits += hits;
        p.stats.misses += misses.size();
        p.stats.bypassed += bypassed;
    }
    hold.unlock();
    if (misses.empty()) return;
    // Split cached reads by distinct row so duplicates never cross a shard boundary.
    std::vector<size_t> groupStarts;
    size_t total = misses.size();
    if (p.cache) {
        std::sort(misses.begin(), misses.end(), [](auto a, auto b) { return a.row < b.row; });
        groupStarts.reserve(misses.size()+1);
        for (size_t i = 0; i < misses.size(); ++i)
            if (!i || misses[i].row != misses[i-1].row) groupStarts.push_back(i);
        groupStarts.push_back(misses.size());
        total = groupStarts.size()-1;
    }
    const size_t shards = (p.split <= 1 || total < 8) ? 1 : std::min<size_t>(p.split, total/4);
    auto boundary = [&](size_t s) {
        const size_t i = s*total/shards;
        return p.cache ? groupStarts[i] : i;
    };
    auto batch = std::make_shared<PleBatch>(std::move(misses), std::move(pending), shards);
    size_t submitted = 0;
    try {
        for (; submitted < shards; ++submitted) {
            const size_t begin = boundary(submitted), end = boundary(submitted+1);
            p.workers.submit([&p, batch, begin, end](int fd) { p.fetchShard(fd, *batch, begin, end); });
        }
    } catch (...) {
        batch->recordError(std::current_exception());
        // Submitted jobs still own their output slots and must finish before publication.
        const size_t unsubmitted = shards-submitted;
        if (batch->remaining.fetch_sub(unsubmitted, std::memory_order_acq_rel) == unsubmitted)
            p.finishBatch(*batch);
    }
}
} // namespace q4ios
