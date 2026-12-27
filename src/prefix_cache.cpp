#include "q4ios/prefix_cache.h"
#include "q4ios/model.h"
#include "posix_io.h"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <sys/stat.h>
#include <utility>

namespace q4ios {
namespace {
namespace fs=std::filesystem;
using detail::check;
using detail::Fd;
using detail::preadAll;
using IO=PrefixSnapshotIO;
constexpr uint32_t draftFlag=1, narrowFlag=2, logitsFlag=4;
constexpr uint64_t alignment=4096;

struct Sha256 {
    CC_SHA256_CTX ctx;
    Sha256() { CC_SHA256_Init(&ctx); }
    void add(const void* ptr,size_t size) {
        auto data=static_cast<const uint8_t*>(ptr);
        while (size) {
            auto chunk=std::min<size_t>(size,1u<<30);
            CC_SHA256_Update(&ctx,data,CC_LONG(chunk));
            size-=chunk;
            data+=chunk;
        }
    }
    void domain(std::string_view tag) { add(tag.data(),tag.size()); }
    void field(const auto& value) { add(&value,sizeof(value)); }
    PrefixDigest finish() {
        PrefixDigest result;
        CC_SHA256_Final(result.data(),&ctx);
        return result;
    }
};

PrefixDigest prefixDigest(const IO::Metadata& m) {
    Sha256 sha;
    sha.domain("Q4PFX_TOKENS_V1");
    sha.field(uint32_t(m.tokens.size()));
    sha.add(m.tokens.data(),m.tokens.size_bytes());
    sha.field(uint32_t(m.visuals.size()));
    sha.add(m.visuals.data(),m.visuals.size_bytes());
    return sha.finish();
}

PrefixDigest headerDigest(PrefixFileHeader h) {
    Sha256 sha;
    h.headerSha256={};
    sha.field(h);
    return sha.finish();
}

// Derive the complete wire layout from trusted model dimensions and bounded
// counts. There are no alignment gaps inside a tensor, even for narrow KV.
PrefixFileHeader layout(const PrefixModelIdentity& id, size_t n, size_t images,
                        bool draft, bool logits) {
    check(n && n<=maxContextCapacity && images<=n,"invalid prefix counts");
    PrefixFileHeader h{};
    h.magic={'Q','4','P','F','X','0','1',0};
    h.version=1;
    h.endian=endianMarker;
    h.flags=(draft ? draftFlag : 0) | (id.narrow ? narrowFlag : 0) | (logits ? logitsFlag : 0);
    h.generation=id.generation;
    h.coreFileSha=id.coreFileSha;
    h.routedFileSha=id.routedFileSha;
    h.pleFileSha=id.pleFileSha;
    h.modelKeySha=id.modelKeySha;
    const auto& d=id.dims;
    h.h=d.h;
    h.intermediate=d.intermediate;
    h.layers=d.layers;
    h.experts=d.experts;
    h.vocab=d.vocab;
    h.eos=d.eos;
    h.budget=d.budget;
    h.tokenCount=uint32_t(n);
    h.visualCount=uint32_t(images);
    const uint64_t elem=id.narrow ? 2 : 4, dim=d.indexDim(), qsa=d.layers/4;
    const uint64_t gdn=4*d.wide()*elem+32*dim*dim*4;
    const uint64_t ple=9*d.wide()*elem+16, tail=3*(dim+d.rotary())*4;
    auto kv=[&](size_t rows) { return (4*rows*d.head()+rows/4*dim)*elem; };
    uint64_t offset=sizeof(h);
    auto section=[&](uint64_t& start,uint64_t& length,uint64_t size) {
        start=detail::up(offset,alignment);
        length=size;
        offset=start+size;
    };
    section(h.metaOffset,h.metaBytes,n*4+images*sizeof(PrefixVisualRecord));
    section(h.targetRecurrentOffset,h.targetRecurrentBytes,(d.layers-qsa)*gdn+ple+qsa*tail);
    section(h.targetKvOffset,h.targetKvBytes,qsa*kv(n));
    section(h.lastStateOffset,h.lastStateBytes,4*d.wide());
    section(h.logitsOffset,h.logitsBytes,logits ? 4*d.vocab : 0);
    section(h.draftRecurrentOffset,h.draftRecurrentBytes,draft ? tail : 0);
    section(h.draftKvOffset,h.draftKvBytes,draft ? kv(n-1) : 0);
    h.totalFileBytes=offset;
    return h;
}

void validateMeta(const IO::Metadata& m, Dimensions d) {
    check(std::all_of(m.tokens.begin(),m.tokens.end(),[&](uint32_t t){return t<d.vocab;}) &&
          m.winner<d.vocab && m.history[1]==m.tokens.back() &&
          m.history[0]==(m.tokens.size()>1 ? m.tokens[m.tokens.size()-2] : d.eos),"invalid prefix IDs");
    size_t end=0, delta=0;
    Position last{};
    for (const auto& v:m.visuals) {
        check(!v.pad && v.t && v.h && v.w && v.tokenOffset>=end && v.tokenOffset<m.tokens.size() &&
              uint64_t(v.h)*v.w<=(m.tokens.size()-v.tokenOffset)/v.t,"invalid prefix visual");
        const auto start=uint32_t(v.tokenOffset-delta);
        last={start+v.t-1,start+v.h-1,start+v.w-1};
        const size_t count=size_t(v.t)*v.h*v.w;
        end=v.tokenOffset+count;
        delta+=count-std::max({v.t,v.h,v.w});
    }
    if (end<m.tokens.size()) {
        auto p=uint32_t(m.tokens.size()-delta-1);
        last={p,p,p};
    }
    check(m.ropeDelta==-int32_t(delta) && last.t==m.lastPosition.t && last.h==m.lastPosition.h &&
          last.w==m.lastPosition.w,"invalid prefix positions");
}

struct Index {
    PrefixFileHeader header;
    std::vector<uint32_t> tokens;
    std::vector<PrefixVisualRecord> visuals;

    IO::Metadata metadata() const {
        const auto& h=header;
        return {tokens,visuals,h.ropeDelta,{h.lastPosT,h.lastPosH,h.lastPosW},{h.history0,h.history1},
                h.winner,bool(h.flags&draftFlag),bool(h.flags&logitsFlag)};
    }
};

Fd openSnapshot(const fs::path& path) {
    return Fd(::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK));
}

Index readIndex(int fd,const PrefixModelIdentity& id) {
    struct stat st{};
    check(fd>=0 && !::fstat(fd,&st) && S_ISREG(st.st_mode),"invalid prefix file");
    Index index;
    auto& h=index.header;
    preadAll(fd,&h,sizeof(h),0);
    check(h.headerSha256==headerDigest(h) && h.totalFileBytes==uint64_t(st.st_size),"bad prefix header");
    // Compare every fixed byte, including flags, model identity, section
    // sizes, offsets and reserved bytes. Only the per-prompt fields vary.
    auto expected=layout(id,h.tokenCount,h.visualCount,h.flags&draftFlag,h.flags&logitsFlag);
    expected.ropeDelta=h.ropeDelta;
    expected.lastPosT=h.lastPosT;
    expected.lastPosH=h.lastPosH;
    expected.lastPosW=h.lastPosW;
    expected.history0=h.history0;
    expected.history1=h.history1;
    expected.winner=h.winner;
    expected.tokenPrefixSha=h.tokenPrefixSha;
    expected.headerSha256=h.headerSha256;
    expected.payloadSha256=h.payloadSha256;
    check(!std::memcmp(&h,&expected,sizeof(h)),"prefix identity or layout mismatch");
    index.tokens.resize(h.tokenCount);
    index.visuals.resize(h.visualCount);
    auto m=index.metadata();
    preadAll(fd,index.tokens.data(),m.tokens.size_bytes(),h.metaOffset);
    preadAll(fd,index.visuals.data(),m.visuals.size_bytes(),h.metaOffset+m.tokens.size_bytes());
    check(prefixDigest(m)==h.tokenPrefixSha,"bad prefix metadata");
    validateMeta(m,id.dims);
    return index;
}

void pwriteAll(int fd,const void* src,size_t size,uint64_t offset) {
    check(offset<=INT64_MAX && size<=INT64_MAX-offset,"invalid pwrite range");
    auto data=static_cast<const uint8_t*>(src);
    while (size) {
        auto n=::pwrite(fd,data,std::min<size_t>(size,1u<<30),off_t(offset));
        if (n<0 && errno==EINTR) continue;
        check(n>0,"prefix write failed");
        size-=n;
        offset+=n;
        data+=n;
    }
}

// Metadata has already been read on load. Hash it once into the payload
// digest, then walk the same sequence of sections for both directions.
template<class Byte>
PrefixDigest transfer(int fd,const PrefixFileHeader& h,const IO::Metadata& m,const IO::Buffers<Byte>& buffers) {
    constexpr bool saving=std::is_const_v<Byte>;
    Sha256 sha;
    uint64_t offset=sizeof(h);
    auto padTo=[&](uint64_t next) {
        check(next>=offset && next-offset<alignment,"invalid prefix alignment");
        std::array<uint8_t,alignment> slack{};
        size_t n=next-offset;
        if constexpr (saving) pwriteAll(fd,slack.data(),n,offset);
        else {
            preadAll(fd,slack.data(),n,offset);
            check(std::all_of(slack.begin(),slack.begin()+n,[](auto b){return !b;}),"dirty alignment gap");
        }
        if (offset>=h.metaOffset) sha.add(slack.data(),n);
        offset=next;
    };
    padTo(h.metaOffset);
    auto metadata=[&](auto slice) {
        if constexpr (saving) pwriteAll(fd,slice.data(),slice.size_bytes(),offset);
        sha.add(slice.data(),slice.size_bytes());
        offset+=slice.size_bytes();
    };
    metadata(m.tokens);
    metadata(m.visuals);
    using Pointer=typename IO::Buffers<Byte>::Pointer;
    auto section=[&](uint64_t start,uint64_t bytes,const auto& slices) {
        padTo(start);
        auto visit=[&](Pointer data,size_t n) {
            check(n<=start+bytes-offset,"oversized prefix slice");
            if constexpr (saving) pwriteAll(fd,data,n,offset);
            else preadAll(fd,data,n,offset);
            sha.add(data,n);
            offset+=n;
        };
        if constexpr (requires { slices.size_bytes(); })
            visit(slices.data(),slices.size_bytes());
        else if (slices) slices(visit);
        check(offset==start+bytes,"incomplete prefix section");
    };
    section(h.targetRecurrentOffset,h.targetRecurrentBytes,buffers.targetRecurrent);
    section(h.targetKvOffset,h.targetKvBytes,buffers.targetKv);
    section(h.lastStateOffset,h.lastStateBytes,buffers.last);
    section(h.logitsOffset,h.logitsBytes,buffers.logits);
    section(h.draftRecurrentOffset,h.draftRecurrentBytes,buffers.draftRecurrent);
    section(h.draftKvOffset,h.draftKvBytes,buffers.draftKv);
    check(offset==h.totalFileBytes,"incorrect prefix size");
    return sha.finish();
}

struct TempFile {
    fs::path path;
    Fd fd;
    explicit TempFile(const fs::path& dir) {
        static std::atomic<uint64_t> counter{0};
        do {
            path=dir/(".tmp-"+std::to_string(::getpid())+"-"+std::to_string(counter++)+".q4pfx");
            fd.value=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
        } while (fd.value<0 && errno==EEXIST);
        check(fd.value>=0,"cannot create temporary prefix file");
    }
    ~TempFile() { if (!path.empty()) ::unlink(path.c_str()); }
    void commit(const fs::path& destination,int dirFd) {
        check(!::fsync(fd.value),"prefix fsync failed");
        check(!::close(std::exchange(fd.value,-1)),"prefix close failed");
        check(!::rename(path.c_str(),destination.c_str()),"prefix rename failed");
        path.clear();
        check(!::fsync(dirFd),"prefix directory fsync failed");
    }
};

std::string hex(const PrefixDigest& sha, size_t digits) {
    constexpr char chars[]="0123456789abcdef";
    std::string result;
    for (size_t i=0;i<digits/2;++i) {
        result+=chars[sha[i]>>4];
        result+=chars[sha[i]&15];
    }
    return result;
}
} // namespace

PrefixModelIdentity::PrefixModelIdentity(const ModelFiles& files,Dimensions d,bool isNarrow,
                                         const PrefixRuntimeConfig& runtime)
    : dims(d),narrow(isNarrow) {
    const auto& core=files.header(Role::Core);
    generation=core.generation;
    revision=core.revision;
    configSha=core.configSha;
    indexSha=core.indexSha;
    coreFileSha=core.fileSha;
    routedFileSha=files.header(Role::Routed).fileSha;
    pleFileSha=files.header(Role::Ple).fileSha;
    Sha256 sha;
    sha.domain("Q4PFX_MODEL_V1");
    sha.field(generation);
    sha.field(revision);
    sha.field(configSha);
    sha.field(indexSha);
    sha.field(coreFileSha);
    sha.field(routedFileSha);
    sha.field(pleFileSha);
    for (auto x:{d.h,d.intermediate,d.layers,d.experts,d.vocab,d.eos,d.budget}) sha.field(x);
    sha.field(uint8_t(narrow));
    // Leave the original V1 byte stream intact for lossless settings.
    const auto& route=runtime.moeRoute;
    if (!route.isBaseline() || runtime.pleMode!=PleMode::Full || runtime.pleResidentOnly) {
        sha.domain("Q4PFX_TRACK_B_V1");
        const auto topK=std::clamp(route.topK,1u,8u);
        sha.field(topK);
        sha.field(std::min(route.adaptiveMinK,topK));
        sha.field(std::bit_cast<uint32_t>(route.adaptiveMass));
        sha.field(uint8_t(runtime.pleMode));
        sha.field(runtime.pleMode==PleMode::TopFreqK ? runtime.pleTopK : 0u);
        sha.field(uint8_t(runtime.pleResidentOnly));
        if (runtime.pleMode==PleMode::CacheOnly || runtime.pleResidentOnly) {
            auto preload=runtime.plePreloadRows;
            std::vector<uint32_t> rows(preload.begin(),preload.end());
            std::sort(rows.begin(),rows.end());
            rows.erase(std::unique(rows.begin(),rows.end()),rows.end());
            check(rows.size()<=UINT32_MAX,"too many prefix preload rows");
            sha.field(uint32_t(rows.size()));
            sha.add(rows.data(),rows.size()*sizeof(uint32_t));
        }
    }
    modelKeySha=sha.finish();
}

bool PrefixCacheStore::saveFile(const fs::path& path,const PrefixModelIdentity& id,
                                const IO& snapshot,uint64_t* bytes) {
    if (bytes) *bytes=0;
    try {
        const auto& m=snapshot.meta;
        auto h=layout(id,m.tokens.size(),m.visuals.size(),m.hasDraft,m.hasLogits);
        validateMeta(m,id.dims);
        h.ropeDelta=m.ropeDelta;
        h.lastPosT=m.lastPosition.t;
        h.lastPosH=m.lastPosition.h;
        h.lastPosW=m.lastPosition.w;
        h.history0=m.history[0];
        h.history1=m.history[1];
        h.winner=m.winner;
        h.tokenPrefixSha=prefixDigest(m);
        auto dir=path.has_parent_path() ? path.parent_path() : fs::path(".");
        Fd directory(::open(dir.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC));
        if (directory.value<0) return false;
        TempFile tmp(dir);
        h.payloadSha256=transfer(tmp.fd.value,h,m,snapshot.source);
        h.headerSha256=headerDigest(h);
        pwriteAll(tmp.fd.value,&h,sizeof(h),0);
        tmp.commit(path,directory.value);
        if (bytes) *bytes=h.totalFileBytes;
        return true;
    } catch (const std::exception&) { return false; }
}

bool PrefixCacheStore::loadFile(const fs::path& path,const PrefixModelIdentity& id,
                                const IO::PrepareTargets& prepare,uint64_t* bytes) {
    if (bytes) *bytes=0;
    try {
        auto fd=openSnapshot(path);
        auto index=readIndex(fd.value,id);
        auto m=index.metadata();
        IO::Targets buffers;
        if (!prepare(m,buffers)) return false;
        const auto& h=index.header;
        if (transfer(fd.value,h,m,buffers)!=h.payloadSha256) return false;
        // Touch the open inode, even if another writer has replaced its path.
        ::futimens(fd.value,nullptr);
        if (bytes) *bytes=h.totalFileBytes;
        return true;
    } catch (const std::exception&) { return false; }
}

namespace {
bool older(timespec a,timespec b) {
    return a.tv_sec!=b.tv_sec ? a.tv_sec<b.tv_sec : a.tv_nsec<b.tv_nsec;
}
struct FileStamp {
    dev_t device;
    ino_t inode;
    off_t bytes;
    timespec modified;
    explicit FileStamp(const struct stat& s)
        : device(s.st_dev),inode(s.st_ino),bytes(s.st_size),modified(s.st_mtimespec) {}
    bool operator==(const FileStamp& b) const {
        return device==b.device && inode==b.inode && bytes==b.bytes &&
               modified.tv_sec==b.modified.tv_sec && modified.tv_nsec==b.modified.tv_nsec;
    }
};
} // namespace

struct PrefixCacheStore::Impl {
    struct Entry {
        Candidate candidate;
        FileStamp stamp;
        std::vector<uint32_t> tokens;
        std::vector<PrefixVisualRecord> visuals;
        bool broken=false;
    };
    // Edge labels borrow immutable token storage from the indexed files.
    // A non-branching 4K-token prompt costs just one node.
    struct Node {
        std::span<const uint32_t> edge;
        std::unordered_map<uint32_t,std::unique_ptr<Node>> children;
        std::vector<const Entry*> ends;

        void insert(std::span<const uint32_t> ids,const Entry& entry) {
            Node* node=this;
            while (!ids.empty()) {
                auto& child=node->children[ids.front()];
                if (!child) {
                    child=std::make_unique<Node>();
                    child->edge=ids;
                }
                auto label=child->edge;
                size_t common=0;
                while (common<std::min(ids.size(),label.size()) && ids[common]==label[common]) ++common;
                if (common<label.size()) {
                    auto branch=std::make_unique<Node>();
                    branch->edge=label.first(common);
                    child->edge=label.subspan(common);
                    branch->children.emplace(label[common],std::move(child));
                    child=std::move(branch);
                }
                node=child.get();
                ids=ids.subspan(common);
            }
            node->ends.push_back(&entry);
        }
    };
    fs::path dir;
    PrefixModelIdentity id;
    uint64_t maxBytes;
    size_t maxEntries;
    std::optional<FileStamp> directory;
    std::unordered_map<fs::path,Entry> entries;
    Node root;

    Impl(fs::path path,PrefixModelIdentity identity,uint64_t bytes,size_t count)
        : dir(std::move(path)),id(identity),maxBytes(bytes),maxEntries(count) {
        fs::create_directories(dir);
        refresh(true);
    }
    void rebuild() {
        root={};
        for (const auto& [path,e]:entries)
            if (!e.broken) root.insert(e.tokens,e);
    }
    void refresh(bool force) {
        struct stat st{};
        if (::stat(dir.c_str(),&st)) return;
        FileStamp observed(st);
        if (!force && directory==observed) return;
        std::error_code error;
        std::vector<fs::path> removed;
        for (const auto& [path,e]:entries)
            if (::lstat(path.c_str(),&st) || !(e.stamp==FileStamp(st))) removed.push_back(path);
        if (!removed.empty()) {
            for (const auto& path:removed) entries.erase(path);
            rebuild();
        }
        for (fs::directory_iterator it(dir,error),end; !error && it!=end; it.increment(error)) {
            const auto& path=it->path();
            if (path.extension()!=".q4pfx" || path.filename().string().starts_with('.') ||
                entries.contains(path)) continue;
            try {
                auto fd=openSnapshot(path);
                auto index=readIndex(fd.value,id);
                if (::fstat(fd.value,&st)) continue;
                const auto& h=index.header;
                Candidate c{path,h.tokenCount,bool(h.flags&draftFlag),h.totalFileBytes,h.tokenPrefixSha};
                auto& e=entries.emplace(path,Entry{std::move(c),FileStamp(st),std::move(index.tokens),
                                                   std::move(index.visuals)}).first->second;
                root.insert(e.tokens,e);
            } catch (const std::exception&) {
                // Foreign packs, truncated files and stale directory entries are misses.
            }
        }
        if (!error) directory=observed;
    }

    void evict(const fs::path& saved) {
        std::vector<const Entry*> oldest;
        uint64_t total=0;
        for (const auto& [path,e]:entries) {
            total+=e.candidate.totalFileBytes;
            if (path!=saved) oldest.push_back(&e);
        }
        if (total<=maxBytes && entries.size()<=maxEntries) return;
        std::sort(oldest.begin(),oldest.end(),[](const Entry* a,const Entry* b) {
            return older(a->stamp.modified,b->stamp.modified);
        });
        for (const auto* e:oldest) {
            if (total<=maxBytes && entries.size()<=maxEntries) break;
            auto path=e->candidate.path;
            struct stat st{};
            if (!::lstat(path.c_str(),&st) && e->stamp==FileStamp(st) && !::unlink(path.c_str())) {
                total-=e->candidate.totalFileBytes;
                entries.erase(path);
            }
        }
        rebuild();
    }
};

PrefixCacheStore::PrefixCacheStore(fs::path dir,PrefixModelIdentity id,uint64_t bytes,size_t count)
    : impl_(std::make_unique<Impl>(std::move(dir),id,bytes,count)) {}
PrefixCacheStore::~PrefixCacheStore()=default;
void PrefixCacheStore::refresh() { impl_->refresh(true); }

std::vector<PrefixCacheStore::Candidate> PrefixCacheStore::findCandidates(
        std::span<const uint32_t> prompt,std::span<const PrefixVisualRecord> visuals,bool needDraft) {
    impl_->refresh(false);
    std::vector<Candidate> hits;
    const auto* node=&impl_->root;
    size_t pos=0,images=0;
    while (pos<prompt.size()) {
        auto it=node->children.find(prompt[pos]);
        if (it==node->children.end()) break;
        node=it->second.get();
        if (node->edge.size()>prompt.size()-pos ||
            !std::equal(node->edge.begin(),node->edge.end(),prompt.begin()+pos)) break;
        pos+=node->edge.size();
        while (images<visuals.size() && visuals[images].tokenOffset<pos) ++images;
        for (const auto* entry:node->ends) {
            if ((!needDraft || entry->candidate.hasDraft) && images==entry->visuals.size() &&
                std::equal(entry->visuals.begin(),entry->visuals.end(),visuals.begin()))
                hits.push_back(entry->candidate);
        }
    }
    std::reverse(hits.begin(),hits.end());
    return hits;
}

bool PrefixCacheStore::save(const IO& snapshot,uint64_t& bytes) {
    auto& p=*impl_;
    auto path=p.dir/(hex(p.id.modelKeySha,16)+"-"+hex(prefixDigest(snapshot.meta),32)+".q4pfx");
    if (!saveFile(path,p.id,snapshot,&bytes)) return false;
    refresh();
    p.evict(path);
    return true;
}
bool PrefixCacheStore::load(const Candidate& c,const IO::PrepareTargets& prepare,uint64_t& bytes) {
    auto& p=*impl_;
    // A different process can atomically replace a file between lookup and open.
    bool declined=false;
    bool ok=loadFile(c.path,p.id,[&](const IO::Metadata& m,IO::Targets& dst) {
        if (m.tokens.size()!=c.tokenCount || m.hasDraft!=c.hasDraft || prefixDigest(m)!=c.tokenPrefixSha)
            return false;
        // Transient memory pressure in the caller does not invalidate the file.
        declined=true;
        if (!prepare(m,dst)) return false;
        declined=false;
        return true;
    },&bytes);
    auto it=p.entries.find(c.path);
    if (!declined && it!=p.entries.end()) {
        auto& entry=it->second;
        struct stat st{};
        if (!::lstat(c.path.c_str(),&st) && st.st_dev==entry.stamp.device && st.st_ino==entry.stamp.inode &&
            st.st_size==entry.stamp.bytes)
            entry.stamp=FileStamp(st);
        if (!ok) {
            entry.broken=true;
            p.rebuild();
        }
    }
    return ok;
}
} // namespace q4ios
