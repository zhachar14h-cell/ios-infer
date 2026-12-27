#include "q4ios/tokenizer.h"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace q4ios {
namespace {
using namespace std::literals;
void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid or incompatible Qwen4 tokenizer.json");
}

// Consume one Unicode scalar or the maximal ill-formed prefix of one.
// Leave the first byte of the next scalar for the next call.
constexpr uint32_t invalid=0x110000;
uint32_t nextScalar(std::string_view s,size_t& i,bool* incomplete=nullptr) {
    unsigned char lead=s[i++];
    if (lead<0x80) return lead;
    if (lead<0xc2 || lead>0xf4) return invalid;
    unsigned n=lead<0xe0 ? 1 : lead<0xf0 ? 2 : 3;
    uint32_t cp=lead & (0x3f>>n);
    // Exclude overlong forms, surrogates and numbers above U+10FFFF.
    unsigned lo=lead==0xe0 ? 0xa0 : lead==0xf0 ? 0x90 : 0x80;
    unsigned hi=lead==0xed ? 0x9f : lead==0xf4 ? 0x8f : 0xbf;
    while (n--) {
        if (i==s.size()) {
            if (incomplete) *incomplete=true;
            return invalid;
        }
        unsigned char c=s[i];
        if (c<lo || c>hi) return invalid;
        ++i;
        cp=(cp<<6)|(c&63);
        lo=0x80;
        hi=0xbf;
    }
    return cp;
}

// Python str.strip() includes U+001C..U+001F in addition to Unicode White_Space.
// Slice the original bytes so interior whitespace and malformed input survive.
std::string_view strip(std::string_view s) {
    size_t start=s.size(), end=0;
    for (size_t i=0;i<s.size();) {
        auto begin=i;
        auto c=nextScalar(s,i);
        if ((c>=9 && c<=13) || (c>=0x1c && c<=0x20) || c==0x85 || c==0xa0 ||
            c==0x1680 || (c>=0x2000 && c<=0x200a) || c==0x2028 || c==0x2029 ||
            c==0x202f || c==0x205f || c==0x3000) continue;
        if (!end) start=begin;
        end=i;
    }
    return end ? s.substr(start,end-start) : std::string_view{};
}

void appendScalar(std::string& s,uint32_t cp) {
    if (cp<0x80) { s+=char(cp); return; }
    if (cp<0x800) s+=char(0xc0|(cp>>6));
    else {
        if (cp<0x10000) s+=char(0xe0|(cp>>12));
        else {
            s+=char(0xf0|(cp>>18));
            s+=char(0x80|((cp>>12)&63));
        }
        s+=char(0x80|((cp>>6)&63));
    }
    s+=char(0x80|(cp&63));
}

// Streaming JSON cursor. Keep the large vocab and merge arrays as slices,
// with no DOM or second in-memory copy of the encoded vocabulary.
struct Json {
    std::string_view s;
    char peek() {
        auto i=s.find_first_not_of(" \t\n\r");
        require(i!=s.npos);
        s.remove_prefix(i);
        return s.front();
    }
    bool take(char c) {
        if (peek()!=c) return false;
        s.remove_prefix(1);
        return true;
    }
    std::string str() {
        require(take('"'));
        std::string out;
        for (;;) {
            auto end=s.find_first_of("\"\\");
            require(end!=s.npos);
            out.append(s.substr(0,end));
            char c=s[end];
            s.remove_prefix(end+1);
            if (c=='"') return out;
            require(!s.empty());
            auto esc=s.front();
            s.remove_prefix(1);
            if (esc=='u') {
                uint32_t cp=0;
                require(s.size()>=4);
                auto r=std::from_chars(s.data(),s.data()+4,cp,16);
                require(r.ec==std::errc{} && r.ptr==s.data()+4 && !(cp>=0xd800 && cp<=0xdfff));
                s.remove_prefix(4);
                appendScalar(out,cp);
            } else {
                auto i="\"\\/bfnrt"sv.find(esc);
                require(i!=s.npos);
                out.push_back("\"\\/\b\f\n\r\t"[i]);
            }
        }
    }
    uint32_t number() {
        peek();
        uint32_t v=0;
        auto r=std::from_chars(s.data(),s.data()+s.size(),v);
        require(r.ec==std::errc{});
        s.remove_prefix(r.ptr-s.data());
        return v;
    }
    template<class F> void object(F f) {
        require(take('{'));
        if (take('}')) return;
        do {
            auto key=str();
            require(take(':'));
            f(key);
        } while (take(','));
        require(take('}'));
    }
    template<class F> void array(F f) {
        require(take('['));
        if (take(']')) return;
        do { f(); } while (take(','));
        require(take(']'));
    }
    Json value(unsigned depth=0) {
        require(depth<32);
        auto start=s;
        switch (peek()) {
            case '"': str(); break;
            case '{': object([&](auto&){value(depth+1);}); break;
            case '[': array([&]{value(depth+1);}); break;
            default: {
                auto n=s.find_first_of(",]} \r\n\t");
                require(n && n!=s.npos);
                s.remove_prefix(n);
            }
        }
        return {start.substr(0,start.size()-s.size())};
    }
    Json field(std::string_view key) const {
        auto copy=*this;
        Json result{};
        copy.object([&](const auto& k) {
            auto v=copy.value();
            if (k==key) result=v;
        });
        require(!result.s.empty());
        return result;
    }
};

std::string bytes(std::string_view token) {
    // Inverse of GPT-2 bytes_to_unicode. Non-printing bytes start at U+0100.
    static const auto map=[] {
        std::array<int,324> m;
        m.fill(-1);
        unsigned extended=256;
        for (int i=0;i<256;++i) {
            bool literal=(i>=33 && i<=126) || (i>=161 && i<=172) || i>=174;
            m[literal ? unsigned(i) : extended++]=i;
        }
        return m;
    }();
    std::string out;
    for (size_t i=0;i<token.size();) {
        auto c=nextScalar(token,i);
        require(c<map.size() && map[c]>=0);
        out+=char(map[c]);
    }
    return out;
}
uint64_t pairKey(uint32_t l,uint32_t r) { return uint64_t(l)<<32 | r; }
size_t frameSize(ImageGrid g) {
    size_t n=size_t(g.h)*g.w;
    if (!n || !g.t || n>UINT32_MAX/g.t) throw std::invalid_argument("invalid visual grid");
    return n;
}
} // namespace

struct Tokenizer::Impl {
    struct Merge { uint32_t rank, id; };
    std::vector<std::string> pieces=std::vector<std::string>(vocabSize);
    std::array<uint32_t,256> singles{};
    std::unordered_map<std::string_view,uint32_t> vocab;
    std::unordered_map<uint64_t,Merge> merges;
    std::vector<uint32_t> added;
    std::vector<bool> special=std::vector<bool>(vocabSize);
    NSRegularExpression* pattern;

    explicit Impl(const std::filesystem::path& path) {
        std::ifstream file(path,std::ios::binary|std::ios::ate);
        if (!file) throw std::runtime_error("cannot open "+path.string());
        auto size=file.tellg();
        require(size>0 && size<=32000000);
        std::string data(size,'\0');
        file.seekg(0);
        require(bool(file.read(data.data(),size)));
        Json root{data}, model{}, tokens{}, pre{};
        root.object([&](const auto& name) {
            auto value=root.value();
            if (name=="model") model=value;
            if (name=="added_tokens") tokens=value;
            if (name=="pre_tokenizer") pre=value;
        });
        Json words{}, pairs{};
        bool bpe=false, ignore=false;
        model.object([&](const auto& name) {
            auto v=model.value();
            if (name=="vocab") words=v;
            if (name=="merges") pairs=v;
            if (name=="type") bpe=v.str()=="BPE";
            if (name=="ignore_merges") ignore=v.peek()=='t';
        });
        require(bpe && ignore);
        auto sequence=pre.field("pretokenizers");
        require(sequence.take('['));
        auto split=sequence.value();
        auto regex=split.field("pattern").field("Regex").str();
        NSString* expression=[[NSString alloc] initWithBytes:regex.data() length:regex.size()
                                                   encoding:NSUTF8StringEncoding];
        require(expression!=nil);
        pattern=[[NSRegularExpression alloc] initWithPattern:expression options:0 error:nil];
        require(pattern!=nil);
        vocab.reserve(eos);
        words.object([&](const auto& word) {
            auto id=words.number();
            require(id<eos && pieces[id].empty() && !word.empty());
            pieces[id]=bytes(word);
            require(vocab.emplace(pieces[id],id).second);
        });
        require(vocab.size()==eos);
        for (unsigned i=0;i<256;++i) singles[i]=vocab.at(std::string(1,char(i)));
        merges.reserve(eos);
        uint32_t rank=0;
        pairs.array([&] {
            std::string a,b;
            if (pairs.take('[')) {
                a=pairs.str();
                require(pairs.take(','));
                b=pairs.str();
                require(pairs.take(']'));
            } else {
                auto pair=pairs.str();
                auto pos=pair.find(' ');
                require(pos!=pair.npos);
                a=pair.substr(0,pos);
                b=pair.substr(pos+1);
            }
            auto l=bytes(a), r=bytes(b);
            auto key=pairKey(vocab.at(l),vocab.at(r));
            require(merges.emplace(key,Merge{rank++,vocab.at(l+r)}).second);
        });
        require(rank==247587);
        tokens.array([&] {
            auto entry=tokens.value();
            uint32_t id=entry.field("id").number();
            auto literal=entry.field("content").str();
            require(id>=eos && id<vocabSize && pieces[id].empty() && literal.starts_with('<'));
            pieces[id]=literal;
            special[id]=entry.field("special").peek()=='t';
            added.push_back(id);
        });
        require(added.size()==33 && pieces[eos]=="<|endoftext|>" &&
                pieces[imStart]=="<|im_start|>" && pieces[imEnd]=="<|im_end|>" &&
                pieces[visionStart]=="<|vision_start|>" && pieces[visionEnd]=="<|vision_end|>" &&
                pieces[imagePad]=="<|image_pad|>" && pieces[videoPad]=="<|video_pad|>" &&
                pieces[thinkStart]=="<think>" && pieces[thinkEnd]=="</think>" &&
                special[thinkStart] && special[thinkEnd]);
        std::sort(added.begin(),added.end(),[&](auto a,auto b){return pieces[a].size()>pieces[b].size();});
    }

    void bpe(std::string_view word, std::vector<uint32_t>& out) const {
        if (auto it=vocab.find(word);it!=vocab.end()) {
            out.push_back(it->second);
            return;
        }
        // Linked indices avoid quadratic erases on long CJK runs. A stale
        // heap entry can only apply when the exact original pair is adjacent.
        struct Node { uint32_t id; size_t prev,next; };
        struct Candidate {
            uint32_t rank;
            size_t pos;
            bool operator<(Candidate other) const {
                return rank==other.rank ? pos>other.pos : rank>other.rank;
            }
        };
        size_t n=word.size();
        std::vector<Node> nodes;
        nodes.reserve(n);
        for (unsigned char c:word) {
            auto i=nodes.size();
            nodes.push_back({singles[c],i ? i-1 : n,i+1});
        }
        std::priority_queue<Candidate> heap;
        auto offer=[&](size_t i) {
            if (i==n || nodes[i].next==n) return;
            auto it=merges.find(pairKey(nodes[i].id,nodes[nodes[i].next].id));
            if (it!=merges.end()) heap.push({it->second.rank,i});
        };
        for (size_t i=0;i<n;++i) offer(i);
        while (!heap.empty()) {
            auto [rank,i]=heap.top();
            heap.pop();
            auto& a=nodes[i];
            if (a.next==n) continue;
            auto& b=nodes[a.next];
            auto it=merges.find(pairKey(a.id,b.id));
            if (it==merges.end() || it->second.rank!=rank) continue;
            a.id=it->second.id;
            a.next=b.next;
            b.next=n;
            if (a.next<n) nodes[a.next].prev=i;
            offer(a.prev);
            offer(i);
        }
        for (size_t i=0;i<n;i=nodes[i].next) out.push_back(nodes[i].id);
    }

    void encode(std::string_view data, bool controls, std::vector<uint32_t>& out) const {
        auto plain=[&](std::string_view s) {
            if (s.empty()) return;
            @autoreleasepool {
                // Foundation reports UTF-16 ranges. Match replacement scalars
                // for malformed input but keep the original bytes for BPE.
                std::vector<unichar> text;
                std::vector<size_t> byte;
                text.reserve(s.size());
                byte.reserve(s.size()+1);
                for (size_t i=0;i<s.size();) {
                    byte.push_back(i);
                    auto cp=nextScalar(s,i);
                    if (cp==invalid) cp=0xfffd;
                    if (cp>0xffff) {
                        cp-=0x10000;
                        text.push_back(0xd800+(cp>>10));
                        byte.push_back(std::string_view::npos);
                        cp=0xdc00+(cp&1023);
                    }
                    text.push_back(cp);
                }
                byte.push_back(s.size());
                NSString* input=[[NSString alloc] initWithCharacters:text.data() length:text.size()];
                size_t end=0;
                for (NSTextCheckingResult* match in
                     [pattern matchesInString:input options:0 range:NSMakeRange(0,text.size())]) {
                    size_t begin=byte[match.range.location];
                    require(begin==end);
                    end=byte[NSMaxRange(match.range)];
                    require(end>begin && end<=s.size());
                    bpe(s.substr(begin,end-begin),out);
                }
                require(end==s.size());
            }
        };
        size_t start=0;
        if (controls) {
            for (size_t i=data.find('<');i!=data.npos;i=data.find('<',i)) {
                auto it=std::find_if(added.begin(),added.end(),[&](auto id){return data.substr(i).starts_with(pieces[id]);});
                if (it==added.end()) { ++i; continue; }
                plain(data.substr(start,i-start));
                out.push_back(*it);
                start=i+=pieces[*it].size();
            }
        }
        plain(data.substr(start));
    }

    // Keep the legacy turn API zero-copy. Both entry points use the same
    // segment boundaries, and only scaffolding can produce control IDs.
    struct Chat {
        const Impl& tok;
        std::vector<uint32_t> ids;
        Chat(const Impl& tokenizer,std::string_view effort) : tok(tokenizer) {
            system("Reasoning effort is set to "+std::string(effort)+".");
        }
        void system(std::string_view text) {
            tok.encode("<|im_start|>system\n",true,ids);
            tok.encode(text,false,ids);
            tok.encode("<|im_end|>\n",true,ids);
        }
        void user(std::string_view text,std::span<const ImageGrid> images) {
            tok.encode("<|im_start|>user\n",true,ids);
            for (auto grid:images) {
                const size_t n=frameSize(grid);
                for (uint32_t frame=0;frame<grid.t;++frame) {
                    ids.push_back(visionStart);
                    ids.insert(ids.end(),n,imagePad);
                    ids.push_back(visionEnd);
                }
            }
            tok.encode(text,false,ids);
            tok.encode("<|im_end|>\n",true,ids);
        }
        void generationPrompt(bool off) {
            tok.encode("<|im_start|>assistant\n<think>",true,ids);
            if (off) ids.push_back(thinkEnd);
        }
        void assistant(std::string_view text,std::string_view reasoning,bool preserve) {
            generationPrompt(false);
            if (preserve) tok.encode(strip(reasoning),false,ids);
            ids.push_back(thinkEnd);
            tok.encode(strip(text),false,ids);
            tok.encode("<|im_end|>\n",true,ids);
        }
        void tool(std::string_view text) {
            tok.encode("<|im_start|>tool\n",true,ids);
            tok.encode(text,false,ids);
            tok.encode("\n<|im_end|>\n",true,ids);
        }
    };
};

Tokenizer::Tokenizer(const std::filesystem::path& path) : impl_(std::make_shared<Impl>(path)) {}
std::vector<uint32_t> Tokenizer::encode(std::string_view text, bool allowSpecial) const {
    std::vector<uint32_t> out;
    impl_->encode(text,allowSpecial,out);
    return out;
}
std::string Tokenizer::decode(std::span<const uint32_t> ids, bool skip) const {
    std::string raw;
    for (auto id:ids) {
        if (id>=vocabSize) throw std::out_of_range("token outside padded vocabulary");
        if (!skip || !impl_->special[id]) raw+=impl_->pieces[id];
    }
    // As in the HF byte-level decoder, join byte fragments before replacing
    // invalid UTF-8. A token may end in the middle of a code point.
    std::string valid;
    for (size_t i=0;i<raw.size();) {
        size_t begin=i;
        if (nextScalar(raw,i)==invalid) valid+="\xef\xbf\xbd";
        else valid.append(raw,begin,i-begin);
    }
    return valid;
}
std::string Tokenizer::decodePiece(uint32_t id,std::string& pending) const {
    if (id>=vocabSize) throw std::out_of_range("token outside padded vocabulary");
    if (!impl_->special[id]) pending+=impl_->pieces[id];
    std::string valid;
    size_t i=0;
    while (i<pending.size()) {
        auto begin=i;
        bool incomplete=false;
        if (nextScalar(pending,i,&incomplete)!=invalid) valid.append(pending,begin,i-begin);
        if (incomplete) { i=begin; break; }
    }
    pending.erase(0,i);
    return valid;
}
void Tokenizer::validateEffort(std::string_view effort) {
    if (effort!="off" && effort!="low" && effort!="high" && effort!="xhigh")
        throw std::invalid_argument("unknown Qwen4 reasoning effort");
}
std::vector<uint32_t> Tokenizer::chatTurns(std::span<const ChatTurn> history, std::string_view prompt,
                                           std::string_view effort, bool preserveThinking,
                                           std::string_view system, std::span<const ImageGrid> promptImages) const {
    validateEffort(effort);
    Impl::Chat chat(*impl_,effort);
    if (!system.empty()) chat.system(system);
    for (const auto& previous:history) {
        chat.user(previous.user,previous.images);
        chat.assistant(previous.assistant,previous.reasoning,preserveThinking);
    }
    chat.user(prompt,promptImages);
    chat.generationPrompt(effort=="off");
    return std::move(chat.ids);
}
std::vector<uint32_t> Tokenizer::chatMessages(std::span<const ChatMessage> messages,
                                              std::string_view effort,bool preserveThinking,
                                              bool addGenerationPrompt) const {
    validateEffort(effort);
    // With no user message, retain every assistant's reasoning.
    size_t lastUser=0;
    for (size_t i=0;i<messages.size();++i) {
        const auto& role=messages[i].role;
        if (role=="user") lastUser=i;
        else if (role!="system" && role!="developer" && role!="assistant" && role!="tool")
            throw std::invalid_argument("unsupported message role");
    }
    Impl::Chat chat(*impl_,effort);
    for (size_t i=0;i<messages.size();++i) {
        const auto& m=messages[i];
        if (m.role=="user") chat.user(m.content,m.images);
        else if (m.role=="assistant") chat.assistant(m.content,m.reasoning,preserveThinking || i>=lastUser);
        else if (m.role=="tool") chat.tool(m.content);
        else chat.system(m.content);
    }
    if (addGenerationPrompt) chat.generationPrompt(effort=="off");
    return std::move(chat.ids);
}
std::vector<size_t> Tokenizer::findVisualRuns(std::span<const uint32_t> ids,
                                              std::span<const ImageGrid> grids, uint32_t padId) {
    std::vector<size_t> offsets;
    auto next=ids.begin();
    for (auto grid:grids) {
        const size_t n=frameSize(grid);
        for (uint32_t frame=0;frame<grid.t;++frame) {
            auto pad=std::find(next,ids.end(),padId);
            if (pad==ids.begin() || size_t(ids.end()-pad)<=n || pad[-1]!=visionStart ||
                pad[n]!=visionEnd || !std::all_of(pad,pad+n,[&](auto id){return id==padId;}))
                throw std::invalid_argument("visual placeholder run does not match grid");
            offsets.push_back(pad-ids.begin());
            next=pad+n+1;
        }
    }
    if (std::find(next,ids.end(),padId)!=ids.end())
        throw std::invalid_argument("unexpected visual placeholders");
    return offsets;
}
std::vector<uint32_t> Tokenizer::chatTurns(std::span<const std::string> turns) const {
    if (turns.size()%2==0) throw std::invalid_argument("Expected alternating turns ending with a user.");
    // Thinking off pre-fills the empty think block on every assistant turn.
    auto ids=chat(turns.front(),{},"off");
    for (size_t i=1;i<turns.size();i+=2) {
        impl_->encode(turns[i],false,ids);
        impl_->encode("<|im_end|>\n<|im_start|>user\n",true,ids);
        impl_->encode(turns[i+1],false,ids);
        impl_->encode("<|im_end|>\n<|im_start|>assistant\n<think></think>",true,ids);
    }
    return ids;
}
std::vector<uint32_t> Tokenizer::chat(std::string_view user, std::string_view system,
                                      std::string_view effort) const {
    return chatTurns({},user,effort,true,system);
}
} // namespace q4ios
