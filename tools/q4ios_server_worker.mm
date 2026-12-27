// One Metal owner, one stdin reader. Only the owner writes JSONL to stdout.
#import <Foundation/Foundation.h>
#include "q4ios/model.h"
#include "q4ios/tokenizer.h"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <thread>
#include <unistd.h>

using namespace q4ios;
namespace fs=std::filesystem;
namespace {
using Row=NSDictionary*;
using Tokens=std::vector<uint32_t>;

void require(bool ok,const std::string& message) {
    if (!ok) throw std::invalid_argument(message);
}
NSString* ns(std::string_view s) {
    NSString* value=[[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
    require(value,"invalid UTF-8");
    return value;
}
std::string str(id x) {
    require([x isKindOfClass:NSString.class],"expected string");
    NSData* data=[x dataUsingEncoding:NSUTF8StringEncoding];
    return {static_cast<const char*>(data.bytes),data.length};
}
bool isBool(id x) { return x && CFGetTypeID((__bridge CFTypeRef)x)==CFBooleanGetTypeID(); }
bool boolean(id x,bool fallback) {
    if (!x) return fallback;
    require(isBool(x),"expected boolean");
    return [x boolValue];
}
template<class T=uint32_t> T integer(std::string_view text) {
    T v=0;
    auto r=std::from_chars(text.data(),text.data()+text.size(),v);
    require(r.ec==std::errc() && r.ptr==text.data()+text.size(),"expected unsigned integer");
    return v;
}
template<class T=uint32_t> T count(id x,T fallback=0) {
    if (!x) return fallback;
    require([x isKindOfClass:NSNumber.class] && !isBool(x),"expected unsigned integer");
    return integer<T>(str([x stringValue]));
}
double number(id x,double fallback) {
    if (!x) return fallback;
    require([x isKindOfClass:NSNumber.class] && !isBool(x) && std::isfinite([x doubleValue]),
            "expected finite number");
    return [x doubleValue];
}
void emit(Row event,const std::string& telemetry={}) {
    NSData* json=[NSJSONSerialization dataWithJSONObject:event options:0 error:nil];
    if (!json) throw std::runtime_error("JSON serialization failed");
    std::cout.write(static_cast<const char*>(json.bytes),json.length-1);
    if (!telemetry.empty()) std::cout<<",\"telemetry\":"<<telemetry;
    std::cout<<"}"<<std::endl;
}
void error(NSString* key,NSString* code,const std::string& message) {
    emit(@{@"request_id":key,@"event":@"error",@"code":code,@"message":ns(message)});
}

struct Options {
    ModelOptions engine;
    fs::path model,tokenizer;
    uint32_t ngram=0,reserve=256;
    bool breakLoops=true,reuse=false;
    std::optional<uint32_t> miniEnd;
};
Options options(int argc,char** argv) {
    Options o;
    auto& e=o.engine;
    fs::path ranking;
    std::optional<uint32_t> capacity;
    for (int i=1;i<argc;++i) {
        std::string f=argv[i];
        auto arg=[&]() -> std::string {
            require(++i<argc,"missing value for "+f);
            return argv[i];
        };
        auto bounded=[&](uint32_t lo,uint32_t hi) {
            auto n=integer(arg());
            require(n>=lo && n<=hi,"out of range "+f);
            return n;
        };
        if (f=="--model") o.model=arg();
        else if (f=="--profile") {
            auto p=arg();
            require(p=="mini" || p=="v1","expected --profile v1 or mini");
            e.profile=p=="mini" ? Profile::Mini : Profile::V1;
        } else if (f=="--tokenizer") o.tokenizer=arg();
        else if (f=="--hot-ranking") ranking=arg();
        else if (f=="--context") capacity=bounded(1,maxContextCapacity);
        else if (f=="--ram-cap-mb") {
            auto mb=integer<uint64_t>(arg());
            require(mb && mb<=UINT64_MAX/1'000'000,"invalid RAM cap");
            e.ramCapBytes=1'000'000ull*mb;
        } else if (f=="--guard-mb") e.guardBytes=uint64_t(integer(arg()))<<20;
        else if (f=="--iphone18pro-profile") e.iphone18Pro=true;
        else if (f=="--mtp") e.maxDepth=bounded(0,16);
        else if (f=="--ngram-draft") o.ngram=bounded(0,15);
        else if (f=="--io-split") e.ioSplit=bounded(1,8);
        else if (f=="--prefetch") e.prefetch=bounded(0,1);
        else if (f=="--segmented") e.segmented=bounded(0,1);
        else if (f=="--cold") { e.noCache=true; e.hotLimit=0; }
        else if (f=="--prefix-cache-dir") e.prefixCacheDir=arg();
        else if (f=="--prefix-cache-max-mb") e.prefixCacheMaxBytes=uint64_t(integer(arg()))<<20;
        else if (f=="--reuse-prefix") o.reuse=true;
        else if (f=="--thinking-reserve") o.reserve=integer(arg());
        else if (f=="--break-thinking-loops") o.breakLoops=true;
        else if (f=="--no-break-thinking-loops") o.breakLoops=false;
        else if (f=="--moe-topk") e.moeRoute.topK=bounded(1,8);
        else if (f=="--moe-adaptive-min-k") e.moeRoute.adaptiveMinK=bounded(1,8);
        else if (f=="--moe-adaptive-mass") {
            auto value=arg();
            size_t n;
            double mass=std::stod(value,&n);
            require(n==value.size() && mass>=0 && mass<=1,"expected --moe-adaptive-mass in [0,1]");
            e.moeRoute.adaptiveMass=float(mass);
        } else if (f=="--ple-top-k") e.pleTopK=bounded(1,UINT32_MAX);
        else if (f=="--ple-mode") {
            auto mode=arg();
            constexpr std::string_view prefix="top-freq-";
            if (mode=="full") e.pleMode=PleMode::Full;
            else if (mode=="zero") e.pleMode=PleMode::Zero;
            else if (mode=="cache-only") e.pleMode=PleMode::CacheOnly;
            else if (mode.starts_with(prefix)) {
                e.pleMode=PleMode::TopFreqK;
                if (mode!="top-freq-k") e.pleTopK=integer(std::string_view(mode).substr(prefix.size()));
            } else throw std::invalid_argument("unknown PLE mode");
        } else if (f=="--mini-think-end-id") o.miniEnd=integer(arg());
        else throw std::invalid_argument("unknown option "+f);
    }
    require(!o.model.empty(),"--model DIR is required");
    bool mini=e.profile==Profile::Mini;
    require(!o.miniEnd || mini,"--mini-think-end-id requires --profile mini");
    require(e.pleTopK>0,"expected --ple-top-k >= 1");
    require(!e.moeRoute.adaptiveMass || e.moeRoute.adaptiveMinK<=e.moeRoute.topK,
            "--moe-adaptive-min-k exceeds --moe-topk");
    e.capacity=capacity.value_or(mini ? 2048 : 40960);
    if (e.iphone18Pro) e.ramCapBytes=std::min<uint64_t>(e.ramCapBytes,7'200'000'000);
    if (!ranking.empty()) e.ranking=readHotRanking(ranking);
    o.reuse=o.reuse || !e.prefixCacheDir.empty();
    if (o.tokenizer.empty()) {
        o.tokenizer=o.model/"tokenizer.json";
        if (!fs::exists(o.tokenizer)) o.tokenizer="third_party_refs/Qwen/Qwen4-35B-A3B/tokenizer.json";
    }
    return o;
}

// The reader can flag either the active request or a queued request, including
// a cancel that arrived before the owner picked up its generate command.
struct Request {
    Row row=nil;
    NSString* key=@"";
    std::string cmd,parseError;
    std::atomic<bool> cancelled=false;
};
class Inbox {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::shared_ptr<Request>> pending;
    std::shared_ptr<Request> active;
    bool closed=false;
public:
    void read() {
        std::string line;
        while (std::getline(std::cin,line)) @autoreleasepool {
            auto r=std::make_shared<Request>();
            try {
                NSData* data=[NSData dataWithBytes:line.data() length:line.size()];
                id obj=[NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
                require([obj isKindOfClass:NSDictionary.class],"expected JSON object");
                r->row=obj;
                if ([obj[@"request_id"] isKindOfClass:NSString.class]) r->key=obj[@"request_id"];
                r->cmd=str(obj[@"cmd"]);
                if (r->cmd=="shutdown") break;
                require(r->key.length,"missing request_id");
                if (r->cmd=="cancel") {
                    std::lock_guard lock(mutex);
                    if ([r->key isEqual:active ? active->key : nil]) active->cancelled=true;
                    for (auto& q:pending) if ([q->key isEqual:r->key]) q->cancelled=true;
                    continue;
                }
            } catch (const std::exception& ex) { r->parseError=ex.what(); }
            {
                std::lock_guard lock(mutex);
                pending.push_back(std::move(r));
            }
            cv.notify_one();
        }
        std::lock_guard lock(mutex);
        closed=true;
        if (active) active->cancelled=true;
        for (auto& q:pending) q->cancelled=true;
        cv.notify_one();
    }
    std::shared_ptr<Request> next() {
        std::unique_lock lock(mutex);
        active.reset();
        cv.wait(lock,[&]{return closed || !pending.empty();});
        if (pending.empty()) return {};
        active=std::move(pending.front());
        pending.pop_front();
        return active;
    }
};

std::string effort(Row row) {
    bool enabled=boolean(row[@"enable_thinking"],true);
    auto value=str(row[@"reasoning_effort"] ?: (enabled ? @"high" : @"off"));
    Tokenizer::validateEffort(value);
    require(!row[@"enable_thinking"] || enabled==(value!="off"),"conflicting thinking settings");
    return value;
}
Tokens chat(const Tokenizer& tok,Row row,const std::string& level,bool addPrompt) {
    NSArray* input=row[@"messages"];
    require([input isKindOfClass:NSArray.class],"expected messages array");
    std::vector<ChatMessage> messages;
    auto text=[](id x) { return !x || x==NSNull.null ? std::string{} : str(x); };
    for (Row m in input) {
        require([m isKindOfClass:NSDictionary.class],"expected message object");
        messages.push_back({str(m[@"role"]),text(m[@"content"]),text(m[@"reasoning_content"] ?: m[@"reasoning"])});
    }
    return tok.chatMessages(messages,level,boolean(row[@"preserve_thinking"],true),addPrompt);
}

// decodePiece returns whole Unicode scalars. A match or a prefix of a valid
// UTF-8 stop string can only start on a scalar boundary.
class Output {
    const Tokenizer& tok;
    const Dimensions& d;
    NSString* key;
    std::optional<uint32_t> thinkEnd;
    bool parse,thinking;
    std::string pending,holdback;
    std::vector<std::string> stops;

    void flush(size_t bytes) {
        if (!bytes) return;
        emit(@{@"event":@"delta",@"request_id":key,@"phase":thinking ? @"reasoning" : @"answer",
               @"text":ns(std::string_view(holdback).substr(0,bytes))});
        holdback.erase(0,bytes);
    }
    void push(std::string piece) {
        holdback+=piece;
        size_t pos=std::string::npos,keep=0;
        for (const auto& stop:stops) {
            pos=std::min(pos,holdback.find(stop));
            for (size_t n=std::min(holdback.size(),stop.size()-1);n>keep;--n)
                if (holdback.ends_with(std::string_view(stop).substr(0,n))) { keep=n; break; }
        }
        if (pos!=std::string::npos) {
            localStop=true;
            flush(pos);
            holdback.clear();
        } else flush(holdback.size()-keep);
    }
public:
    uint32_t processed=0,reasoning=0;
    bool nativeStop=false,localStop=false;
    Output(const Tokenizer& tokenizer,const Dimensions& dims,const Request& r,
           std::optional<uint32_t> boundary,bool startThinking)
        : tok(tokenizer),d(dims),key(r.key),thinkEnd(boundary),
          parse(boolean(r.row[@"parse_reasoning"],true)),thinking(startThinking && parse) {
        NSArray* list=r.row[@"stop"];
        require(!list || [list isKindOfClass:NSArray.class],"expected stop array");
        for (id item in list) {
            stops.push_back(str(item));
            require(!stops.back().empty(),"empty stop string");
        }
    }
    void progress(std::span<const uint32_t> ids) {
        for (auto id:ids) {
            if (nativeStop || localStop) break;
            if (id==d.eos || (d.vocab==Tokenizer::vocabSize && id==Tokenizer::imEnd)) {
                nativeStop=true;
                break;
            }
            ++processed;
            reasoning+=thinking;
            if (thinkEnd && id==*thinkEnd && (thinking || !parse)) {
                // A partial scalar cannot continue through the control token.
                pending.clear();
                if (thinking) {
                    flush(holdback.size());
                    thinking=false;
                } else push("</think>");
            } else push(tok.decodePiece(id,pending));
        }
    }
    void done(uint32_t prompt,uint32_t limit,bool cancelled,const RooflineTelemetry& telemetry) {
        if (!localStop && !cancelled) flush(holdback.size());
        NSString* finish=!localStop && cancelled ? @"cancelled" :
                         localStop || nativeStop ? @"stop" : processed>=limit ? @"length" : @"stop";
        emit(@{@"event":@"done",@"request_id":key,@"finish_reason":finish,
               @"prompt_tokens":@(prompt),@"completion_tokens":@(processed),
               @"reasoning_tokens":@(reasoning),@"answer_tokens":@(processed-reasoning),
               @"thinking_closed":@(!thinking)},telemetry.json());
    }
};

void handle(const Request& r,const Options& o,const Tokenizer& tok,const Dimensions& d,Qwen4Model& model) {
    require(r.parseError.empty(),r.parseError);
    Row row=r.row;
    if (r.cmd=="ping") {
        emit(@{@"event":@"pong",@"request_id":r.key});
        return;
    }
    if (r.cmd=="tokenize_chat") {
        auto ids=chat(tok,row,effort(row),boolean(row[@"add_generation_prompt"],true));
        NSMutableArray* result=[NSMutableArray arrayWithCapacity:ids.size()];
        for (auto v:ids) [result addObject:@(v)];
        emit(@{@"event":@"tokens",@"request_id":r.key,@"token_ids":result});
        return;
    }
    require(r.cmd=="generate","unknown command");
    auto mode=str(row[@"mode"] ?: (row[@"messages"] ? @"chat" : @"completion"));
    require(mode=="chat" || mode=="completion","invalid mode");
    const auto level=mode=="chat" ? effort(row) : "off";
    bool thinking=level!="off";
    Tokens prompt;
    if (NSArray* ids=row[@"prompt_ids"]) {
        require(!row[@"prompt"] && !row[@"messages"] && [ids isKindOfClass:NSArray.class],
                "expected only prompt_ids array");
        for (id x in ids) prompt.push_back(count(x));
    } else if (mode=="chat") {
        require(!row[@"prompt"],"expected only messages");
        prompt=chat(tok,row,level,true);
    } else {
        require(!row[@"messages"],"expected only prompt");
        prompt=tok.encode(str(row[@"prompt"]),boolean(row[@"allow_special"],false));
    }
    require(!prompt.empty(),"empty prompt");
    if (prompt.size()>=o.engine.capacity) {
        error(r.key,@"context_length_exceeded","prompt must leave room for at least one token");
        return;
    }
    const bool mini=o.engine.profile==Profile::Mini;
    for (auto& v:prompt) {
        if (mini) v%=d.vocab;
        else require(v<d.vocab,"token outside vocabulary");
    }
    auto requested=count(row[@"max_tokens"],1024u);
    require(requested>0,"max_tokens must be positive");
    auto limit=std::min(requested,o.engine.capacity-uint32_t(prompt.size()));
    Sampling s;
    s.temperature=number(row[@"temperature"],thinking ? 1. : .7);
    s.greedy=s.temperature==0;
    s.topP=number(row[@"top_p"],thinking ? .95 : .8);
    s.topK=count(row[@"top_k"],20u);
    s.minP=number(row[@"min_p"],0);
    s.presencePenalty=number(row[@"presence_penalty"],thinking ? 0. : 1.5);
    s.repetitionPenalty=number(row[@"repetition_penalty"],1.);
    s.seed=count<uint64_t>(row[@"seed"],s.seed);
    require(s.temperature>=0 && s.topP>0 && s.topP<=1 && s.minP>=0 && s.minP<=1 && s.repetitionPenalty>0,
            "invalid sampling parameters");
    s.ngramDraftDepth=o.ngram;
    s.thinkingAnswerReserve=thinking ? count(row[@"thinking_reserve"],o.reserve) : 0;
    s.breakThinkingLoops=thinking && boolean(row[@"break_thinking_loops"],o.breakLoops);
    Output output(tok,d,r,mini ? o.miniEnd : std::optional{Tokenizer::thinkEnd},thinking);
    GenerationControl control;
    control.reusePrefix=boolean(row[@"reuse_prefix"],o.reuse);
    control.cancelled=[&] { return output.localStop || r.cancelled.load(); };
    control.interruptFill=control.cancelled;
    control.progress=[&](auto ids,const auto&) {
        @autoreleasepool { if (!r.cancelled) output.progress(ids); }
    };
    auto result=model.generate(prompt,limit,o.engine.maxDepth,s,control);
    output.done(uint32_t(prompt.size()),limit,r.cancelled,result.telemetry);
}

void run(const Options& o) {
    const auto& e=o.engine;
    auto d=Dimensions::from(ModelFiles(o.model,e.profile).header(Role::Core));
    require(!o.miniEnd || *o.miniEnd<d.vocab,"--mini-think-end-id outside vocabulary");
    Tokenizer tok(o.tokenizer);
    Qwen4Model model(o.model,e);
    Inbox inbox;
    std::cin.tie(nullptr);
    std::thread reader(&Inbox::read,&inbox);
    emit(@{@"event":@"ready",@"pid":@(getpid()),@"profile":e.profile==Profile::Mini ? @"mini" : @"v1",
           @"vocab":@(d.vocab),@"context":@(e.capacity),@"mtp":@(e.maxDepth),
           @"ram_cap_mb":@(e.ramCapBytes/1'000'000),@"prefix_cache":@(o.reuse)});
    while (auto r=inbox.next()) @autoreleasepool {
        try {
            handle(*r,o,tok,d,model);
        } catch (const std::invalid_argument& ex) {
            error(r->key,@"invalid_request",ex.what());
        } catch (const std::exception& ex) {
            error(r->key,@"server_error",ex.what());
        }
    }
    reader.join();
}
} // namespace

int main(int argc,char** argv) {
    @autoreleasepool {
        try {
            for (int i=1;i<argc;++i) {
                std::string_view f=argv[i];
                if (f=="--help" || f=="-h") {
                    std::cout<<R"(q4ios-server --model DIR [options]  (JSON lines on stdin and stdout)
  --profile v1|mini  --tokenizer FILE  --hot-ranking FILE  --ram-cap-mb MB  --guard-mb MiB
  --iphone18pro-profile  --context 1..131072 (v1 40960, mini 2048)
  --mtp 0..16  --ngram-draft 0..15  --io-split 1..8  --prefetch 0|1  --cold  --segmented 0|1
  --prefix-cache-dir DIR  --prefix-cache-max-mb MiB  --reuse-prefix
  --thinking-reserve N  --break-thinking-loops | --no-break-thinking-loops
  --moe-topk 1..8  --moe-adaptive-mass 0..1  --moe-adaptive-min-k 1..8
  --ple-mode full|zero|cache-only|top-freq-k|top-freq-N  --ple-top-k N
  --mini-think-end-id N (Mini tests only)
Commands: ping, tokenize_chat, generate, cancel (all with request_id), shutdown.
)";
                    return 0;
                }
            }
            run(options(argc,argv));
            return 0;
        } catch (const std::exception& ex) {
            std::cerr<<"q4ios-server: "<<ex.what()<<std::endl;
            return 1;
        }
    }
}
