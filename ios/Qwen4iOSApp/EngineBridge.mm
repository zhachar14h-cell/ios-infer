#import "EngineBridge.h"
#import <CommonCrypto/CommonDigest.h>
#import <TargetConditionals.h>
#if TARGET_OS_IOS
#import <UIKit/UIKit.h>
#endif
#include "q4ios/model.h"
#include "q4ios/tokenizer.h"
#ifdef Q4IOS_TESTING
#include "io_faults.h"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <fstream>
#include <unordered_map>

using namespace q4ios;
namespace fs=std::filesystem;
namespace {
constexpr uint64_t phoneGuardBytes = 512ull << 20;
constexpr uint64_t phoneCapBytes = 6'000'000'000;
constexpr uint64_t warningFloorBytes = 448'000'000;
constexpr double warningFloorMB = warningFloorBytes / 1e6;
constexpr double reduceFloorMB = 256.0;
constexpr double criticalFloorMB = 128.0;
constexpr size_t maxImageGrids = 256;

// Capture immutable inputs on the caller, then convert and tokenize on _queue.
struct ImageInputs;
using ChatEncoder = std::vector<uint32_t> (^)(const Tokenizer&, std::string_view effort, bool preserveThinking,
                                             std::string_view system, ImageInputs&);

NSString *text(std::string_view bytes) {
    if (bytes.empty()) return @"";
    return [[NSString alloc] initWithBytes:bytes.data() length:bytes.size() encoding:NSUTF8StringEncoding]
        ?: [[NSString alloc] initWithBytes:bytes.data() length:bytes.size() encoding:NSISOLatin1StringEncoding]
        ?: @"";
}
std::string utf8String(NSString *value) {
    NSData *data=[value dataUsingEncoding:NSUTF8StringEncoding allowLossyConversion:NO];
    if (!data && value.length) {
        // Repair only unpaired UTF-16 code units. Foundation can then encode
        // the intact BMP scalars and surrogate pairs in one pass.
        std::vector<unichar> units(value.length);
        [value getCharacters:units.data() range:NSMakeRange(0,units.size())];
        for (size_t i=0;i<units.size();++i) {
            if (CFStringIsSurrogateHighCharacter(units[i])) {
                if (i+1<units.size() && CFStringIsSurrogateLowCharacter(units[i+1])) {
                    ++i;
                    continue;
                }
            } else if (!CFStringIsSurrogateLowCharacter(units[i])) continue;
            units[i]=0xFFFD;
        }
        auto repaired=[NSString stringWithCharacters:units.data() length:units.size()];
        data=[repaired dataUsingEncoding:NSUTF8StringEncoding allowLossyConversion:NO];
    }
    if (!data.length) return {};
    return {static_cast<const char *>(data.bytes),data.length};
}
struct RequestCancelled {};
NSError *loadCancelledError() {
    return [NSError errorWithDomain:NSCocoaErrorDomain code:NSUserCancelledError
                          userInfo:@{NSLocalizedDescriptionKey:@"Load cancelled."}];
}
NSError *failure(NSString *reason) {
    if (!reason.length) reason=@"Unknown engine error";
    return [NSError errorWithDomain:@"Qwen4iOS" code:1
                          userInfo:@{NSLocalizedDescriptionKey:reason}];
}
Q4TurnProgress plainProgress(Q4Progress progress) {
    return ^(NSNumber *token, NSString *delta, BOOL, Q4TelemetrySnapshot *snapshot) {
        progress(token,delta,snapshot);
    };
}
// The C++ progress lambda borrows its surrounding request. Create the escaping
// block here so ARC retains the callback itself, even after generate returns.
void postProgress(Q4TurnProgress progress, NSNumber *token, NSString *delta, BOOL thinking,
                  Q4TelemetrySnapshot *snapshot) {
    dispatch_async(dispatch_get_main_queue(),^{ progress(token,delta,thinking,snapshot); });
}
NSString *thermalName(NSProcessInfoThermalState state) {
    switch (state) {
        case NSProcessInfoThermalStateNominal: return @"Nominal";
        case NSProcessInfoThermalStateFair: return @"Fair";
        case NSProcessInfoThermalStateSerious: return @"Serious";
        case NSProcessInfoThermalStateCritical: return @"Critical";
    }
    return @"Unknown";
}
} // namespace

#ifdef Q4IOS_TESTING
std::string q4ios::test::bridgeUtf8(NSString *value) { return utf8String(value); }
#endif

@interface Q4ModelFile ()
@property(nonatomic, readwrite, nullable) NSString *issue;
@end

@implementation Q4ModelFile
- (instancetype)initInFolder:(NSURL *)folder name:(NSString *)name role:(unsigned)role {
    if (!(self=[super init])) return nil;
    _name=name;
    auto url=[folder URLByAppendingPathComponent:name];
    auto attributes=[NSFileManager.defaultManager attributesOfItemAtPath:url.path error:nil];
    // An absent optional sidecar has no row in the inspection.
    if (!attributes && role==unsigned(Role::Visual)) return nil;
    _present=[attributes.fileType isEqualToString:NSFileTypeRegular];
    _bytes=attributes.fileSize;
    if (!_present) _issue=attributes ? @"Expected a regular file." : @"Missing file";
    else if (!role) {
        if (!_bytes || _bytes>32000000) _issue=@"Invalid tokenizer size";
    } else {
        Header h{};
        std::ifstream input(url.fileSystemRepresentation,std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(&h),sizeof(h))) _issue=@"Truncated header";
        else if (h.magic!=magic || h.version!=version || unsigned(h.role)!=role)
            _issue=@"Wrong magic, version or file role";
        else {
            _generation=[[NSUUID alloc] initWithUUIDBytes:h.generation.data()].UUIDString;
            if (h.fileBytes!=_bytes) _issue=@"Incomplete file";
        }
    }
    return self;
}
@end

@implementation Q4ModelInspection
- (instancetype)initWithFolder:(NSURL *)folder profile:(Profile)profile {
    if (!(self=[super init])) return nil;
    NSArray *names=@[@"resident_core.q4moe",@"routed_experts.q4moe",@"ple_layer2.q4moe",@"tokenizer.json"];
    NSMutableArray<Q4ModelFile *> *files=[NSMutableArray array];
    for (unsigned i=0;i<names.count;++i) {
        NSString *name=names[i];
        auto file=[[Q4ModelFile alloc] initInFolder:folder name:name role:i<3 ? i+1 : 0];
        [files addObject:file];
        if (!_issue && file.issue) _issue=[NSString stringWithFormat:@"%@ — %@",name,file.issue];
    }
    _generationsMatch=[files[0].generation isEqualToString:files[1].generation] &&
                      [files[0].generation isEqualToString:files[2].generation];
    if (!_issue && !_generationsMatch) _issue=@"Generation UUID mismatch. Copy all three packs together.";
    auto visual=[[Q4ModelFile alloc] initInFolder:folder name:@"visual_encoder.q4moe" role:unsigned(Role::Visual)];
    if (visual) {
        [files addObject:visual];
        if (!visual.issue && files[0].generation && ![visual.generation isEqualToString:files[0].generation])
            visual.issue=@"Visual encoder generation UUID does not match the text model.";
    }
    _files=[files copy];
    if (!_issue) {
        try {
            // Also verify the exact directory schema, dimensions, revision,
            // rank permutation, offsets and extents without paging in weights.
            ModelFiles modelFiles(folder.fileSystemRepresentation,profile);
            _visionReady=visual && !visual.issue && modelFiles.hasVisual();
            if (visual && !_visionReady && !visual.issue) {
                auto issue=modelFiles.visualIssue();
                visual.issue=issue.empty() ? @"Visual encoder verification failed." : text(issue);
            }
        } catch (const std::exception& e) {
            _issue=text(e.what());
            if (!_issue.length) _issue=@"Model verification failed";
        }
    }
    _ready=!_issue;
    return self;
}
@end

@implementation Q4GenerationOptions
- (instancetype)init {
    if ((self=[super init])) {
        _depth=2;
        _ngramDraftDepth=3;
        _maxTokens=512;
        _contextLength=baseContextCapacity;
        _reusePrefix=YES;
        _greedy=YES;
        _prefetch=YES;
        _temperature=1;
        _topP=.95;
        _topK=20;
        _seed=42;
        _reasoningEffort=@"off";
        _preserveThinking=YES;
        _thinkingReserve=96;
        _breakThinkingLoops=YES;
#ifdef Q4IOS_TESTING
        _miniThinkEnd=Tokenizer::thinkEnd;
#endif
    }
    return self;
}
@end

@implementation Q4ChatTurn
- (instancetype)initWithUser:(NSString *)user assistant:(NSString *)assistant reasoning:(NSString *)reasoning {
    return [self initWithUser:user assistant:assistant reasoning:reasoning images:@[]];
}
- (instancetype)initWithUser:(NSString *)user assistant:(NSString *)assistant reasoning:(NSString *)reasoning
                      images:(NSArray<NSData *> *)images {
    if ((self=[super init])) {
        _user=[user copy];
        _assistant=[assistant copy];
        _reasoning=[reasoning copy];
        _images=[[NSArray alloc] initWithArray:images copyItems:YES];
    }
    return self;
}
@end

@implementation Q4TelemetrySnapshot
- (instancetype)initWithStats:(const RooflineTelemetry&)t thermal:(NSProcessInfoThermalState)thermal {
    if (!(self=[super init])) return nil;
    const auto& phase=t.emitted ? t.decode : t.prefill;
    _depth=t.depth;
    _contextLimit=t.capacity;
    _allocatedContext=t.allocatedCapacity;
    _contextTokens=t.contextTokens;
    _reusedTokens=t.reusedTokens;
    _emitted=t.emitted;
    _accepted=t.accepted;
    _hotSlots=phase.hotSlots;
    _decodeTokPerSec=t.decode.tokPerSec;
    _prefillTokPerSec=t.prefill.tokPerSec;
    _meanAccepted=t.meanAccepted;
    _hotPct=phase.hotPct;
    _prefetchHitPct=t.decode.prefetchPct;
    _effectiveNVMeGBs=phase.effectiveGBs;
    _footprintMB=phase.footprintMB;
    _capMB=t.capMB ?: phoneCapBytes/1e6;
    _hostOverheadMsPerTok=phase.hostOverheadMsPerTok;
    if (t.availableMB>=0) _availableMB=@(t.availableMB);
    if (t.decode.adjustedTokPerSec>0) _adjustedPct=@(t.decode.adjustedPct);
    _thermalState=thermalName(thermal);
    return self;
}
@end

namespace {
struct Engine {
    std::unique_ptr<Qwen4Model> model;
    std::unique_ptr<Tokenizer> tokenizer;
    std::unordered_map<uint64_t,ImageGrid> imageGrids;
    Profile profile=Profile::V1;
    NSString *generation=nil;
    RooflineTelemetry stats;
    void clear() {
        model.reset();
        tokenizer.reset();
        imageGrids.clear();
        generation=nil;
        stats={};
    }
    void releaseHotExperts() {
        if (!model) return;
        try {
            model->releaseHotExperts();
            stats.decode.hotSlots=stats.prefill.hotSlots=0;
        } catch (const std::exception& e) {
            NSLog(@"Qwen4 pool release failed: %s",e.what());
        }
    }
};

std::span<const uint8_t> imageBytes(NSData *data) {
    return {static_cast<const uint8_t *>(data.bytes),data.length};
}

uint64_t imageHash(NSData *data) {
    CC_SHA256_CTX state;
    CC_SHA256_Init(&state);
    auto bytes=imageBytes(data);
    while (!bytes.empty()) {
        auto size=CC_LONG(std::min<size_t>(bytes.size(),UINT32_MAX));
        CC_SHA256_Update(&state,bytes.data(),size);
        bytes=bytes.subspan(size);
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest,&state);
    uint64_t value;
    std::memcpy(&value,digest,sizeof(value));
    return CFSwapInt64BigToHost(value);
}

// Only the grids outlive the request. Repeated images share a single ViT pass.
struct ImageInputs {
    struct Source {
        NSData *data=nil;
        size_t uses=0;
        EncodedImage encoded;
    };
    Engine& engine;
    const GenerationControl& control;
    std::unordered_map<uint64_t,Source> sources;
    std::vector<ImageGrid> grids;
    std::vector<VisualAttachment> attachments;

    ImageInputs(Engine& engine,const GenerationControl& control) : engine(engine),control(control) {}

    const EncodedImage& encode(Source& source) {
        if (source.encoded.embeddings.empty()) {
            if (control.cancelled()) throw RequestCancelled{};
            source.encoded=engine.model->encodeImageData(imageBytes(source.data));
            if (control.cancelled()) throw RequestCancelled{};
        }
        return source.encoded;
    }

    std::vector<ImageGrid> add(NSArray<NSData *> *images) {
        if (!images.count) return {};
        if (!engine.model->hasVision()) {
            auto issue=engine.model->visualIssue();
            throw std::runtime_error(issue.empty() ? "Missing visual_encoder.q4moe. Install the matching vision pack."
                                                   : "Cannot use visual_encoder.q4moe ("+issue+")");
        }
        auto start=grids.size();
        auto& cache=engine.imageGrids;
        for (NSData *data in images) {
            if (control.cancelled()) throw RequestCancelled{};
            auto hash=imageHash(data);
            auto& source=sources[hash];
            source.data=data;
            ++source.uses;
            auto it=cache.find(hash);
            if (it==cache.end()) {
                const auto& image=encode(source);
                if (cache.size()>=maxImageGrids) cache.erase(cache.begin());
                it=cache.emplace(hash,ImageGrid{image.t,image.h,image.w}).first;
            }
            auto grid=it->second;
            grids.push_back(grid);
            attachments.push_back({0,grid.t,grid.h,grid.w,hash,{}});
        }
        return {grids.begin()+start,grids.end()};
    }

    void locate(std::span<const uint32_t> rawPrompt) {
        if (grids.empty()) return;
        // encodeImageData produces a single frame per still image.
        auto offsets=Tokenizer::findVisualRuns(rawPrompt,grids);
        for (size_t i=0;i<attachments.size();++i) attachments[i].tokenOffset=offsets.at(i);
    }

    void attachEmbeddings(std::span<const uint32_t> prompt) {
        if (attachments.empty()) return;
        // Session prefill maintains draft state even at decode depth zero.
        constexpr bool needDraft=true;
        size_t covered=0;
        if (control.reusePrefix && engine.model->canReusePrefix(prompt,attachments,needDraft)) {
            // A match requires every descriptor in the saved prefix. Find the
            // shortest matching list, excluding any new images in the suffix.
            size_t end=attachments.size();
            while (covered<end) {
                size_t mid=(covered+end)/2;
                if (engine.model->canReusePrefix(prompt,std::span(attachments).first(mid),needDraft))
                    end=mid;
                else covered=mid+1;
            }
        }
        for (size_t i=0;i<attachments.size();++i) {
            auto& v=attachments[i];
            auto& source=sources.at(v.contentHash);
            --source.uses;
            if (i<covered) continue;
            encode(source);
            if (source.uses) v.embeddings=source.encoded.embeddings;
            else v.embeddings=std::move(source.encoded.embeddings);
        }
    }
};

NSURL *exportBenchmark(NSURL *documents,const Engine& engine,Q4TelemetrySnapshot *snapshot,NSError **error) {
    auto json=engine.stats.json();
    auto data=[NSData dataWithBytes:json.data() length:json.size()];
    NSMutableDictionary *fields=[NSJSONSerialization JSONObjectWithData:data
                                  options:NSJSONReadingMutableContainers error:error];
    if (!fields) return nil;
    auto clock=[NSISO8601DateFormatter new];
    clock.formatOptions=NSISO8601DateFormatWithInternetDateTime | NSISO8601DateFormatWithFractionalSeconds;
    auto stamp=[clock stringFromDate:NSDate.date];
    fields[@"timestamp"]=stamp;
    fields[@"benchmark"]=@"standard-warm-v1";
    fields[@"generation_uuid"]=engine.generation;
    fields[@"thermal_state"]=snapshot.thermalState;
    fields[@"os_proc_available_memory_mb"]=snapshot.availableMB ?: NSNull.null;
    fields[@"requested_mtp"]=@2;
    data=[NSJSONSerialization dataWithJSONObject:fields options:NSJSONWritingPrettyPrinted|NSJSONWritingSortedKeys
                                          error:error];
    auto folder=[documents URLByAppendingPathComponent:@"benchmarks" isDirectory:YES];
    if (!data || ![NSFileManager.defaultManager createDirectoryAtURL:folder
                  withIntermediateDirectories:YES attributes:nil error:error]) return nil;
    auto safe=[stamp stringByReplacingOccurrencesOfString:@":" withString:@"-"];
    auto name=[NSString stringWithFormat:@"roofline-%@-%@.json",safe,NSUUID.UUID.UUIDString];
    auto url=[folder URLByAppendingPathComponent:name];
    return [data writeToURL:url options:NSDataWritingAtomic error:error] ? url : nil;
}

Sampling chatSampling(std::string_view effort,uint64_t seed,uint32_t reserve=0) {
    bool thinking=effort!="off";
    Sampling s;
    s.greedy=false;
    s.temperature=thinking ? 1.0 : 0.7;
    s.topP=thinking ? 0.95 : 0.80;
    s.topK=20;
    s.presencePenalty=thinking ? 0.0 : 1.5;
    s.ngramDraftDepth=3;
    s.seed=seed;
    s.thinkingAnswerReserve=reserve;
    s.breakThinkingLoops=thinking;
    return s;
}

struct BenchmarkTurn {
    NSString *identifier, *label;
    std::string_view effort;
    const char *prompt;
    uint64_t seed;
    uint32_t maxTokens, reserve;
    Sampling sampling=chatSampling(effort,seed,reserve);
    RooflineTelemetry telemetry{};
    uint64_t promptTokens=0, thinkingTokens=0, answerTokens=0;
    double ttftMs=0, wallMs=0;
    NSString *outputHash=nil, *preview=nil;
};
using BenchmarkTurns=std::array<BenchmarkTurn,4>;

BenchmarkTurns chatBenchmarkTurns() {
    return {{
        {@"en_tech_code",@"Turn 1/4 · EN Tech & Code","off",
         "We are building an offline iOS Metal inference app for a 35B sparse MoE transformer "
         "(256 routed experts per layer, top-8 active) under a strict 6,000 MB memory budget with a "
         "512 MiB Jetsam safety guard. Resident core weights stay in unified memory while cold routed "
         "experts stream from NVMe flash via positional pread into a CLOCK hot cache. Explain the two "
         "main latency bottlenecks during prefill and speculative B=3 decode, and write a compact C++20 "
         "helper struct that tracks sliding-window hot-cache hit rate.",
         202601,64,0},
        {@"zh_multiturn_reuse",@"Turn 2/4 · ZH Follow-up (Prefix Reuse)","off",
         "基于上面的架构分析，如果用户在手机上进行多轮中英文混合技术对话，请用中文总结三条最关键的工程优化原则，"
         "分别说明前缀 KV 与状态缓存复用、多语种高频词嵌入缓存以及后台异步预取各自解决什么问题。",
         202602,64,0},
        {@"bilingual_thinking_switch",@"Turn 3/4 · Bilingual Reasoning (Low)","low",
         "继续定量核算一下：假设模型共 40 层 MoE、每层激活 8 个路由专家，单个专家量化后占 320 KB。"
         "当解码阶段热专家命中率从 74.3% 提升到 76.3% 且有效闪存读取带宽为 4.5 GB/s 时，"
         "请先推理计算每生成一个 token 减少的闪存字节数与理论 I/O 耗时，再给出结论。",
         202603,96,32},
        {@"thinking_multiturn_reuse",@"Turn 4/4 · Reasoning Follow-up (Prefix Reuse)","low",
         "如果在此基础上开启 B=3 投机采样，平均每步验证通过 1.4 个草稿 token，"
         "请简短推算单步摊销后的每 token Metal 命令提交开销会发生什么变化。",
         202604,64,24}
    }};
}

NSString *tokenDigest(std::span<const uint32_t> tokens) {
    // All supported Apple targets store uint32_t in the report's little-endian order.
    static_assert(std::endian::native==std::endian::little);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(tokens.data(),CC_LONG(tokens.size_bytes()),digest);
    auto hex=[NSMutableString stringWithCapacity:2*sizeof(digest)];
    for (auto byte:digest) [hex appendFormat:@"%02x",byte];
    return hex;
}

NSString *outputPreview(std::string_view bytes) {
    NSString *value=text(bytes);
    NSUInteger end=0;
    for (unsigned i=0;i<120 && end<value.length;++i)
        end=NSMaxRange([value rangeOfComposedCharacterSequenceAtIndex:end]);
    return [value substringToIndex:end];
}

ChatTurn recordReply(BenchmarkTurn& turn,const Generation& result,const Tokenizer& tokenizer) {
    turn.telemetry=result.telemetry;
    turn.outputHash=tokenDigest(result.tokens);
    ChatTurn reply{turn.prompt,{},{},{}};
    std::string pending;
    bool inThinking=turn.effort!="off";
    for (auto token:result.tokens) {
        if (inThinking && token==Tokenizer::thinkEnd) {
            inThinking=false;
            pending.clear();
            continue;
        }
        ++(inThinking ? turn.thinkingTokens : turn.answerTokens);
        (inThinking ? reply.reasoning : reply.assistant)+=tokenizer.decodePiece(token,pending);
    }
    turn.preview=outputPreview(reply.assistant.empty() ? reply.reasoning : reply.assistant);
    return reply;
}

RooflinePhase aggregatePhase(const BenchmarkTurns& turns,RooflinePhase RooflineTelemetry::*phase) {
    RooflinePhase p;
    double busySeconds=0, serialSec=0, adjustedSec=0;
    bool hasPlan=phase==&RooflineTelemetry::decode;
    for (const auto& turn:turns) {
        const auto& v=turn.telemetry.*phase;
        p.tokens+=v.tokens;
        p.seconds+=v.seconds;
        p.targetCalls+=v.targetCalls;
        p.commands+=v.commands;
        p.diskReadBytes+=v.diskReadBytes;
        p.routes+=v.routes;
        p.entropySum+=v.entropySum;
        p.top1Sum+=v.top1Sum;
        p.predictions+=v.predictions;
        p.useful+=v.useful;
        p.onTime+=v.onTime;
        p.readBytes+=v.readBytes;
        p.demandRecords+=v.demandRecords;
        p.hotRecords+=v.hotRecords;
        p.dynamicHits+=v.dynamicHits;
        p.promotions+=v.promotions;
        p.evictions+=v.evictions;
        p.ple.hits+=v.ple.hits;
        p.ple.misses+=v.ple.misses;
        p.ple.diskBytes+=v.ple.diskBytes;
        p.hotSlots=v.hotSlots;
        p.footprintMB=v.footprintMB;
        p.residentMB=v.residentMB;

        // Recover total work and time before recomputing rates across unequal turns.
        p.coldBytesPerTok+=v.tokens*v.coldBytesPerTok;
        p.gpuMsPerTok+=v.tokens*v.gpuMsPerTok;
        p.exposedIoMsPerTok+=v.tokens*v.exposedIoMsPerTok;
        if (v.effectiveGBs>0) busySeconds+=v.readBytes/1e9/v.effectiveGBs;
        if (hasPlan && v.tokens) {
            hasPlan=v.serialTokPerSec>0 && v.adjustedTokPerSec>0;
            if (hasPlan) {
                serialSec+=v.tokens/v.serialTokPerSec;
                adjustedSec+=v.tokens/v.adjustedTokPerSec;
            }
        }
    }
    p.tokPerSec=p.tokens && p.seconds>0 ? p.tokens/p.seconds : 0;
    p.diskGBs=p.seconds>0 ? p.diskReadBytes/1e9/p.seconds : 0;
    p.effectiveGBs=busySeconds>0 ? p.readBytes/1e9/busySeconds : 0;
    p.prefetchPct=p.predictions ? 100.0*p.useful/p.predictions : 0;
    p.hotPct=p.demandRecords ? 100.0*p.hotRecords/p.demandRecords : 0;
    if (p.tokens) {
        p.coldBytesPerTok/=p.tokens;
        p.gpuMsPerTok/=p.tokens;
        p.exposedIoMsPerTok/=p.tokens;
        p.wallMsPerTok=p.seconds*1000.0/p.tokens;
    }
    p.hostOverheadMsPerTok=p.wallMsPerTok-p.gpuMsPerTok-p.exposedIoMsPerTok;
    p.hostOverheadPct=p.wallMsPerTok>0 ? 100.0*p.hostOverheadMsPerTok/p.wallMsPerTok : 0;
    if (hasPlan && serialSec>0 && adjustedSec>0 && p.seconds>0) {
        p.serialTokPerSec=p.tokens/serialSec;
        p.adjustedTokPerSec=p.tokens/adjustedSec;
        p.serialPct=100.0*serialSec/p.seconds;
        p.adjustedPct=100.0*adjustedSec/p.seconds;
    }
    return p;
}

RooflineTelemetry aggregateChat(const BenchmarkTurns& turns) {
    // Keep the final configuration, buffer sizes and headroom sample.
    auto agg=turns.back().telemetry;
    agg.prefill=aggregatePhase(turns,&RooflineTelemetry::prefill);
    agg.decode=aggregatePhase(turns,&RooflineTelemetry::decode);
    for (size_t i=0;i+1<turns.size();++i) {
        const auto& t=turns[i].telemetry;
        agg.contextTokens=std::max(agg.contextTokens,t.contextTokens);
        agg.reusedTokens+=t.reusedTokens;
        agg.emitted+=t.emitted;
        agg.steps+=t.steps;
        agg.proposed+=t.proposed;
        agg.accepted+=t.accepted;
        agg.rejected+=t.rejected;
        agg.verified+=t.verified;
        agg.rebased+=t.rebased;
        agg.ngramProposed+=t.ngramProposed;
        agg.ngramAccepted+=t.ngramAccepted;
        agg.truncatedRounds+=t.truncatedRounds;
        agg.truncatedRows+=t.truncatedRows;
        agg.specColdRecords+=t.specColdRecords;
        agg.specColdSaved+=t.specColdSaved;
        agg.shortlistHeads+=t.shortlistHeads;
        agg.shortlistRows+=t.shortlistRows;
        agg.resizeSeconds+=t.resizeSeconds;
        agg.peakRssMB=std::max(agg.peakRssMB,t.peakRssMB);
        agg.peakFootprintMB=std::max(agg.peakFootprintMB,t.peakFootprintMB);
        if (t.minAvailableMB>=0 && (agg.minAvailableMB<0 || t.minAvailableMB<agg.minAvailableMB))
            agg.minAvailableMB=t.minAvailableMB;
    }
    agg.meanAccepted=agg.steps ? double(agg.accepted)/agg.steps : 0;
    agg.meanProgress=1.0+agg.meanAccepted;
    agg.b1TokPerSec=agg.mtpTokPerSec=0;
    (agg.proposed || agg.depth ? agg.mtpTokPerSec : agg.b1TokPerSec)=agg.decode.tokPerSec;
    return agg;
}

NSMutableDictionary *telemetryFields(const RooflineTelemetry& stats,NSError **error) {
    auto json=stats.json();
    auto data=[NSData dataWithBytes:json.data() length:json.size()];
    return [NSJSONSerialization JSONObjectWithData:data options:NSJSONReadingMutableContainers error:error];
}

NSURL *exportChatBenchmark(NSURL *documents,const Engine& engine,Q4TelemetrySnapshot *snapshot,
                           const BenchmarkTurns& turns,NSError **error) {
    auto fields=telemetryFields(engine.stats,error);
    if (!fields) return nil;
    auto rows=[NSMutableArray arrayWithCapacity:turns.size()];
    double totalWallSeconds=0;
    for (const auto& turn:turns) {
        const auto& t=turn.telemetry;
        auto telemetry=telemetryFields(t,error);
        if (!telemetry) return nil;
        const auto& s=turn.sampling;
        auto sampling=@{@"greedy":@(s.greedy), @"temperature":@(s.temperature), @"top_p":@(s.topP),
                        @"top_k":@(s.topK), @"presence_penalty":@(s.presencePenalty), @"seed":@(s.seed),
                        @"ngram_draft_depth":@(s.ngramDraftDepth), @"max_tokens":@(turn.maxTokens),
                        @"thinking_answer_reserve":@(s.thinkingAnswerReserve),
                        @"break_thinking_loops":@(s.breakThinkingLoops)};
        [rows addObject:@{@"id":turn.identifier, @"label":turn.label, @"effort":text(turn.effort),
                          @"sampling":sampling, @"prompt_tokens":@(turn.promptTokens),
                          @"new_prefill_tokens":@(t.prefill.tokens), @"reused_tokens":@(t.reusedTokens),
                          @"emitted_tokens":@(t.emitted), @"thinking_tokens":@(turn.thinkingTokens),
                          @"answer_tokens":@(turn.answerTokens), @"ttft_ms":@(turn.ttftMs),
                          @"wall_ms":@(turn.wallMs), @"output_sha256":turn.outputHash,
                          @"output_preview":turn.preview, @"telemetry":telemetry}];
        totalWallSeconds+=turn.wallMs/1000.0;
    }
    auto clock=[NSISO8601DateFormatter new];
    clock.formatOptions=NSISO8601DateFormatWithInternetDateTime | NSISO8601DateFormatWithFractionalSeconds;
    auto stamp=[clock stringFromDate:NSDate.date];
    fields[@"benchmark"]=@"chat-realistic-v1";
    fields[@"timestamp"]=stamp;
    fields[@"generation_uuid"]=engine.generation;
    fields[@"thermal_state"]=snapshot.thermalState;
    fields[@"os_proc_available_memory_mb"]=snapshot.availableMB ?: NSNull.null;
    fields[@"requested_mtp"]=@2;
    fields[@"turn_count"]=@(turns.size());
    fields[@"wall_seconds"]=@(totalWallSeconds);
    fields[@"cold_ttft_ms"]=@(turns[0].ttftMs);
    fields[@"followup_reuse_ttft_ms"]=@(turns[1].ttftMs);
    fields[@"thinking_switch_ttft_ms"]=@(turns[2].ttftMs);
    fields[@"thinking_reuse_ttft_ms"]=@(turns[3].ttftMs);
    fields[@"turns"]=rows;
    auto data=[NSJSONSerialization dataWithJSONObject:fields options:NSJSONWritingPrettyPrinted|NSJSONWritingSortedKeys
                                               error:error];
    auto folder=[documents URLByAppendingPathComponent:@"benchmarks" isDirectory:YES];
    if (!data || ![NSFileManager.defaultManager createDirectoryAtURL:folder
                  withIntermediateDirectories:YES attributes:nil error:error]) return nil;
    auto safe=[stamp stringByReplacingOccurrencesOfString:@":" withString:@"-"];
    auto name=[NSString stringWithFormat:@"chat-bench-%@-%@.json",safe,NSUUID.UUID.UUIDString];
    auto url=[folder URLByAppendingPathComponent:name];
    return [data writeToURL:url options:NSDataWritingAtomic error:error] ? url : nil;
}
} // namespace

@implementation Q4EngineBridge {
    dispatch_queue_t _queue;
    std::shared_ptr<Engine> _engine;
    std::shared_ptr<GpuGate> _gpuGate;
    std::atomic<uint64_t> _epoch;
    std::atomic<bool> _warning, _discardSnapshot;
    std::atomic<bool> _background;
    std::atomic<NSProcessInfoThermalState> _thermal;
#ifdef Q4IOS_TESTING
    uint64_t (^_memory)(void);
#endif
}

- (instancetype)init {
    if (!(self=[super init])) return nil;
    auto attr=dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,QOS_CLASS_USER_INTERACTIVE,0);
    _queue=dispatch_queue_create("org.qwen4ios.inference",attr);
    _engine=std::make_shared<Engine>();
    _gpuGate=std::make_shared<GpuGate>();
    _background.store(false);
    _thermal=NSProcessInfo.processInfo.thermalState;
    auto center=NSNotificationCenter.defaultCenter;
    [center addObserver:self selector:@selector(thermalChanged:)
                   name:NSProcessInfoThermalStateDidChangeNotification object:nil];
#if TARGET_OS_IOS
    [center addObserver:self selector:@selector(memoryWarning:)
                   name:UIApplicationDidReceiveMemoryWarningNotification object:nil];
    [center addObserver:self selector:@selector(didEnterBackground:)
                   name:UIApplicationDidEnterBackgroundNotification object:nil];
    [center addObserver:self selector:@selector(willEnterForeground:)
                   name:UIApplicationWillEnterForegroundNotification object:nil];
    [center addObserver:self selector:@selector(willEnterForeground:)
                   name:UIApplicationDidBecomeActiveNotification object:nil];
#endif
    return self;
}
- (void)dealloc {
    [NSNotificationCenter.defaultCenter removeObserver:self];
    // The last Swift owner may disappear on the main thread. Destruction
    // joins the I/O workers and must run on the engine queue as well.
    auto engine=std::move(_engine);
    dispatch_async(_queue,^{ engine->clear(); });
}
- (void)enqueue:(dispatch_block_t)work {
    dispatch_async(_queue,^{
        @autoreleasepool {
#ifdef Q4IOS_TESTING
            // The Phase 2 injection point is thread-local. A GCD queue can
            // change threads between requests, so scope it to each job.
            auto previous=std::move(test::availableMemory);
            if (self->_memory) test::availableMemory=[memory=self->_memory]{return memory();};
#endif
            work();
#ifdef Q4IOS_TESTING
            test::availableMemory=std::move(previous);
#endif
        }
    });
}
- (void)cancel { ++_epoch; }
- (void)drainForBackground {
    _background.store(true);
    [self cancel];
    // Close the gate and retire all committed buffers before returning to UIKit.
    // The inference queue may still be encoding the next layer.
    _gpuGate->suspendAndDrain();
#if TARGET_OS_IOS
    // UIKit invokes expiration on main. The queue's normal completion also
    // runs there, and only the first path to claim the identifier can end it.
    auto task=std::make_shared<std::atomic<UIBackgroundTaskIdentifier>>(UIBackgroundTaskInvalid);
    dispatch_block_t finish=^{
        auto identifier=task->exchange(UIBackgroundTaskInvalid);
        if (identifier!=UIBackgroundTaskInvalid)
            [UIApplication.sharedApplication endBackgroundTask:identifier];
    };
    task->store([UIApplication.sharedApplication beginBackgroundTaskWithName:@"Qwen4Drain"
                                                          expirationHandler:finish]);
#endif
    // This job runs after generate/resize has retired its Metal and I/O work.
    [self enqueue:^{
        if (self->_background.load()) self->_engine->releaseHotExperts();
#if TARGET_OS_IOS
        dispatch_async(dispatch_get_main_queue(),finish);
#endif
    }];
}
- (void)didEnterBackground:(NSNotification *)notification { [self drainForBackground]; }
- (void)willEnterForeground:(NSNotification *)notification {
    _background.store(false);
    _gpuGate->resume();
}
- (BOOL)consumeConfirmedWarning:(std::atomic<bool>&)flag {
    if (!flag.exchange(false)) return NO;
    if (auto bytes=availableMemory(); bytes && *bytes>=warningFloorBytes) return NO;
    return YES;
}
- (void)releaseIfIdle {
    [self enqueue:^{
        if (!self->_engine->model) return;
        if ([self consumeConfirmedWarning:self->_discardSnapshot]) {
            try { self->_engine->model->resetCache(); }
            catch (const std::exception& e) { NSLog(@"Qwen4 cache reset failed: %s",e.what()); }
        }
        if ([self consumeConfirmedWarning:self->_warning]) self->_engine->releaseHotExperts();
    }];
}
- (void)memoryWarning:(NSNotification *)notification {
    _discardSnapshot=true;
    _warning=true;
    [self releaseIfIdle];
}
- (void)setThermal:(NSProcessInfoThermalState)state {
    _thermal=state;
}
- (void)thermalChanged:(NSNotification *)notification {
    [self setThermal:NSProcessInfo.processInfo.thermalState];
}

- (void)inspectFolder:(NSURL *)folder completion:(void (^)(Q4ModelInspection *))completion {
    [self enqueue:^{
        auto result=[[Q4ModelInspection alloc] initWithFolder:folder profile:self->_engine->profile];
        dispatch_async(dispatch_get_main_queue(),^{ completion(result); });
    }];
}
- (void)unloadWithCompletion:(void (^)(void))completion {
    [self cancel];
    [self enqueue:^{
        self->_engine->clear();
        dispatch_async(dispatch_get_main_queue(),completion);
    }];
}
- (void)clearContextWithCompletion:(void (^)(void))completion {
    [self enqueue:^{
        auto& engine=*self->_engine;
        engine.imageGrids.clear();
        if (engine.model) {
            try {
                engine.model->resetCache();
            } catch (const std::exception& e) {
                NSLog(@"Qwen4 cache reset failed: %s",e.what());
            }
            auto& stats=engine.stats;
            auto limit=stats.capacity;
            auto hot=(stats.emitted ? stats.decode : stats.prefill).hotSlots;
            stats={};
            stats.capacity=limit;
            stats.allocatedCapacity=engine.model->allocatedCapacity();
            stats.prefill.hotSlots=hot;
        }
        dispatch_async(dispatch_get_main_queue(),completion);
    }];
}
- (void)loadFolder:(NSURL *)folder completion:(void (^)(NSError *))completion {
    auto request=++_epoch;
    bool background=_background.load();
    [self enqueue:^{
        auto& engine=*self->_engine;
        auto checkRequest=[&] {
            if (background || self->_background.load() || request!=self->_epoch)
                throw RequestCancelled{};
        };
        NSError *error=nil;
        try {
            checkRequest();
            engine.clear();
            self->_warning.store(false);
            self->_discardSnapshot.store(false);
            auto inspection=[[Q4ModelInspection alloc] initWithFolder:folder profile:engine.profile];
            if (!inspection.ready) throw std::runtime_error(utf8String(inspection.issue));
            const uint64_t loadGuard = engine.profile==Profile::V1 ? phoneGuardBytes : (128ull<<20);
            if (auto bytes=availableMemory(); bytes && *bytes<inspection.files[0].bytes+loadGuard)
                throw std::runtime_error("Insufficient Jetsam headroom to load the resident core.");
            checkRequest();
            fs::path root(folder.fileSystemRepresentation);
            auto tokenizer=std::make_unique<Tokenizer>(root/"tokenizer.json");
            ModelOptions options;
            options.profile=engine.profile;
            options.capacity=maxContextCapacity;
            options.gpuGate=self->_gpuGate;
            if (engine.profile==Profile::V1) {
                options.ramCapBytes=phoneCapBytes;
                options.guardBytes=phoneGuardBytes;
            }
            options.iphone18Pro=true;
            auto uuid=inspection.files[0].generation;
            checkRequest();
            // Model construction performs a second check including fixed
            // arenas before the first core allocation. MetalContext tries the
            // bundle's default.metallib, then a sibling library, then MSL.
            auto model=std::make_unique<Qwen4Model>(root,std::move(options));
            checkRequest();
            engine.model=std::move(model);
            engine.stats.capacity=32768;
            engine.stats.allocatedCapacity=engine.model->allocatedCapacity();
            engine.tokenizer=std::move(tokenizer);
            engine.generation=uuid;
        } catch (const RequestCancelled&) { error=loadCancelledError(); }
        catch (const GpuSubmissionAborted&) { error=loadCancelledError(); }
        catch (const std::exception& e) { error=failure(text(e.what())); }
        dispatch_async(dispatch_get_main_queue(),^{ completion(error); });
    }];
}
- (void)readTelemetry:(void (^)(Q4TelemetrySnapshot *))completion {
    [self enqueue:^{
        auto t=self->_engine->stats;
        if (self->_engine->model) t.allocatedCapacity=self->_engine->model->allocatedCapacity();
        if (auto bytes=availableMemory()) t.availableMB=*bytes/1e6;
        try { (t.emitted ? t.decode : t.prefill).footprintMB=physicalFootprintMB(); }
        catch (const std::exception&) { /* Keep the last good sample. */ }
        auto snap=[[Q4TelemetrySnapshot alloc] initWithStats:t thermal:self->_thermal.load()];
        dispatch_async(dispatch_get_main_queue(),^{ completion(snap); });
    }];
}

// Each generation starts with fresh edge detection for thermal and memory pressure.
- (void)configurePressure:(GenerationControl&)control {
    control.memoryWarning=[self] { return bool([self consumeConfirmedWarning:self->_discardSnapshot]); };
    control.interruptFill=[self,&control] {
        if (control.cancelled()) return true;
        if (![self consumeConfirmedWarning:self->_warning]) return false;
        self->_warning.store(true);
        return true;
    };
    control.pressure=[self,previous=NSProcessInfoThermalStateNominal,low=false](double available) mutable {
        bool warning=self->_warning.exchange(false);
        if (warning && available>=warningFloorMB) {
            if (auto bytes=availableMemory(); bytes && *bytes>=warningFloorBytes) warning=false;
        }
        bool falling=!low && available>=0 && available<reduceFloorMB;
        low=available>=0 && available<reduceFloorMB;
        if (low && available<criticalFloorMB) return Pressure::Critical;
        if (warning || falling) return Pressure::Reduce;
        // Let a simultaneous memory action run first without losing the thermal transition.
        auto state=self->_thermal.load();
        bool rising=state>previous && state==NSProcessInfoThermalStateCritical;
        previous=state;
        return rising ? Pressure::ThermalCritical : Pressure::Normal;
    };
}

- (void)runMessages:(ChatEncoder)encodeChat raw:(NSArray<NSNumber *> *)raw
            options:(Q4GenerationOptions *)options documents:(NSURL *)documents
           progress:(Q4TurnProgress)progress completion:(Q4Completion)completion {
    // Capture the settings and request epoch at enqueue time. Stop cannot
    // be lost if the UI presses it before this job gets its first timeslice.
    auto request=_epoch.load();
    bool background=_background.load();
    auto depth=options.depth, limit=options.maxTokens;
    auto contextLength=documents ? baseContextCapacity : options.contextLength;
    bool reusePrefix=options.reusePrefix && !documents && !raw;
    bool prefetch=options.prefetch;
    NSString *effortValue=[options.reasoningEffort copy];
    NSString *systemPrompt=[options.systemPrompt copy];
    bool preserveThinking=options.preserveThinking;
#ifdef Q4IOS_TESTING
    auto miniThinkEnd=options.miniThinkEnd;
#endif
    Sampling sampling;
    sampling.ngramDraftDepth=options.ngramDraftDepth;
    sampling.greedy=options.greedy;
    sampling.temperature=options.temperature;
    sampling.topP=options.topP;
    sampling.topK=options.topK;
    sampling.presencePenalty=options.presencePenalty;
    sampling.seed=options.seed;
    sampling.thinkingAnswerReserve=options.thinkingReserve;
    sampling.breakThinkingLoops=options.breakThinkingLoops;
    [self enqueue:^{
        GenerationControl control;
        control.cancelled=[&] { return background || self->_background.load() || request!=self->_epoch; };
        if (control.cancelled()) {
            dispatch_async(dispatch_get_main_queue(),^{ completion(nil,nil,YES,nil); });
            return;
        }
        auto& engine=*self->_engine;
        Q4TelemetrySnapshot *final=nil;
        NSURL *report=nil;
        NSError *error=nil;
        BOOL cancelled=NO;
        std::optional<RooflineTelemetry> lastProgress;
        try {
            auto effort=utf8String(effortValue);
            Tokenizer::validateEffort(effort);
            if (!engine.model) throw std::runtime_error("Load a model first.");
            if (!contextLength || contextLength>maxContextCapacity)
                throw std::invalid_argument("Choose a context length from 1 to 131,072 tokens.");
            auto activeThinkEnd=Tokenizer::thinkEnd;
            std::vector<uint32_t> prompt;
            ImageInputs images(engine,control);
            if (documents) {
                auto vocab=engine.profile==Profile::Mini ? 512 : Tokenizer::eos;
                for (unsigned i=0;i<128;++i) prompt.push_back((11+1347*i)%vocab);
            } else if (raw) {
                for (NSNumber *value in raw) prompt.push_back(value.unsignedIntValue);
            } else {
                if (!encodeChat) throw std::invalid_argument("Missing generation input.");
                prompt=encodeChat(*engine.tokenizer,effort,preserveThinking,utf8String(systemPrompt),images);
                images.locate(prompt);
#ifdef Q4IOS_TESTING
                // Fold the real chat template into Mini's vocabulary. Leave
                // raw oracle inputs and benchmark IDs completely untouched.
                if (engine.profile==Profile::Mini) {
                    for (auto& token:prompt) token%=512;
                    activeThinkEnd=miniThinkEnd;
                }
#endif
            }
            if (!limit || prompt.size()+uint64_t(limit)>contextLength) {
                auto size=std::to_string(contextLength);
                if (size.size()>3) size.insert(size.size()-3,",");
                throw std::runtime_error("The conversation and reply exceed "+size+
                                         " tokens. Start a new chat or shorten the reply.");
            }

            std::string pending;
            bool inThinking=!documents && effort!="off";
            control.prefetch=prefetch;
            control.reusePrefix=reusePrefix;
            [self configurePressure:control];
            control.contextLimit=contextLength;
            images.attachEmbeddings(prompt);
            control.progress=[&](std::span<const uint32_t> ids,const RooflineTelemetry& stats) {
                if (!documents) lastProgress=stats;
                auto snap=[[Q4TelemetrySnapshot alloc] initWithStats:stats thermal:self->_thermal.load()];
                if (ids.empty() || documents) {
                    postProgress(progress,nil,@"",inThinking,snap);
                    return;
                }
                for (auto token:ids) {
                    NSString *delta=@"";
                    if (inThinking && token==activeThinkEnd) {
                        pending.clear();
                        inThinking=false;
                    } else {
                        delta=text(engine.tokenizer->decodePiece(token,pending));
                    }
                    postProgress(progress,@(token),delta,inThinking,snap);
                }
            };
            if (documents && !control.cancelled()) {
                // Match the Phase 4 warm roofline workload. Exclude lazy pipeline
                // compilation and pool priming from the measured generation.
                @autoreleasepool { engine.model->generate(prompt,limit,depth,sampling,control); }
                [self configurePressure:control];
            }
            if (!control.cancelled()) {
                auto result=engine.model->generate(prompt,images.attachments,limit,depth,sampling,control);
                // A stop before the first tile has no new sample for this reply.
                if (!control.cancelled() || result.telemetry.prefill.tokens || result.telemetry.emitted) {
                    engine.stats=result.telemetry;
                    final=[[Q4TelemetrySnapshot alloc] initWithStats:engine.stats thermal:self->_thermal.load()];
                    if (documents && !control.cancelled()) report=exportBenchmark(documents,engine,final,&error);
                }
            }
        } catch (const RequestCancelled&) {
            cancelled=YES;
        } catch (const GpuSubmissionAborted&) {
            cancelled=YES;
            // The interrupted step has no result. Keep only progress already
            // sent to the UI, leaving prior telemetry intact before tile one.
            if (lastProgress) {
                engine.stats=*lastProgress;
                final=[[Q4TelemetrySnapshot alloc] initWithStats:engine.stats thermal:self->_thermal.load()];
            }
        } catch (const std::exception& e) { error=failure(text(e.what())); }
        cancelled=cancelled || control.cancelled();
        dispatch_async(dispatch_get_main_queue(),^{ completion(final,report,cancelled,error); });
    }];
}
- (void)generateMessages:(NSArray<NSString *> *)messages options:(Q4GenerationOptions *)options
                progress:(Q4Progress)progress completion:(Q4Completion)completion {
    NSArray<NSString *> *input=[[NSArray alloc] initWithArray:messages copyItems:YES];
    ChatEncoder encode=^(const Tokenizer& tokenizer,std::string_view effort,bool preserveThinking,
                         std::string_view system,ImageInputs&) {
        if (effort=="off" && system.empty()) {
            // Keep the original Foundation trim, which differs from Python
            // for U+200B and U+001C..U+001F, and the unmodified flat template.
            std::vector<std::string> history;
            history.reserve(input.count);
            for (NSString *__strong value in input) {
                if (history.size()%2)
                    value=[value stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
                history.push_back(utf8String(value));
            }
            return tokenizer.chatTurns(history);
        }
        if (input.count%2==0) throw std::invalid_argument("Expected alternating turns ending with a user.");
        std::vector<ChatTurn> history;
        history.reserve(input.count/2);
        for (NSUInteger i=1;i<input.count;i+=2)
            history.push_back({utf8String(input[i-1]),utf8String(input[i]),{}});
        return tokenizer.chatTurns(history,utf8String(input.lastObject),effort,preserveThinking,system);
    };
    [self runMessages:encode raw:nil options:options documents:nil
             progress:plainProgress(progress) completion:completion];
}
- (void)generateTurns:(NSArray<Q4ChatTurn *> *)turns prompt:(NSString *)prompt options:(Q4GenerationOptions *)options
             progress:(Q4TurnProgress)progress completion:(Q4Completion)completion {
    [self generateTurns:turns prompt:prompt images:@[] options:options progress:progress completion:completion];
}
- (void)generateTurns:(NSArray<Q4ChatTurn *> *)turns prompt:(NSString *)prompt images:(NSArray<NSData *> *)images
              options:(Q4GenerationOptions *)options progress:(Q4TurnProgress)progress completion:(Q4Completion)completion {
    // Q4ChatTurn snapshots its strings and the bytes of every image at construction.
    NSArray<Q4ChatTurn *> *prior=[turns copy];
    NSString *input=[prompt copy];
    NSArray<NSData *> *current=[[NSArray alloc] initWithArray:images copyItems:YES];
    ChatEncoder encode=^(const Tokenizer& tokenizer,std::string_view effort,bool preserveThinking,
                         std::string_view system,ImageInputs& visuals) {
        std::vector<ChatTurn> history;
        history.reserve(prior.count);
        for (Q4ChatTurn *turn in prior) {
            history.push_back({utf8String(turn.user),utf8String(turn.assistant),
                               preserveThinking ? utf8String(turn.reasoning) : std::string{},visuals.add(turn.images)});
        }
        auto promptGrids=visuals.add(current);
        return tokenizer.chatTurns(history,utf8String(input),effort,preserveThinking,system,promptGrids);
    };
    [self runMessages:encode raw:nil options:options documents:nil progress:progress completion:completion];
}
- (void)runStandardBenchmarkInDocuments:(NSURL *)documents progress:(Q4Progress)progress
                             completion:(Q4Completion)completion {
    auto options=[Q4GenerationOptions new];
    options.maxTokens=12;
    [self runMessages:nil raw:nil options:options documents:documents
             progress:plainProgress(progress) completion:completion];
}
- (void)runChatBenchmarkInDocuments:(NSURL *)documents progress:(Q4Progress)progress
                         completion:(Q4Completion)completion {
    auto request=_epoch.load();
    bool background=_background.load();
    auto notify=plainProgress(progress);
    [self enqueue:^{
        using Clock=std::chrono::steady_clock;
        using Milliseconds=std::chrono::duration<double,std::milli>;
        GenerationControl control;
        control.cancelled=[&] { return background || self->_background.load() || request!=self->_epoch; };
        control.prefetch=true;
        control.contextLimit=32768;
        auto& engine=*self->_engine;
        Q4TelemetrySnapshot *final=nil;
        NSURL *report=nil;
        NSError *error=nil;
        BOOL cancelled=NO;
        bool resetOnExit=false;
        std::optional<RooflineTelemetry> lastProgress;
        auto postStage=[&](NSString *stage,const RooflineTelemetry& stats) {
            auto snap=[[Q4TelemetrySnapshot alloc] initWithStats:stats thermal:self->_thermal.load()];
            postProgress(notify,nil,stage,NO,snap);
        };
        try {
            if (control.cancelled()) throw RequestCancelled{};
            if (!engine.model || !engine.tokenizer) throw std::runtime_error("Load a model first.");
            engine.model->resetCache();
            resetOnExit=true;
            postStage(@"Warmup",{});
            auto warmupIds=engine.tokenizer->chatTurns({},
                "Briefly explain why unified memory helps on-device LLM inference on iPhone，并用一句话总结。","off",true);
#ifdef Q4IOS_TESTING
            if (engine.profile==Profile::Mini) for (auto& t:warmupIds) t%=512;
#endif
            auto warmupSampling=chatSampling("off",17);
            auto warmupControl=control;
            warmupControl.reusePrefix=false;
            [self configurePressure:warmupControl];
            @autoreleasepool { engine.model->generate(warmupIds,8,2,warmupSampling,warmupControl); }
            if (control.cancelled()) throw RequestCancelled{};
            engine.model->resetCache();

            control.reusePrefix=true;
            auto turns=chatBenchmarkTurns();
            std::vector<ChatTurn> history;
            for (auto& turn:turns) {
                if (control.cancelled()) throw RequestCancelled{};
                [self configurePressure:control];
                postStage(turn.label,turn.telemetry);
                Clock::time_point turnStart;
                control.progress=[&](std::span<const uint32_t> ids,const RooflineTelemetry& stats) {
                    if (!ids.empty() && !turn.ttftMs) turn.ttftMs=Milliseconds(Clock::now()-turnStart).count();
                    lastProgress=stats;
                    postStage(turn.label,stats);
                };
                turnStart=Clock::now();
                auto promptIds=engine.tokenizer->chatTurns(history,turn.prompt,turn.effort,true,{});
#ifdef Q4IOS_TESTING
                if (engine.profile==Profile::Mini) for (auto& t:promptIds) t%=512;
#endif
                Generation result;
                @autoreleasepool {
                    result=engine.model->generate(promptIds,turn.maxTokens,2,turn.sampling,control);
                }
                turn.wallMs=Milliseconds(Clock::now()-turnStart).count();
                if (control.cancelled()) throw RequestCancelled{};
                if (!turn.ttftMs) turn.ttftMs=turn.wallMs;
                turn.promptTokens=promptIds.size();
                history.push_back(recordReply(turn,result,*engine.tokenizer));
            }
            engine.stats=aggregateChat(turns);
            final=[[Q4TelemetrySnapshot alloc] initWithStats:engine.stats thermal:self->_thermal.load()];
            if (documents && !control.cancelled())
                report=exportChatBenchmark(documents,engine,final,turns,&error);
            // Stop can also arrive during final reply decoding or JSON serialization.
            if (control.cancelled()) throw RequestCancelled{};
        } catch (const RequestCancelled&) {
            cancelled=YES;
        } catch (const GpuSubmissionAborted&) {
            cancelled=YES;
            resetOnExit=false;
            if (lastProgress) {
                engine.stats=*lastProgress;
                final=[[Q4TelemetrySnapshot alloc] initWithStats:engine.stats thermal:self->_thermal.load()];
            }
        } catch (const std::exception& e) { error=failure(text(e.what())); }
        // Drop the saved prompt and shrink KV on completion or a foreground Stop.
        // An aborted GPU submission must never attempt another reset on this request.
        if (resetOnExit && (!control.cancelled() || (cancelled && !self->_background.load() &&
                                                    !self->_gpuGate->suspended()))) {
            try { engine.model->resetCache(); }
            catch (const GpuSubmissionAborted&) { cancelled=YES; }
            catch (const std::exception& e) { if (!error) error=failure(text(e.what())); }
        }
        cancelled=cancelled || control.cancelled();
        dispatch_async(dispatch_get_main_queue(),^{ completion(final,report,cancelled,error); });
    }];
}
#ifdef Q4IOS_TESTING
- (instancetype)initForMiniWithAvailableMemory:(uint64_t (^)(void))memory {
    if ((self=[self init])) {
        _engine->profile=Profile::Mini;
        _memory=[memory copy];
        _thermal=NSProcessInfoThermalStateNominal;
    }
    return self;
}
- (void)generateMiniIDs:(NSArray<NSNumber *> *)ids options:(Q4GenerationOptions *)options
               progress:(Q4Progress)progress completion:(Q4Completion)completion {
    [self runMessages:nil raw:[ids copy] options:options documents:nil
             progress:plainProgress(progress) completion:completion];
}
- (void)simulateEnterBackground { [self drainForBackground]; }
- (void)simulateEnterForeground { [self willEnterForeground:nil]; }
- (uint64_t)liveVisualBytes { return _engine->model ? _engine->model->liveVisualBytes() : 0; }
- (void)waitForInferenceQueue { dispatch_sync(_queue,^{}); }
- (void)simulateMemoryWarning { [self memoryWarning:nil]; }
- (void)simulateThermalState:(NSProcessInfoThermalState)state { [self setThermal:state]; }
#endif
@end
