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
#include <atomic>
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
- (void)releaseIfIdle {
    [self enqueue:^{
        if (!self->_engine->model) return;
        // Even an advisory warning releases the prompt snapshot. The
        // headroom checks below govern only the expert pool and MTP depth.
        if (self->_discardSnapshot.exchange(false)) {
            try { self->_engine->model->resetCache(); }
            catch (const std::exception& e) { NSLog(@"Qwen4 cache reset failed: %s",e.what()); }
        }
        bool warning=self->_warning.exchange(false);
        if (warning) {
            if (auto bytes=availableMemory(); bytes && *bytes>=warningFloorBytes) warning=false;
        }
        if (!warning && self->_thermal.load()<NSProcessInfoThermalStateSerious) return;
        self->_engine->releaseHotExperts();
    }];
}
- (void)memoryWarning:(NSNotification *)notification {
    _discardSnapshot=true;
    _warning=true;
    [self releaseIfIdle];
}
- (void)setThermal:(NSProcessInfoThermalState)state {
    _thermal=state;
    if (state>=NSProcessInfoThermalStateSerious) [self releaseIfIdle];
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
            // arenas before the first core allocation. MetalContext resolves
            // default.metallib then qwen4_kernels.metal from the main bundle.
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
            control.memoryWarning=[&] { return self->_discardSnapshot.load(); };
            control.contextLimit=contextLength;
            images.attachEmbeddings(prompt);
            control.interruptFill=[&] {
                if (control.cancelled() || self->_thermal.load()>=NSProcessInfoThermalStateSerious) return true;
                if (!self->_warning.exchange(false)) return false;
                if (auto bytes=availableMemory(); bytes && *bytes>=warningFloorBytes) return false;
                self->_warning.store(true);
                return true;
            };
            auto previous=NSProcessInfoThermalStateNominal;
            bool low=false;
            control.pressure=[&](double available) {
                bool warning=self->_warning.exchange(false);
                if (warning && available>=warningFloorMB) {
                    if (auto bytes=availableMemory(); bytes && *bytes>=warningFloorBytes) warning=false;
                }
                auto state=self->_thermal.load();
                bool rising=state>previous && state>=NSProcessInfoThermalStateSerious;
                previous=state;
                bool falling=!low && available>=0 && available<reduceFloorMB;
                low=available>=0 && available<reduceFloorMB;
                if (state==NSProcessInfoThermalStateCritical || (low && available<criticalFloorMB))
                    return Pressure::Critical;
                return warning || rising || falling ? Pressure::Reduce : Pressure::Normal;
            };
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
                previous=NSProcessInfoThermalStateNominal;
                low=false;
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
