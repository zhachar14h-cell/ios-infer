#pragma once
#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@interface Q4ModelFile : NSObject
@property(nonatomic, readonly) NSString *name;
@property(nonatomic, readonly) BOOL present;
@property(nonatomic, readonly) uint64_t bytes;
@property(nonatomic, readonly, nullable) NSString *generation;
@property(nonatomic, readonly, nullable) NSString *issue;
@end

@interface Q4ModelInspection : NSObject
@property(nonatomic, readonly) NSArray<Q4ModelFile *> *files;
@property(nonatomic, readonly) BOOL generationsMatch;
@property(nonatomic, readonly) BOOL ready;
@property(nonatomic, readonly) BOOL visionReady;
@property(nonatomic, readonly, nullable) NSString *issue;
@end

@interface Q4GenerationOptions : NSObject
@property(nonatomic) uint32_t maxTokens, depth, ngramDraftDepth, topK, contextLength;
@property(nonatomic) BOOL prefetch, greedy, reusePrefix;
@property(nonatomic) double temperature, topP, presencePenalty;
@property(nonatomic) uint64_t seed;
@property(nonatomic, copy) NSString *reasoningEffort;
@property(nonatomic, copy, nullable) NSString *systemPrompt;
@property(nonatomic) BOOL preserveThinking;
@property(nonatomic) uint32_t thinkingReserve;
@property(nonatomic) BOOL breakThinkingLoops;
#ifdef Q4IOS_TESTING
// Only Mini chat requests can substitute a token from its 512-entry vocabulary.
@property(nonatomic) uint32_t miniThinkEnd;
#endif
@end

@interface Q4ChatTurn : NSObject
@property(nonatomic, copy, readonly) NSString *user, *assistant, *reasoning;
@property(nonatomic, copy, readonly) NSArray<NSData *> *images;
- (instancetype)init NS_UNAVAILABLE;
- (instancetype)initWithUser:(NSString *)user assistant:(NSString *)assistant reasoning:(NSString *)reasoning;
- (instancetype)initWithUser:(NSString *)user assistant:(NSString *)assistant reasoning:(NSString *)reasoning
                      images:(NSArray<NSData *> *)images;
@end

@interface Q4TelemetrySnapshot : NSObject
@property(nonatomic, readonly) double decodeTokPerSec, prefillTokPerSec, meanAccepted;
@property(nonatomic, readonly) double hotPct, prefetchHitPct, effectiveNVMeGBs;
@property(nonatomic, readonly) double footprintMB, capMB, hostOverheadMsPerTok;
// Absence means the OS or analytical model has no estimate for this run.
@property(nonatomic, readonly, nullable) NSNumber *availableMB, *adjustedPct;
@property(nonatomic, readonly) NSString *thermalState;
@property(nonatomic, readonly) uint32_t depth, contextLimit, allocatedContext;
@property(nonatomic, readonly) uint64_t emitted, accepted, hotSlots, contextTokens, reusedTokens;
@end

// All callbacks are asynchronous on the main queue, in generation order.
// tokenID is nil during prefill. A partial UTF-8 scalar yields an empty delta.
typedef void (^ NS_SWIFT_UI_ACTOR Q4Progress)(NSNumber * _Nullable tokenID, NSString *delta,
                                             Q4TelemetrySnapshot *snapshot);
// The closing think token has an empty delta and thinking == NO.
typedef void (^ NS_SWIFT_UI_ACTOR Q4TurnProgress)(NSNumber * _Nullable tokenID, NSString *delta,
                                                 BOOL thinking, Q4TelemetrySnapshot *snapshot);
typedef void (^ NS_SWIFT_UI_ACTOR Q4Completion)(Q4TelemetrySnapshot * _Nullable snapshot,
                                               NSURL * _Nullable report, BOOL cancelled, NSError * _Nullable error);

@interface Q4EngineBridge : NSObject
- (void)inspectFolder:(NSURL *)folder completion:(void (^ NS_SWIFT_UI_ACTOR)(Q4ModelInspection *))completion
    NS_SWIFT_NAME(inspect(folder:completion:));
- (void)loadFolder:(NSURL *)folder completion:(void (^ NS_SWIFT_UI_ACTOR)(NSError * _Nullable))completion
    NS_SWIFT_NAME(load(folder:completion:));
- (void)unloadWithCompletion:(void (^ NS_SWIFT_UI_ACTOR)(void))completion NS_SWIFT_NAME(unload(completion:));
- (void)clearContextWithCompletion:(void (^ NS_SWIFT_UI_ACTOR)(void))completion NS_SWIFT_NAME(clearContext(completion:));
// Pass [user, assistant, ..., user] as plain text. The tokenizer owns protocol markers.
- (void)generateMessages:(NSArray<NSString *> *)messages options:(Q4GenerationOptions *)options
                progress:(Q4Progress)progress completion:(Q4Completion)completion
    NS_SWIFT_NAME(generate(messages:options:progress:completion:));
- (void)generateTurns:(NSArray<Q4ChatTurn *> *)turns prompt:(NSString *)prompt options:(Q4GenerationOptions *)options
             progress:(Q4TurnProgress)progress completion:(Q4Completion)completion
    NS_SWIFT_NAME(generate(turns:prompt:options:progress:completion:));
- (void)generateTurns:(NSArray<Q4ChatTurn *> *)turns prompt:(NSString *)prompt images:(NSArray<NSData *> *)images
              options:(Q4GenerationOptions *)options progress:(Q4TurnProgress)progress completion:(Q4Completion)completion
    NS_SWIFT_NAME(generate(turns:prompt:images:options:progress:completion:));
- (void)cancel;
- (void)runStandardBenchmarkInDocuments:(NSURL *)documents progress:(Q4Progress)progress
                             completion:(Q4Completion)completion
    NS_SWIFT_NAME(benchmark(documents:progress:completion:));
// Chat benchmark progress carries the stage label in delta and no token ID.
- (void)runChatBenchmarkInDocuments:(NSURL *)documents progress:(Q4Progress)progress
                         completion:(Q4Completion)completion
    NS_SWIFT_NAME(chatBenchmark(documents:progress:completion:));
- (void)readTelemetry:(void (^ NS_SWIFT_UI_ACTOR)(Q4TelemetrySnapshot *))completion NS_SWIFT_NAME(readTelemetry(_:));

#ifdef Q4IOS_TESTING
- (instancetype)initForMiniWithAvailableMemory:(uint64_t (^)(void))memory;
- (void)generateMiniIDs:(NSArray<NSNumber *> *)ids options:(Q4GenerationOptions *)options
               progress:(Q4Progress)progress completion:(Q4Completion)completion;
- (void)simulateMemoryWarning;
- (void)simulateThermalState:(NSProcessInfoThermalState)state;
- (void)simulateEnterBackground;
- (void)simulateEnterForeground;
// Read from the GPU commit hook or after the inference queue drains.
- (uint64_t)liveVisualBytes;
// Test the lifetime of callbacks still pending on the main queue.
- (void)waitForInferenceQueue;
#endif
@end
NS_ASSUME_NONNULL_END
