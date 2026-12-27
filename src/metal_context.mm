#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <TargetConditionals.h>
#include "q4ios/metal_context.h"
#include "transfer.h"
#include "posix_io.h"
#ifdef Q4IOS_TESTING
#include "io_faults.h"
#endif
#include <mutex>
#include <string>
#include <time.h>
#include <vector>
#if __has_feature(thread_sanitizer)
#include <sanitizer/tsan_interface.h>
#endif

namespace q4ios {
using namespace detail;
namespace {
void requireMetal(id obj, NSError* error, const char* operation) {
    if (!obj) throw std::runtime_error(std::string(operation) + " " +
                                       (error ? error.localizedDescription.UTF8String : "failed"));
}
id<MTLBuffer> nativeBuffer(const MetalBuffer& b) {
    return (__bridge id<MTLBuffer>)b.native();
}
id<MTLSharedEvent> nativeEvent(const SharedEvent& e) {
    return (__bridge id<MTLSharedEvent>)e.native();
}
id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString* name) {
    auto fn = [library newFunctionWithName:name];
    requireMetal(fn, nil, name.UTF8String);
    NSError* error = nil;
    auto p = [device newComputePipelineStateWithFunction:fn error:&error];
    requireMetal(p, error, name.UTF8String);
    return p;
}
} // namespace

GpuSubmissionAborted::GpuSubmissionAborted() : std::runtime_error("GPU submissions suspended") {}

struct GpuGate::Impl {
    std::mutex lock;
    bool suspended = false;
    std::vector<id<MTLCommandBuffer>> active;

    void prune() {
        std::erase_if(active, [](id<MTLCommandBuffer> entry) {
            return entry.status >= MTLCommandBufferStatusCompleted;
        });
    }
};
GpuGate::GpuGate() : impl_(std::make_shared<Impl>()) {}
void GpuGate::suspendAndDrain() {
    std::unique_lock lock(impl_->lock);
    impl_->suspended = true;
    auto pending = impl_->active;
    lock.unlock();
    for (id<MTLCommandBuffer> cmd : pending) [cmd waitUntilCompleted];
    lock.lock();
    impl_->prune();
}
void GpuGate::resume() {
    std::lock_guard lock(impl_->lock);
    impl_->suspended = false;
}
bool GpuGate::suspended() const {
    std::lock_guard lock(impl_->lock);
    return impl_->suspended;
}

struct MetalBuffer::Impl { id<MTLBuffer> buffer; };
void* MetalBuffer::native() const { return (__bridge void*)impl_->buffer; }
uint64_t MetalBuffer::gpuAddress() const { return impl_ ? impl_->buffer.gpuAddress : 0; }
void* MetalBuffer::contents() const { return impl_->buffer.contents; }
std::size_t MetalBuffer::size() const { return impl_->buffer.length; }

struct SharedEvent::Impl {
    id<MTLSharedEvent> event;
    std::mutex producer;
};
uint64_t SharedEvent::value() const { return impl_->event.signaledValue; }
void* SharedEvent::native() const { return (__bridge void*)impl_->event; }
void SharedEvent::signal(uint64_t n) const {
    std::lock_guard lock(impl_->producer);
    check(n > value(), "non-monotonic shared event");
    impl_->event.signaledValue = n;
}

struct MetalContext::Impl {
    std::shared_ptr<GpuGate::Impl> gate;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    std::string librarySource;
    bool precompiled = false;
    std::filesystem::path sourcePath;
    std::mutex mppLock;
    bool mppTried = false;
    id<MTLLibrary> mppLib = nil;
    id<MTLComputePipelineState> sum, probe;
    id<MTLSharedEvent> armed, go, done;
    id<MTLBuffer> probeResult;
    std::mutex probeLock;
    uint64_t probeValue = 0;
};

void MetalContext::commitCommand(void* command) const {
    auto cmd = (__bridge id<MTLCommandBuffer>)command;
    const auto& gate = impl_->gate;
    if (!gate) {
        [cmd commit];
    } else {
        // Suspension must see either a committed buffer or no submission at all.
        std::lock_guard lock(gate->lock);
        if (gate->suspended) throw GpuSubmissionAborted();
        gate->prune();
        gate->active.push_back(cmd);
        [cmd commit];
    }
#ifdef Q4IOS_TESTING
    if (test::onGpuCommit) test::onGpuCommit();
#endif
}

MetalContext::MetalContext(const std::filesystem::path& source, std::shared_ptr<GpuGate> gate)
    : impl_(std::make_shared<Impl>()) {
    @autoreleasepool {
        check(page % getpagesize() == 0, "incompatible VM page");
        auto& p = *impl_;
        p.sourcePath = source;
        if (gate) p.gate = gate->impl_;
        p.device = MTLCreateSystemDefaultDevice();
        requireMetal(p.device, nil, "MTLDevice");
        p.queue = [p.device newCommandQueue];
        requireMetal(p.queue, nil, "command queue");
        NSError* error = nil;
        auto bundle = NSBundle.mainBundle;
        NSURL* url = nil;
        id<MTLLibrary> lib = nil;
        if (![NSProcessInfo.processInfo.environment[@"Q4IOS_DISABLE_METALLIB"] isEqualToString:@"1"]) {
            url = [bundle URLForResource:@"default" withExtension:@"metallib"];
            if (url) lib = [p.device newLibraryWithURL:url error:&error];
            if (!lib) {
                url = [bundle.executableURL.URLByDeletingLastPathComponent
                       URLByAppendingPathComponent:@"qwen4_kernels.metallib"];
                if ([url checkResourceIsReachableAndReturnError:nil])
                    lib = [p.device newLibraryWithURL:url error:&error];
            }
        }
        p.precompiled = lib != nil;
        if (!lib) {
            url = [bundle URLForResource:@"qwen4_kernels" withExtension:@"metal"];
            if (!url) url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:source.c_str()]];
            auto msl = [NSString stringWithContentsOfURL:url encoding:NSUTF8StringEncoding error:&error];
            requireMetal(msl, error, "read MSL");
            // Keep the Phase 4 arithmetic in both library paths. The live
            // widening probe below rejects devices that flush half subnormals.
            auto options = [MTLCompileOptions new];
            if (@available(macOS 15.0, iOS 18.0, *)) {
                options.mathMode = MTLMathModeFast;
                options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
            }
            lib = [p.device newLibraryWithSource:msl options:options error:&error];
        }
        requireMetal(lib, error, "Metal library");
        p.library = lib;
        p.librarySource = url.fileSystemRepresentation;
        auto widen = pipeline(p.device,lib,@"q4_widen");
        auto input = [p.device newBufferWithLength:2048 options:MTLResourceStorageModeShared];
        auto output = [p.device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        auto cmd = [p.queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        check(input && output && enc, "FP16 probe allocation");
        for (unsigned i=0;i<1024;++i) static_cast<uint16_t*>(input.contents)[i]=i;
        [enc setComputePipelineState:widen];
        [enc setBuffer:input offset:0 atIndex:0];
        [enc setBuffer:output offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];
        commitCommand((__bridge void*)cmd);
        [cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted,"GPU FP16 probe failed");
        for (unsigned i=0;i<1024;++i)
            check(static_cast<float*>(output.contents)[i]==i*0x1p-24f,
                  "GPU flushes FP16 subnormals, packed affine decoding is unsafe");
        p.sum = pipeline(p.device, lib, @"q4_checksum");
        p.probe = pipeline(p.device, lib, @"q4_wakeup");
        p.armed = [p.device newSharedEvent];
        p.go = [p.device newSharedEvent];
        p.done = [p.device newSharedEvent];
        p.probeResult = [p.device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        check(p.armed && p.go && p.done && p.probeResult, "probe allocation");
    }
}
void* MetalContext::library() const { return (__bridge void*)impl_->library; }
void* MetalContext::queue() const { return (__bridge void*)impl_->queue; }
void* MetalContext::device() const { return (__bridge void*)impl_->device; }
std::string MetalContext::librarySource() const { return impl_->librarySource; }
bool MetalContext::usedPrecompiledLibrary() const { return impl_->precompiled; }
bool MetalContext::hasNeuralAccelerators() const {
    return [impl_->device supportsFamily:MTLGPUFamilyApple10];
}
bool MetalContext::hasSimdgroupMatrix() const {
    return [impl_->device supportsFamily:MTLGPUFamilyApple7];
}
std::string MetalContext::gpuFamilyName() const {
    for (NSInteger family = MTLGPUFamilyApple11; family >= MTLGPUFamilyApple1; --family)
        if ([impl_->device supportsFamily:static_cast<MTLGPUFamily>(family)])
            return "Apple" + std::to_string(family - MTLGPUFamilyApple1 + 1);
    return [impl_->device supportsFamily:MTLGPUFamilyMac2] ? "Mac2" : "Unknown";
}

// Keep the Metal 4 source separate so even the runtime compiler on older
// systems can load the base library. Cache a failed lookup across streams.
void* MetalContext::mppLibrary() const {
    auto& p = *impl_;
    std::lock_guard lock(p.mppLock);
    if (p.mppTried) return (__bridge void*)p.mppLib;
    p.mppTried = true;
    // The simulator SDK omits MTLGPUFamilyMetal4 even at iOS 27.3.
#if !TARGET_OS_SIMULATOR
    if (@available(macOS 26.0, iOS 26.0, *)) {
        if (![p.device supportsFamily:MTLGPUFamilyMetal4]) return nullptr;
        @autoreleasepool {
            auto bundle = NSBundle.mainBundle;
            auto url = [bundle URLForResource:@"qwen4_kernels_mpp" withExtension:@"metallib"];
            if (url) {
                p.mppLib = [p.device newLibraryWithURL:url error:nil];
            } else {
                auto path = [bundle pathForResource:@"qwen4_kernels_mpp" ofType:@"metal"];
                if (!path) {
                    auto source = p.sourcePath.parent_path() / "qwen4_kernels_mpp.metal";
                    path = [NSString stringWithUTF8String:source.c_str()];
                }
                if (!path) return nullptr;
                auto msl = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
                if (!msl) return nullptr;
                auto options = [MTLCompileOptions new];
                options.languageVersion = MTLLanguageVersion4_0;
                options.mathMode = MTLMathModeFast;
                options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
                p.mppLib = [p.device newLibraryWithSource:msl options:options error:nil];
            }
        }
    }
#endif
    return (__bridge void*)p.mppLib;
}
#ifdef Q4IOS_TESTING
bool MetalContext::hasMetal4Mpp() const { return mppLibrary() != nullptr; }
#endif
std::size_t MetalContext::maxBufferLength() const { return impl_->device.maxBufferLength; }
SharedEvent MetalContext::event() const {
    SharedEvent e;
    e.impl_ = std::make_shared<SharedEvent::Impl>();
    e.impl_->event = [impl_->device newSharedEvent];
    requireMetal(e.impl_->event, nil, "shared event");
    return e;
}
MetalBuffer MetalContext::resident(std::size_t bytes) const {
    check(bytes && !(bytes%page) && bytes <= maxBufferLength(), "resident allocation size");
    MetalBuffer b;
    b.impl_ = std::make_shared<MetalBuffer::Impl>();
    auto buf = [impl_->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    requireMetal(buf, nil, "resident buffer");
    [buf setPurgeableState:MTLPurgeableStateNonVolatile];
    check(buf.contents && reinterpret_cast<uintptr_t>(buf.contents)%page == 0 &&
          buf.length == bytes, "resident alignment");
    b.impl_->buffer = buf;
    return b;
}
MetalBuffer MetalContext::staging(std::size_t bytes) const {
    @autoreleasepool {
        auto buffer = resident(bytes);
        auto ptr = static_cast<volatile uint8_t*>(buffer.contents());
        const auto vmPage = getpagesize();
        for (std::size_t i = 0; i < bytes; i += vmPage) ptr[i] = 0;
        return buffer;
    }
}

std::future<uint32_t> MetalContext::checksum(const MetalBuffer& buf, std::size_t off,
                                             std::size_t bytes) const {
    auto read = std::make_shared<Transfer>();
    read->buffer = buf;
    read->offset = off;
    read->bytes = bytes;
    read->hot = true;
    read->fence = std::make_shared<Fence>();
    read->publish();
    return checksum(ReadTicket(read));
}

std::future<uint32_t> MetalContext::checksum(const ReadTicket& ticket) const {
    return checksum(ticket, {}, 0);
}
std::future<uint32_t> MetalContext::checksum(const ReadTicket& ticket, const SharedEvent& upstream,
                                            uint64_t waitValue) const {
    @autoreleasepool {
        check(!waitValue || upstream.impl_, "missing upstream event");
        const auto read = ticket.transfer_;
        check(read && read->bytes && read->offset <= read->buffer.size() &&
              read->bytes <= read->buffer.size()-read->offset && !(read->bytes%4) &&
              !(read->offset%4) && read->bytes/4 < UINT32_MAX-4096, "checksum range");
        // Every hot binding bypasses the GPU producer wait. Require a
        // successful publication before encoding any such command.
        if (read->hot) read->checkPublished();
        auto& p = *impl_;
        auto output = [p.device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        requireMetal(output, nil, "checksum output");
        *static_cast<uint32_t*>(output.contents) = 0;
        auto result = std::make_shared<std::promise<uint32_t>>();
        auto future = result->get_future();
        auto& fence = *read->fence;
        std::lock_guard lock(fence.commit);
        if (fence.queue.lock() != impl_) {
            check(fence.complete(), "slot has pending work on a different command queue");
            // Leave a completed timeline even if a subsequent encode fails.
            auto retired = event();
            if (auto baseline = fence.last.load()) retired.signal(baseline);
            fence.retired = std::move(retired);
            fence.queue = impl_;
        }
#ifdef Q4IOS_TESTING
        check(!test::failEncode, "injected encode failure");
#endif
        check(fence.last != UINT64_MAX, "retirement counter overflow");
        uint64_t use = fence.last+1;
        auto cmd = [p.queue commandBuffer];
        requireMetal(cmd, nil, "command buffer");
        if (waitValue) [cmd encodeWaitForEvent:nativeEvent(upstream) value:waitValue];
        if (!read->hot) [cmd encodeWaitForEvent:nativeEvent(read->available) value:read->generation];
        auto enc = [cmd computeCommandEncoder];
        requireMetal(enc, nil, "encoder");
        [enc setComputePipelineState:p.sum];
        [enc setBuffer:nativeBuffer(read->buffer) offset:read->offset atIndex:0];
        [enc setBuffer:output offset:0 atIndex:1];
        uint32_t count = static_cast<uint32_t>(read->bytes/4), valid = 1;
        [enc setBytes:&count length:4 atIndex:2];
        if (read->hot) [enc setBytes:&valid length:4 atIndex:3];
        else [enc setBuffer:nativeBuffer(read->status) offset:read->statusOffset atIndex:3];
        [enc dispatchThreads:MTLSizeMake(std::min(count, 4096u),1,1)
             threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];
        [cmd encodeSignalEvent:nativeEvent(fence.retired) value:use];
        __block std::shared_ptr<Transfer> hold = read;
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> finished) {
#if __has_feature(thread_sanitizer)
            // The system Metal framework is uninstrumented. Describe precisely
            // the commit -> callback edge, keyed by this command, to TSan.
            __tsan_acquire((__bridge void*)finished);
#endif
            @autoreleasepool {
                auto transfer = std::move(hold);
                std::exception_ptr error;
                uint32_t value = 0;
                try {
                    if (finished.status != MTLCommandBufferStatusCompleted) {
                        transfer->fence->failed = true;
                        requireMetal(nil, finished.error, "GPU checksum");
                    }
                    transfer->checkPublished();
                    value = *static_cast<uint32_t*>(output.contents);
                } catch (...) {
                    error = std::current_exception();
                }
                // A ready future is a phase boundary. Metal may keep the
                // block itself alive beyond that point.
                transfer.reset();
                if (error) result->set_exception(error);
                else result->set_value(value);
            }
        }];
#if __has_feature(thread_sanitizer)
        __tsan_release((__bridge void*)cmd);
#endif
        commitCommand((__bridge void*)cmd);
        fence.last = use;
        return future;
    }
}

WakeupTiming MetalContext::wakeup() const {
    @autoreleasepool {
        auto& p = *impl_;
        std::lock_guard lock(p.probeLock);
        check(p.probeValue != UINT64_MAX, "probe overflow");
        const auto n = ++p.probeValue;
        auto cmd = [p.queue commandBuffer];
        requireMetal(cmd, nil, "probe command");
        auto out = static_cast<uint32_t*>(p.probeResult.contents);
        *out = 0;
        [cmd encodeSignalEvent:p.armed value:n];
        [cmd encodeWaitForEvent:p.go value:n];
        auto enc = [cmd computeCommandEncoder];
        requireMetal(enc, nil, "probe encoder");
        [enc setComputePipelineState:p.probe];
        [enc setBuffer:p.probeResult offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [enc endEncoding];
        [cmd encodeSignalEvent:p.done value:n];
        commitCommand((__bridge void*)cmd);
        // Arm the GPU before starting the clock. Even a timeout releases its wait.
        bool armed = [p.armed waitUntilSignaledValue:n timeoutMS:5000];
        auto start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        p.go.signaledValue = n;
        bool done = [p.done waitUntilSignaledValue:n timeoutMS:5000];
        auto stop = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [cmd waitUntilCompleted];
        check(armed && done && cmd.status == MTLCommandBufferStatusCompleted &&
              *out == 0x514d4f45u, "wakeup timeout or compute failure");
        // GPU timestamps share the host uptime clock on Apple Silicon.
        return {cmd.GPUStartTime*1e6-start*1e-3, cmd.GPUEndTime*1e6-start*1e-3,
                double(stop-start)/1000};
    }
}
} // namespace q4ios
