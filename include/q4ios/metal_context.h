#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>

namespace q4ios {
class ReadTicket;
struct GpuSubmissionAborted : std::runtime_error {
    GpuSubmissionAborted();
};

// All contexts sharing a gate stop submitting before suspendAndDrain returns.
class GpuGate {
public:
    GpuGate();
    void suspendAndDrain();
    void resume();
    bool suspended() const;
private:
    friend class MetalContext;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

struct WakeupTiming {
    double gpuStartMicros, gpuEndMicros, roundTripMicros;
};
class MetalBuffer {
public:
    MetalBuffer() = default;
    void* contents() const;
    std::size_t size() const;
    void* native() const;  // borrowed id<MTLBuffer>, lifetime tied to this owner
    uint64_t gpuAddress() const;
private:
    friend class MetalContext;
    friend class Kernels;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

// Each independently completing producer gets its own timeline. Values are
// never published out of order on a shared timeline.
class SharedEvent {
public:
    SharedEvent() = default;
    uint64_t value() const;
    void signal(uint64_t) const;
    void* native() const;
private:
    friend class MetalContext;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

class MetalContext {
public:
    explicit MetalContext(const std::filesystem::path& source = "src/shaders/qwen4_kernels.metal",
                          std::shared_ptr<GpuGate> gate = {});
    void* device() const; // borrowed id<MTLDevice>
    std::string librarySource() const;
    bool usedPrecompiledLibrary() const;
    bool hasNeuralAccelerators() const;
    bool hasSimdgroupMatrix() const;
    std::string gpuFamilyName() const;
#ifdef Q4IOS_TESTING
    bool hasMetal4Mpp() const;
#endif
    std::size_t maxBufferLength() const;
    MetalBuffer resident(std::size_t bytes) const;
    MetalBuffer staging(std::size_t bytes) const;
    SharedEvent event() const;

    // Commits a GPU wait and checksum. The completion handler holds the ticket
    // through GPU retirement even if the caller immediately drops both handles.
    std::future<uint32_t> checksum(const ReadTicket&) const;
    // An optional upstream dependency (e.g. route-ready). Its producer must
    // signal even on cancellation, just as the I/O producer does.
    std::future<uint32_t> checksum(const ReadTicket&, const SharedEvent& upstream,
                                   uint64_t waitValue) const;
    std::future<uint32_t> checksum(const MetalBuffer&, std::size_t offset, std::size_t bytes) const;
    WakeupTiming wakeup() const;
private:
    friend class Kernels;
    void commitCommand(void* cmd) const;
    void* library() const;
    void* mppLibrary() const;
    void* queue() const;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};
} // namespace q4ios
