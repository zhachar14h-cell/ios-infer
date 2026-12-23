#pragma once
#include "q4ios/io_streamer.h"
#include "posix_io.h"
#include <atomic>
#include <mutex>
#include <time.h>

namespace q4ios::detail {
// One ready timeline per independent slot. All uses of the same slot are
// serialized at commit, and retain their Transfer until completion, including
// failed command buffers which may have skipped their final encoded signal.
struct Fence {
    std::mutex commit;
    std::weak_ptr<void> queue;
    SharedEvent retired;
    std::atomic<uint64_t> last{0};
    std::atomic<bool> failed{false};
    // weak_ptr::expired alone need not synchronize with the final CPU owner.
    std::atomic<bool> releasedByOwner{true};
    bool complete() const {
        auto n = last.load();
        return !n || failed.load() || retired.value() >= n;
    }
};
struct Transfer {
    MetalBuffer buffer, status;
    std::size_t offset = 0, bytes = 0, statusOffset = 0;
    uint64_t generation = 0;
    SharedEvent available;
    std::shared_ptr<Fence> fence;
    std::shared_ptr<std::atomic<uint64_t>> released;
    std::atomic<bool> cancelled{false};
    bool hot = false;
    double readySeconds = 0; // same host timebase as command-buffer GPU timestamps

    // A single producer publishes both the payload and the exception. Metal
    // callbacks may inspect the outcome, but must never wait on the producer.
    std::exception_ptr failure;
    std::atomic<bool> published{false};
    bool failed() const { return published.load(std::memory_order_acquire) && failure; }
    void checkPublished() const {
        check(published.load(std::memory_order_acquire), "unpublished transfer");
        if (failure) std::rethrow_exception(failure);
    }
    void publish(std::exception_ptr error = {}) {
        if (!hot) {
            readySeconds = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;
            auto flag = static_cast<uint32_t*>(status.contents())+statusOffset/4;
            *flag = error ? 0 : 1;
        }
        failure = error;
        published.store(true, std::memory_order_release);
        published.notify_all();
        // Never strand a queued GPU wait. The kernel checks the outcome before
        // touching the payload, and the original error travels to the caller.
        if (!hot) available.signal(generation);
    }
    ~Transfer() {
        if (released) {
            fence->releasedByOwner.store(true, std::memory_order_release);
            released->fetch_add(1);
            released->notify_all();
        }
    }
};
} // namespace q4ios::detail
