#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

namespace q4ios::detail {
static_assert(sizeof(off_t) == 8 && sizeof(std::size_t) == 8);

inline void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
[[noreturn]] inline void ioError(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}
inline uint64_t up(uint64_t n, uint64_t alignment) {
    check(n <= UINT64_MAX-(alignment-1), "size overflow");
    return (n+alignment-1)/alignment*alignment;
}
inline void preadAll(int fd, void* dst, uint64_t bytes, uint64_t offset) {
    check(offset <= INT64_MAX && bytes <= INT64_MAX-offset, "invalid pread range");
    auto p = static_cast<unsigned char*>(dst);
    while (bytes) {
        auto n = ::pread(fd, p, std::min<uint64_t>(bytes, 1ull<<30), static_cast<off_t>(offset));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) ioError("pread");
        check(n != 0, "premature EOF");
        p += n;
        offset += n;
        bytes -= n;
    }
}
struct Fd {
    int value;
    explicit Fd(int fd = -1) : value(fd) {}
    Fd(const Fd&) = delete;
    Fd(Fd&& other) noexcept : value(other.value) { other.value = -1; }
    ~Fd() { if (value >= 0) ::close(value); }
};
} // namespace q4ios::detail
