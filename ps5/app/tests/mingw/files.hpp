// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Only the MinGW host-test targets include this file. The title uses libc.
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <ctime>
#include <fcntl.h>
#include <io.h>
#include <sys/types.h>
#include <unistd.h>

// Match the console's byte-oriented open/read/write, including LF and 0x1a.
inline const int ps5sd_binary_mode = ::_set_fmode(_O_BINARY);

inline int fsync(int fd) { return ::_commit(fd); }
inline std::tm* localtime_r(const std::time_t* t, std::tm* out) {
    return ::localtime_s(out, t) == 0 ? out : nullptr;
}
inline std::tm* gmtime_r(const std::time_t* t, std::tm* out) {
    return ::gmtime_s(out, t) == 0 ? out : nullptr;
}
inline int setenv(const char* key, const char* value, int overwrite) {
    return !overwrite && std::getenv(key) ? 0 : ::_putenv_s(key, value);
}

// Test files are binary and every worker owns its descriptor. Save the
// position so mixing sequential reads with an offset read is well-defined.
inline ssize_t pread(int fd, void* dst, size_t size, off_t offset) {
    const auto previous = ::_telli64(fd);
    if (previous < 0 || ::_lseeki64(fd, offset, SEEK_SET) < 0) return -1;
    const auto n = ::_read(fd, dst, size > INT_MAX ? INT_MAX : static_cast<unsigned int>(size));
    const auto saved = errno;
    if (::_lseeki64(fd, previous, SEEK_SET) < 0) return -1;
    errno = saved;
    return n;
}
