// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// The APR fixture needs only anonymous, private, zero-filled pages.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstddef>

constexpr int PROT_READ = 1, PROT_WRITE = 2, MAP_PRIVATE = 2, MAP_ANONYMOUS = 32;
inline void* const MAP_FAILED = reinterpret_cast<void*>(-1);
inline void* mmap(void* addr, size_t size, int prot, int flags, int fd, off_t offset) {
    if (addr || prot != (PROT_READ | PROT_WRITE) || flags != (MAP_PRIVATE | MAP_ANONYMOUS) || fd != -1 || offset)
        return MAP_FAILED;
    auto* p = ::VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    return p ? p : MAP_FAILED;
}
inline int munmap(void* addr, size_t) {
    return ::VirtualFree(addr, 0, MEM_RELEASE) ? 0 : -1;
}
