// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// main.cpp only, after ps5sd_frag.hpp. The C allocator has returned and
// control has not yet reached ggml's logger, assertion or unwind.
#include <cerrno>
#include <unistd.h>

namespace ps5sd::oom {
static_assert(std::atomic<uint64_t>::is_always_lock_free &&
              std::atomic<unsigned>::is_always_lock_free &&
              std::atomic<const char*>::is_always_lock_free);

static std::atomic_flag taking = ATOMIC_FLAG_INIT;
static int log_fd = -1;
static perf::State* counters = nullptr;

// Bind once, before the workers start. Never resolve a FILE, initialize
// a local static, or call the logger from a failing allocation.
static void bind(int fd, perf::State& s) noexcept {
    log_fd = fd;
    counters = &s;
}

struct Line {
    char text[640];
    size_t n = 0;
    void put(char c) noexcept {
        if (n < sizeof(text) - 1) text[n++] = c;
    }
    void add(const char* s) noexcept {
        while (*s && n < sizeof(text) - 1) put(*s++);
    }
    void number(const char* key, uint64_t value) noexcept {
        add(key);
        char digits[20];
        unsigned count = 0;
        do {
            digits[count++] = char('0' + value % 10);
            value /= 10;
        } while (value);
        while (count) put(digits[--count]);
    }
    void emit() noexcept {
        text[n++] = '\n';
        // Same append-only descriptor as app.log. No stdio or retry.
        (void)::write(log_fd, text, n);
    }
};
} // namespace ps5sd::oom

extern "C" void ps5sd_oom_v1(const char* site, size_t count, size_t size, size_t alignment) noexcept {
    using namespace ps5sd;
    using namespace ps5sd::oom;
    if (!counters || log_fd < 0) return;
    auto& s = *counters;
    const char* stage = s.image_stage.load(std::memory_order_acquire);
    if (!stage || taking.test_and_set(std::memory_order_acquire)) return;
    const int saved_errno = errno;
    const auto job = s.sequence.load(std::memory_order_relaxed);
    const auto attempt = s.counts[perf::attempts].load(std::memory_order_relaxed);
    const auto changes = frag::revision.load(std::memory_order_acquire);
    const auto losses = frag::lost.load(std::memory_order_relaxed);

    // Reuse the bounded 2 MiB scan, never capture(), the RADV pending
    // list, its gate or pool_free()'s vector. Heap and GPU share this pool.
    struct ps5_heap_stats heap{};
    ps5_heap_stats(&heap);
    frag::Map map{};
    map.scan(sceKernelGetDirectMemorySize(), sceKernelAvailableDirectMemorySize);
    const bool changed = changes != frag::revision.load(std::memory_order_acquire) ||
                         losses != frag::lost.load(std::memory_order_relaxed);
    const bool complete = !changed && !map.failed && !map.invalid && !map.cut &&
                          map.pool >= frag::align_bytes && map.total <= map.pool;
    const bool same = s.sequence.load(std::memory_order_relaxed) == job &&
                      s.image_stage.load(std::memory_order_acquire) == stage;
    if (complete && same) perf::record_memory(s, map.total, map.largest, heap.mapped_bytes);
    const uint64_t low = s.pool_min.load(std::memory_order_relaxed);

    Line line;
    line.add("ps5sd-oom v=1");
    line.number(" job=", job);
    line.number(" attempt=", attempt);
    line.add(" stage="); line.add(stage);
    line.add(" site="); line.add(site);
    if (size && count > SIZE_MAX / size) line.add(" request=overflow");
    else line.number(" request=", count * size);
    line.number(" align=", alignment);
    line.number(" pool=", map.pool);
    line.number(" free_seen=", map.total);
    line.number(" largest_seen=", map.largest);
    line.number(" parts=", map.n);
    line.number(" valid=", complete && same);
    line.number(" failed=", map.failed);
    line.number(" invalid=", map.invalid);
    line.number(" cut=", map.cut);
    line.number(" changed=", changed || !same);
    if (complete && same) {
        line.number(" used=", map.pool - map.total);
        if (low <= map.total) line.number(" peak_used_sampled=", map.pool - low);
    }
    line.number(" heap_mapped=", heap.mapped_bytes);
    line.number(" heap_peak=", heap.peak_bytes);
    line.number(" heap_segments=", heap.segments);
    line.number(" libc_fallbacks=", heap.libc_fallbacks);
    line.emit();
    errno = saved_errno;
    taking.clear(std::memory_order_release);
}
