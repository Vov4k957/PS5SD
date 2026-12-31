// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// Shared by the title, sd-server, sdcpp and ggml (all linked statically).
// Only the single image worker resets the counters. Worker threads may add
// samples. Do not query the driver or synchronize a queue for instrumentation.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace ps5sd {
namespace perf {

inline bool flag(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

inline bool segment_reads() {
    static const bool on = flag("PS5SD_APR_SEGMENT");
    return on;
}
inline bool reuse_apr_id() {
    static const bool on = segment_reads() && flag("PS5SD_APR_REUSE_ID");
    return on;
}

inline bool memory_policy() {
    static const bool on = flag("PS5SD_PHASE_MEMORY");
    return on;
}

inline uint64_t now() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

#define PS5SD_COUNTERS(X) \
    X(gguf_scans) X(gguf_scan_us) X(gguf_skipped_bytes) X(gguf_seeks) X(gguf_buffered_skips) \
    X(disk_condition_hits) X(disk_condition_misses) X(disk_condition_stores) X(disk_condition_us) \
    X(te_unused_layers) X(te_read_us) X(te_read_bytes) X(te_unique_rows) X(te_row_hits) X(te_read_ranges) X(te_rows_avoided) \
    X(request_bytes) X(pread_bytes) X(pread_us) X(apr_submits) X(apr_bytes) X(apr_wait_us) \
    X(apr_copy_us) X(apr_delivered_bytes) X(apr_discard_bytes) X(apr_fallbacks) X(apr_wait_errors) \
    X(apr_resolves) X(apr_resolve_us) X(apr_id_reuses) X(apr_page_checks) X(apr_verify_us) \
    X(apr_cache_hits) X(apr_reuses) X(apr_hints) X(apr_hint_hits) X(apr_hint_bytes) X(apr_hint_wait_us) \
    X(apr_prefetches) X(apr_prefetch_hits) X(convert_us) X(convert_bytes) X(backend_copy_us) \
    X(backend_copy_bytes) X(uma_bytes) X(uma_small_bytes) X(vk_early_submits) X(segments) X(weight_prepare_us) X(segment_run_us) \
    X(evicted_blocks) X(evicted_bytes) X(reclaim_us) X(cache_trims) X(vk_submits) X(vk_submit_us) \
    X(vk_waits) X(vk_wait_us) X(condition_hits) X(condition_misses) X(photo_hits) X(photo_misses) \
    X(photo_kept_bytes) X(photo_saved_us) X(vae_encode_us) X(vae_decode_us) X(preview_us) \
    X(load_groups) X(load_wake_groups) X(load_join_tail_us) X(save_us) X(encode_us) X(attempts) X(trace_drops) X(memory_samples)

enum Counter {
#define PS5SD_INDEX(x) x,
    PS5SD_COUNTERS(PS5SD_INDEX)
#undef PS5SD_INDEX
    count
};

inline const char* counter_name(unsigned index) {
    static const char* const names[] = {
#define PS5SD_NAME(x) #x,
        PS5SD_COUNTERS(PS5SD_NAME)
#undef PS5SD_NAME
    };
    return names[index];
}
#undef PS5SD_COUNTERS

struct Totals {
    uint64_t values[count]{};
    uint64_t pool_min = UINT64_MAX, largest_min = UINT64_MAX, heap_high = 0;
    uint64_t available_min = UINT64_MAX, runtime_high = 0;
};

// Tuning switches are reported separately from the fixed model/package fingerprint.
inline constexpr const char* switches[] = {
    "PS5SD_APR", "PS5SD_APR_PREFETCH", "PS5SD_APR_SEGMENT", "PS5SD_APR_REUSE_ID", "PS5SD_APR_CACHE_MIB",
    "PS5SD_APR_UMA", "PS5SD_APR_UMA_SMALL", "PS5SD_KLEIN_TE", "PS5SD_KLEIN_ROWS",
    "PS5SD_KLEIN_CONDITION", "PS5SD_STREAM_EMBED", "PS5SD_PHASE_MEMORY",
    "PS5SD_LOAD_WAKE", "PS5SD_GGUF_BUFFERED", "PS5SD_PHOTO_CACHE", "PS5SD_PKG_ONLY", "GGML_VK_EARLY_SUBMIT"
};

struct ModelStamp {
    char package[65]{}, preset[65]{}, family[64]{};
    char denoiser[32]{}, encoder[32]{}, previous[65]{};
    uint64_t load_index = 0;
    bool klein_9b_components = false;
};

struct State {
    int level = 0;
    uint64_t boot = 0;
    std::atomic<uint64_t> discover{0}, load{0}, ready{0}, sequence{0};
    // Published only by the active image job. Points to a static label.
    std::atomic<const char*> image_stage{nullptr};
    std::atomic<uint64_t> counts[count]{};
    std::atomic<uint64_t> pool_min{UINT64_MAX}, largest_min{UINT64_MAX}, heap_high{0};
    std::atomic<uint64_t> available_min{UINT64_MAX}, runtime_high{0};
    std::mutex trace_mutex, stamp_mutex;
    ModelStamp stamp;
    Totals load_stats;
    std::FILE* trace = nullptr;
    unsigned rows = 0;
};

inline State& state() {
    static State s;
    return s;
}

inline void configure(uint64_t entry) {
    const char* option = std::getenv("PS5SD_PERF");
    state().boot = entry;
    state().level = option && !std::strcmp(option, "2") ? 2 : (flag("PS5SD_PERF") ? 1 : 0);
}

inline bool enabled() { return state().level != 0; }

inline void add(Counter key, uint64_t value = 1) {
    if (enabled()) state().counts[key].fetch_add(value, std::memory_order_relaxed);
}

struct Timer {
    Counter key;
    uint64_t begin;
    explicit Timer(Counter counter) : key(counter), begin(enabled() ? now() : 0) {}
    void stop() {
        if (begin) {
            add(key, now() - begin);
            begin = 0;
        }
    }
    ~Timer() { stop(); }
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
};

inline void extreme(std::atomic<uint64_t>& target, uint64_t value, bool minimum) {
    auto old = target.load(std::memory_order_relaxed);
    while ((minimum ? value < old : value > old) &&
           !target.compare_exchange_weak(old, value, std::memory_order_relaxed)) {}
}

inline void record_memory(State& s, uint64_t total, uint64_t largest, uint64_t heap) noexcept {
    extreme(s.pool_min, total, true);
    extreme(s.largest_min, largest, true);
    extreme(s.heap_high, heap, false);
    s.counts[memory_samples].fetch_add(1, std::memory_order_relaxed);
}

inline void memory(uint64_t total, uint64_t largest, uint64_t heap) {
    if (enabled()) record_memory(state(), total, largest, heap);
}

inline void capacity(uint64_t available, uint64_t runtime) {
    if (!enabled()) return;
    extreme(state().available_min, available, true);
    extreme(state().runtime_high, runtime, false);
}

inline void reset() {
    auto& s = state();
    s.image_stage.store(nullptr, std::memory_order_release);
    for (auto& c : s.counts) c.store(0, std::memory_order_relaxed);
    s.pool_min = UINT64_MAX;
    s.largest_min = UINT64_MAX;
    s.heap_high = 0;
    s.available_min = UINT64_MAX;
    s.runtime_high = 0;
}

inline Totals snapshot() {
    auto& s = state();
    Totals out;
    for (unsigned i = 0; i < count; ++i) out.values[i] = s.counts[i].load(std::memory_order_relaxed);
    out.pool_min = s.pool_min;
    out.largest_min = s.largest_min;
    out.heap_high = s.heap_high;
    out.available_min = s.available_min;
    out.runtime_high = s.runtime_high;
    return out;
}

// Bounded, opt-in file for layout analysis. No prompts, tensor names, file
// paths or payloads. File ordinal is the immutable package's APR id.
inline void begin_trace(uint64_t sequence) {
    auto& s = state();
    if (s.level != 2) return;
    std::lock_guard<std::mutex> lock(s.trace_mutex);
    s.rows = 0;
    s.trace = std::fopen("/data/PS5SD/weights.trace", "wb");
    if (s.trace) std::fprintf(s.trace, "PS5SD1 %llu\n", (unsigned long long)sequence);
    else add(trace_drops);
}

inline void record(char event, uint32_t file, uint64_t offset, uint64_t bytes) {
    auto& s = state();
    if (s.level != 2) return;
    std::lock_guard<std::mutex> lock(s.trace_mutex);
    if (!s.trace) return;
    if (s.rows >= 262144 ||
        std::fprintf(s.trace, "%c %u %llu %llu\n", event, file,
                     (unsigned long long)offset, (unsigned long long)bytes) < 0) {
        add(trace_drops);
        return;
    }
    ++s.rows;
}

inline void end_trace() {
    auto& s = state();
    if (s.level != 2) return;
    std::lock_guard<std::mutex> lock(s.trace_mutex);
    if (s.trace) {
        if (std::fprintf(s.trace, "END %u %llu\n", s.rows,
                         (unsigned long long)s.counts[trace_drops].load()) < 0) add(trace_drops);
        if (std::fclose(s.trace)) add(trace_drops);
        s.trace = nullptr;
    }
}

} // namespace perf
} // namespace ps5sd
