// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// Included by the title's main.cpp only, after the SDK declarations.
// No pool_free(), output, or extra GPU work between observations.
// Keep both snapshots until the old context is gone.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

// Static RADV, optional instrumentation from patches/mesa/0011. Nothing
// imports these from a system module. Weak undefined means "not observed".
extern "C" {
using ps5sd_frag_hook_v1 = void (*)(int64_t, uint64_t, unsigned);
void radv_ps5_frag_install_v1(ps5sd_frag_hook_v1) __attribute__((weak));
void radv_ps5_frag_pending_v1(uint64_t *, uint64_t *, unsigned) __attribute__((weak));
}

namespace ps5sd::frag {
constexpr unsigned max_ranges = 128, slots = 1024, probes = 32, max_pending = 128, max_lines = 192;
constexpr uint64_t align_bytes = 2u << 20;
struct Span { uint64_t at, bytes; };

struct Map {
    Span free[max_ranges];
    uint64_t pool, total, largest;
    unsigned n, failed, invalid, cut;
    int first_rc;

    // Same 2 MiB start alignment as /app/fit. A failed query is not
    // evidence of occupancy. Endpoints are exclusive, lengths are exact.
    template<class Query>
    constexpr void scan(uint64_t limit, Query query) noexcept {
        if (!limit || limit > INT64_MAX) { ++invalid; return; }
        pool = limit;
        if (limit < align_bytes) return;
        Span todo[64]{};
        unsigned left = 1;
        todo[0] = {0, limit};
        while (left) {
            const Span r = todo[--left];
            if (n == max_ranges) { ++cut; break; }
            int64_t at = -1;
            size_t bytes = 0;
            const uint64_t end = r.at + r.bytes;
            const int rc = query(int64_t(r.at), int64_t(end), align_bytes, &at, &bytes);
            if (rc) {
                if (!failed++) first_rc = rc;
                continue;
            }
            if (!bytes) continue;
            if (at < 0 || uint64_t(at) < r.at || uint64_t(at) >= end ||
                uint64_t(at) % align_bytes || bytes > end - uint64_t(at)) {
                ++invalid;
                continue;
            }
            const uint64_t pos = uint64_t(at), next = pos + bytes;
            free[n++] = {pos, bytes};
            total += bytes;
            if (bytes > largest) largest = bytes;
            // Small side first. Bounded even if the driver returns the
            // last part repeatedly. Discard slivers like pool_free().
            Span a{r.at, pos - r.at}, b{next, end - next};
            if (a.bytes < b.bytes) { Span t = a; a = b; b = t; }
            for (Span s : {a, b}) {
                if (s.bytes < align_bytes) continue;
                if (left == 64) { ++cut; continue; }
                todo[left++] = s;
            }
        }
    }
};

// Physical spans, never CPU/GPU pointers. A new ticket on reuse prevents
// the same offset being mistaken for the same lifetime across reset.
enum : unsigned { retire = 0, radv = 1, split = 2, apr_cmd = 3, apr_data = 4 };
struct Entry { uint64_t at, bytes; uint32_t ticket, kind; };
struct Book {
    Entry live[slots];
    uint32_t next, uncertain_through;
    unsigned epoch;
    // A missed event invalidates old tickets. Later observed allocations
    // are still useful even if an earlier phase overran the table.
    constexpr void sync_losses(unsigned losses) noexcept {
        if (losses != epoch) { epoch = losses; uncertain_through = next; }
    }
    constexpr bool event(int64_t physical, uint64_t bytes, unsigned kind) noexcept {
        if (physical < 0 || !bytes || kind > apr_data || bytes > uint64_t(INT64_MAX - physical))
            return false;
        const uint64_t at = uint64_t(physical);
        const unsigned home = unsigned(((at >> 14) * UINT64_C(11400714819323198485)) >> 54);
        Entry *empty = nullptr;
        bool clean = true;
        for (unsigned i = 0; i < probes; ++i) {
            Entry &p = live[(home + i) % slots];
            if (!p.ticket) {
                if (!empty) empty = &p;
            } else if (p.at == at) {
                if (kind == retire) {
                    const bool match = p.bytes == bytes;
                    p = {};
                    return match;
                }
                empty = &p;
                clean = false;  // unobserved retirement
                break;
            }
        }
        if (kind == retire || !empty || next == UINT32_MAX) return false;
        *empty = {at, bytes, ++next, kind};
        return clean;
    }
};

struct Snapshot {
    Map map;
    Book book;
    // [BO count, BO bytes, span count], then (offset, length, seq) per span.
    uint64_t deferred[3], spans[3 * max_pending], heap, peak;
    uint64_t changes;
    unsigned losses;
    bool busy, changed;
};

static std::atomic<bool> enabled{false};
static std::atomic_flag gate = ATOMIC_FLAG_INIT;
static std::atomic<unsigned> lost{0};
static std::atomic<uint64_t> revision{0};
static Book current{};
static Snapshot before{}, after{};
static unsigned pair_id;

// Called from allocation paths. No heap, streams, waiting, or callbacks.
static void observe(int64_t at, uint64_t bytes, unsigned kind) noexcept {
    if (!enabled.load(std::memory_order_acquire)) return;
    if (gate.test_and_set(std::memory_order_acquire)) {
        lost.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    current.sync_losses(lost.load(std::memory_order_relaxed));
    if (!current.event(at, bytes, kind)) lost.fetch_add(1, std::memory_order_relaxed);
    revision.fetch_add(1, std::memory_order_release);
    gate.clear(std::memory_order_release);
}

static void configure(bool on) noexcept {
    if (!on) return;
    enabled.store(true, std::memory_order_release);
    if (radv_ps5_frag_install_v1) radv_ps5_frag_install_v1(observe);
}

static void capture(Snapshot &s) noexcept {
    s.map = {};
    s.busy = gate.test_and_set(std::memory_order_acquire);
    s.changes = revision.load(std::memory_order_acquire);
    if (!s.busy) {
        s.book = current;
        gate.clear(std::memory_order_release);
    }
    // Reap may retire under the driver lock. Drop gate before reading that list.
    if (radv_ps5_frag_pending_v1)
        radv_ps5_frag_pending_v1(s.deferred, s.spans, max_pending);
    struct ps5_heap_stats h = {};
    ps5_heap_stats(&h);
    s.heap = h.mapped_bytes;
    s.peak = h.peak_bytes;
    s.map.scan(sceKernelGetDirectMemorySize(), sceKernelAvailableDirectMemorySize);
    s.changed = revision.load(std::memory_order_acquire) != s.changes;
    s.losses = lost.load(std::memory_order_relaxed);
}

static constexpr bool overlaps_free(const Map &m, const Entry &p) noexcept {
    for (unsigned i = 0; i < m.n; ++i) {
        const Span f = m.free[i];
        if (p.at < f.at + f.bytes && f.at < p.at + p.bytes) return true;
    }
    return false;
}

static constexpr int kept(const Snapshot &a, const Snapshot &b, unsigned i) noexcept {
    const Entry &p = a.book.live[i], &q = b.book.live[i];
    if (a.busy || b.busy || a.changed || b.changed || a.losses != b.losses ||
        a.book.epoch != a.losses || b.book.epoch != b.losses ||
        q.ticket <= b.book.uncertain_through || overlaps_free(b.map, q)) return -1;
    if (p.ticket != q.ticket) return 0;
    return p.at == q.at && p.bytes == q.bytes && p.kind == q.kind && !overlaps_free(a.map, p) ? 1 : -1;
}

static unsigned long long num(uint64_t x) noexcept { return static_cast<unsigned long long>(x); }

static void report(const Snapshot &s, const char *phase) noexcept {
    const Map &m = s.map;
    std::printf("ps5sd-frag v=1 pair=%u phase=%s map pool=%llu free=%llu largest=%llu ranges=%u"
                " failed=%u rc=%d invalid=%u cut=%u mapped=%llu peak=%llu\n",
                pair_id, phase, num(m.pool), num(m.total), num(m.largest), m.n, m.failed, m.first_rc,
                m.invalid, m.cut, num(s.heap), num(s.peak));
    for (unsigned i = 0; i < m.n; ++i)
        std::printf("ps5sd-frag v=1 pair=%u phase=%s free at=%llu bytes=%llu\n",
                    pair_id, phase, num(m.free[i].at), num(m.free[i].bytes));
    std::printf("ps5sd-frag v=1 pair=%u phase=%s tracking radv=%d busy=%d changed=%d lost=%u revision=%llu\n",
                pair_id, phase, int(radv_ps5_frag_install_v1 != nullptr), int(s.busy),
                int(s.changed), s.losses, num(s.changes));
    if (!radv_ps5_frag_pending_v1) {
        std::printf("ps5sd-frag v=1 pair=%u phase=%s deferred available=0\n", pair_id, phase);
        return;
    }
    std::printf("ps5sd-frag v=1 pair=%u phase=%s deferred available=1 bos=%llu bytes=%llu spans=%llu cut=%d\n",
                pair_id, phase, num(s.deferred[0]), num(s.deferred[1]), num(s.deferred[2]),
                int(s.deferred[2] > max_pending));
    for (unsigned i = 0; i < s.deferred[2] && i < max_pending; ++i)
        std::printf("ps5sd-frag v=1 pair=%u phase=%s pending at=%llu bytes=%llu seq=%llu\n",
                    pair_id, phase, num(s.spans[3*i]), num(s.spans[3*i+1]), num(s.spans[3*i+2]));
}

static constexpr bool borders_free(const Map &m, const Entry &p) noexcept {
    for (unsigned i = 0; i < m.n; ++i) {
        const Span f = m.free[i];
        if (p.at + p.bytes == f.at || f.at + f.bytes == p.at) return true;
    }
    return false;
}

static const char *const owner_labels[] = {"unknown", "radv", "radv.part", "apr.cmd", "apr.data"};

// Compare the two saved snapshots only. Offsets are relative to the direct
// pool. An unreported alignment tail is not evidence that a BO owns it.
static constexpr const char *gap_issue(const Snapshot &s, bool listed) noexcept {
    const Map &m = s.map;
    if (m.pool < align_bytes || m.pool > INT64_MAX || m.n > max_ranges ||
        m.failed || m.first_rc || m.invalid || m.cut) return "map";
    if (s.busy || s.changed) return "unstable";
    if (s.losses || s.book.epoch || s.book.uncertain_through) return "lost";
    if (s.deferred[2] > max_pending) return "pending-cut";
    unsigned count = 0;
    for (const Entry &q : s.book.live) if (q.ticket) {
        if (!q.bytes || q.at >= m.pool || q.bytes > m.pool - q.at ||
            q.kind < radv || q.kind > apr_data || overlaps_free(m, q)) return "conflict";
        ++count;
    }
    // The existing owner list is bounded and emitted for "after" only.
    if (listed && count > max_lines) return "owner-cut";
    uint64_t remaining = s.deferred[1];
    for (unsigned i = 0; i < s.deferred[2]; ++i) {
        const uint64_t *p = s.spans + 3*i;
        if (!p[1] || p[0] >= m.pool || p[1] > m.pool - p[0] || p[1] > remaining ||
            overlaps_free(m, {p[0], p[1], 0, 0})) return "pending-conflict";
        remaining -= p[1];
    }
    if (remaining || s.deferred[0] > s.deferred[2] || (!s.deferred[0] && s.deferred[2]))
        return "pending-incomplete";
    return nullptr;
}

struct GapPiece {
    uint64_t end;
    const char *why;
    unsigned kind = 0, ticket = 0;
    int same = -1, pending = -1;
    uint64_t seq = 0;
};

// Split each gap at the next observed boundary in either relevant book.
static constexpr unsigned covering(const Book &book, uint64_t at, uint64_t &end,
                                   unsigned &candidate) noexcept {
    unsigned count = 0;
    for (unsigned i = 0; i < slots; ++i) {
        const Entry &p = book.live[i];
        if (!p.ticket || p.at >= end || p.at + p.bytes <= at) continue;
        if (p.at > at) {
            end = p.at;
        } else {
            if (p.at + p.bytes < end) end = p.at + p.bytes;
            candidate = i;
            ++count;
        }
    }
    return count;
}

// Pending is a property of the same physical span, never a second owner.
static constexpr int gap_pending(const Snapshot &s, const Entry &p, uint64_t &seq) noexcept {
    int found = 0;
    for (unsigned j = 0; j < s.deferred[2]; ++j) {
        const uint64_t *d = s.spans + 3*j;
        if (d[0] >= p.at + p.bytes || d[0] + d[1] <= p.at) continue;
        if (found || p.kind > split || d[0] != p.at || d[1] != p.bytes) return -1;
        found = 1;
        seq = d[2];
    }
    return found;
}

static constexpr GapPiece gap_piece(const Snapshot &s, const Snapshot &other,
                                     uint64_t at, uint64_t end) noexcept {
    unsigned i = 0;
    const unsigned count = covering(s.book, at, end, i);
    if (count != 1) return {end, count ? "overlap" : "untracked"};
    const Entry &p = s.book.live[i];
    const int same = kept(other, s, i);
    if (same < 0) return {end, "lifetime"};
    if (same) {
        unsigned peer = 0;
        uint64_t peer_seq = 0;
        if (covering(other.book, at, end, peer) != 1 || peer != i) return {end, "peer-overlap"};
        if (gap_pending(other, p, peer_seq) < 0) return {end, "peer-pending"};
    }
    uint64_t seq = 0;
    const int pending = gap_pending(s, p, seq);
    if (pending < 0) return {end, "pending-conflict"};
    return {end, "tracked", p.kind, p.ticket, same, pending, seq};
}

static void report_gaps(const Snapshot &s, const Snapshot &other, const char *phase) noexcept {
    const Map &m = s.map;
    unsigned emitted = 0, unknown = 0;
    for (unsigned i = 0; i < m.n; ++i) {
        const Span left = m.free[i];
        const uint64_t lo = left.at + left.bytes;
        // The scanner visits the smaller subtree first, not in pool order.
        const Span *right = nullptr;
        for (unsigned j = 0; j < m.n; ++j) {
            const Span &f = m.free[j];
            if (f.at >= lo && (!right || f.at < right->at)) right = &f;
        }
        if (!right) continue;
        for (uint64_t at = lo; at < right->at;) {
            if (emitted == max_lines) {
                std::printf("ps5sd-gap v=1 pair=%u phase=%s end emitted=%u cut=1 owner=unknown reason=cut\n",
                            pair_id, phase, emitted);
                return;
            }
            const GapPiece p = gap_piece(s, other, at, right->at);
            std::printf("ps5sd-gap v=1 pair=%u phase=%s range lo=%llu hi=%llu at=%llu bytes=%llu"
                        " owner=%s id=%u kept=%d pending=%d seq=%llu reason=%s\n",
                        pair_id, phase, num(lo), num(right->at), num(at), num(p.end - at),
                        owner_labels[p.kind], p.ticket, p.same, p.pending, num(p.seq), p.why);
            ++emitted;
            if (!p.ticket) ++unknown;
            at = p.end;
        }
    }
    std::printf("ps5sd-gap v=1 pair=%u phase=%s end emitted=%u unknown=%u cut=0\n",
                pair_id, phase, emitted, unknown);
}

static void report_gap_pair() noexcept {
    const char *why = (radv_ps5_frag_install_v1 && radv_ps5_frag_pending_v1) ? nullptr : "hooks";
    if (!why && before.map.pool != after.map.pool) why = "pool";
    if (!why) why = gap_issue(before, false);
    if (!why) why = gap_issue(after, true);
    if (why) {
        std::printf("ps5sd-gap v=1 pair=%u owner=unknown reason=%s\n", pair_id, why);
        return;
    }
    report_gaps(before, after, "before");
    report_gaps(after, before, "after");
}

static void report_remaining() noexcept {
    unsigned n = 0, emitted = 0;
    if (!after.busy) {
        for (const Entry &q : after.book.live) if (q.ticket) ++n;
        // Prioritize physical neighbours of free extents if output is capped.
        for (int edge : {1, 0}) {
            for (unsigned i = 0; i < slots && emitted < max_lines; ++i) {
                const Entry &q = after.book.live[i];
                if (!q.ticket || int(borders_free(after.map, q)) != edge) continue;
                ++emitted;
                std::printf("ps5sd-frag v=1 pair=%u phase=after owner at=%llu bytes=%llu id=%u"
                            " kind=%s kept=%d edge=%d conflict=%d\n", pair_id, num(q.at), num(q.bytes),
                            unsigned(q.ticket), owner_labels[q.kind], kept(before, after, i), edge,
                            int(overlaps_free(after.map, q)));
            }
        }
    }
    std::printf("ps5sd-frag v=1 pair=%u phase=after end owners=%u emitted=%u cut=%d\n",
                pair_id, n, emitted, int(n != emitted));
}
} // namespace ps5sd::frag

// The APR block owns its span through swaps and quarantine. Retirement
// records the release attempt, not proof of reclamation by the kernel.
extern "C" void ps5sd_frag_apr_v1(int64_t at, uint64_t bytes, bool alloc, bool cmd) noexcept {
    using namespace ps5sd::frag;
    observe(at, bytes, alloc ? (cmd ? apr_cmd : apr_data) : retire);
}

// load_model holds g_model_mutex exclusively, including standby/shutdown.
extern "C" void ps5sd_frag_reset_v1(bool post) noexcept {
    using namespace ps5sd::frag;
    if (!enabled.load(std::memory_order_acquire)) return;
    if (!post) {
        ++pair_id;
        capture(before);
        return;
    }
    capture(after);
    report(before, "before");
    report(after, "after");
    report_remaining();
    report_gap_pair();
}
