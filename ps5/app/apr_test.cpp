// SPDX-License-Identifier: GPL-3.0-or-later
// APR ABI and memory helpers adapted from cobanov/PS5LM, 95dc512,
// patches/0041-ps5-apr-prefetch.patch. Benchmark and packaged weight reader.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <cstdlib>
#include <atomic>
#include <string>
#include <string_view>
#include <mutex>
#include <new>
#include <memory>
#include <utility>
#include "ps5sd_perf.hpp"
#include "weight_plan.hpp"

namespace perf = ps5sd::perf;
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__PROSPERO__)
extern "C" void ps5sd_frag_apr_v1(int64_t, uint64_t, bool, bool) noexcept;
#endif
extern "C" {
struct ps5_ampr_cb {
    uint16_t type;
    uint16_t flags;
    uint32_t offset;
    uint32_t num;
    uint32_t size;
    void *   buffer;
    uint64_t map_state;
    uint64_t sg_state;
};

int      sceKernelAprResolveFilepathsToIds(const char ** paths, uint32_t count, uint32_t * ids, uint32_t * error_index);
int      sceKernelAprGetFileSize(uint32_t id, uint64_t * size);
int      sceKernelAprSubmitCommandBufferAndGetId(ps5_ampr_cb * cb, uint32_t prio, uint32_t * id);
int      sceKernelAprWaitCommandBuffer(uint32_t id);
size_t   sceKernelGetDirectMemorySize(void);
int      sceKernelAllocateDirectMemory(int64_t start, int64_t end, size_t len, size_t align, int type, int64_t * phys);
int      sceKernelMapDirectMemory(void ** addr, size_t len, int prot, int flags, int64_t phys, size_t align);
int      sceKernelReleaseDirectMemory(int64_t start, size_t len);

int      sceAmprCommandBufferConstructor(ps5_ampr_cb * cb);
int      sceAmprCommandBufferReset(ps5_ampr_cb * cb);
int      sceAmprCommandBufferSetBuffer(ps5_ampr_cb * cb, void * mem, uint32_t size);
uint32_t sceAmprCommandBufferGetCurrentOffset(ps5_ampr_cb * cb);
int      sceAmprAprCommandBufferConstructor(ps5_ampr_cb * cb, uint64_t * map, uint64_t * sg);
int      sceAmprAprCommandBufferReadFile(ps5_ampr_cb * cb, uint64_t * map, uint64_t * sg,
                                         uint32_t id, void * dst, uint64_t size, uint64_t off);
}
namespace {
struct Reader {
    static constexpr size_t   DMEM_ALIGN      = 2 * 1024 * 1024;
    static constexpr size_t   CMD_POOL_BYTES  = 2 * 1024 * 1024;
    static constexpr size_t   CMD_SLOT_BYTES  = 512 * 1024;
    static constexpr uint64_t MAX_SINGLE_READ = 4 * 1024 * 1024;
    static constexpr uint32_t INVALID_ID      = 0xffffffffu;

    struct dmem_block {
        uint8_t * va   = nullptr;
        int64_t   phys = -1;
        size_t    size = 0;

        bool alloc(size_t bytes, int type, int prot) {
            bytes = (bytes + DMEM_ALIGN - 1) & ~(DMEM_ALIGN - 1);
            int64_t p = -1;
            const int rc = sceKernelAllocateDirectMemory(0, (int64_t) sceKernelGetDirectMemorySize(), bytes, DMEM_ALIGN, type, &p);
            if (rc != 0) {
                return false;
            }
            void * addr = nullptr;
            const int mrc = sceKernelMapDirectMemory(&addr, bytes, prot, 0, p, DMEM_ALIGN);
            if (mrc != 0 || addr == nullptr) {
                sceKernelReleaseDirectMemory(p, bytes);
                return false;
            }
            std::memset(addr, 0, bytes);
            va   = (uint8_t *) addr;
            phys = p;
            size = bytes;
#if defined(__PROSPERO__)
            ps5sd_frag_apr_v1(phys, size, true, type == 3);
#endif
            return true;
        }

        void release() {
            if (va != nullptr) {
                munmap(va, size);
                va = nullptr;
            }
            if (phys >= 0) {
#if defined(__PROSPERO__)
                ps5sd_frag_apr_v1(phys, size, false, false);
#endif
                sceKernelReleaseDirectMemory(phys, size);
                phys = -1;
            }
            size = 0;
        }
    };
    static void init_cb(ps5_ampr_cb & cb, uint8_t * buf, uint32_t bytes) {
        std::memset(&cb, 0, sizeof(cb));
        sceAmprCommandBufferConstructor(&cb);
        sceAmprAprCommandBufferConstructor(&cb, &cb.map_state, &cb.sg_state);
        sceAmprCommandBufferSetBuffer(&cb, buf, bytes);
    }

    static bool add_read_cmds(ps5_ampr_cb & cb, uint32_t apr_id, uint8_t * dst, uint64_t len, uint64_t off) {
        uint64_t done = 0;
        while (done < len) {
            const uint64_t chunk_len = std::min<uint64_t>(len - done, MAX_SINGLE_READ);
            if (sceAmprAprCommandBufferReadFile(&cb, &cb.map_state, &cb.sg_state, apr_id, dst + done, chunk_len, off + done) != 0) {
                return false;
            }
            done += chunk_len;
        }
        return true;
    }

    dmem_block cmd, data;
    int fd = -1;
    uint32_t id = INVALID_ID;
    ~Reader() {
        if (fd >= 0) ::close(fd);
        data.release();
        cmd.release();
    }
    static constexpr size_t block = 8u << 20;
    bool read_block(bool apr, uint64_t off, uint8_t * dst) {
        if (!apr) {
            size_t done = 0;
            while (done < block) {
                const auto n = ::pread(fd, dst+done, block-done, (off_t)(off+done));
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) return false;
                done += (size_t)n;
            }
            return true;
        }
        ps5_ampr_cb cb{};
        init_cb(cb, cmd.va, CMD_SLOT_BYTES);
        if (!add_read_cmds(cb, id, dst, block, off)) return false;
        uint32_t job = 0;
        int rc = sceKernelAprSubmitCommandBufferAndGetId(&cb, 1, &job);
        if (rc == 0) rc = sceKernelAprWaitCommandBuffer(job);
        if (rc != 0) std::printf("ps5sd: APRTEST command rc=%#x\n", (unsigned)rc);
        return rc == 0;
    }
};
}

void ps5sd_apr_test(const char * path) {
    if (!path || !*path) return;
    if (std::strncmp(path, "/app0/", 6) || std::strstr(path,"/../") || std::strstr(path,"//")) {
        std::printf("ps5sd: APRTEST expected /app0/ file\n");
        return;
    }
    Reader r;
    constexpr size_t block = Reader::block;
    r.fd = ::open(path,O_RDONLY);
    struct stat st{};
    if (r.fd < 0 || fstat(r.fd,&st) || !S_ISREG(st.st_mode) || st.st_size < (off_t)(4*block)) {
        std::printf("ps5sd: APRTEST need readable regular file >=32 MiB\n");
        return;
    }
    uint32_t bad=0;
    uint64_t bytes=0;
    int rc=sceKernelAprResolveFilepathsToIds(&path,1,&r.id,&bad);
    if (!rc && r.id!=Reader::INVALID_ID) rc=sceKernelAprGetFileSize(r.id,&bytes);
    if (rc || bytes!=(uint64_t)st.st_size) {
        std::printf("ps5sd: APRTEST unavailable rc=%#x or size mismatch, skipping\n",(unsigned)rc);
        return;
    }
    if (!r.cmd.alloc(Reader::CMD_POOL_BYTES,3,0xf3) || !r.data.alloc(2*block,0,0xf3)) {
        std::printf("ps5sd: APRTEST direct memory unavailable\n");
        return;
    }
    using clock=std::chrono::steady_clock;
    const uint64_t count=std::min<uint64_t>(bytes/(4*block),16);
    const uint64_t stride=bytes/block/4;
    double elapsed[2][2]={};
    std::printf("ps5sd: APRTEST start 4 x %u MiB, 8 MiB blocks, priority 1\n",(unsigned)(count*8));
    for (unsigned g=0;g<4;g++) {
        const bool first=g==1 || g==2;
        for (uint64_t i=0;i<count;i++) {
            const uint64_t off=(g*stride+i)*block;
            for (int pass=0;pass<2;pass++) {
                const bool apr=pass ? !first:first;
                auto *dst=r.data.va+(apr?block:0);
                std::memset(dst,apr?0xaa:0x55,block);
                const auto t=clock::now();
                const bool ok=r.read_block(apr,off,dst);
                elapsed[apr][pass]+=std::chrono::duration<double>(clock::now()-t).count();
                if (!ok) {
                    std::printf("ps5sd: APRTEST %s read failed at %llu\n",apr?"APR":"pread",(unsigned long long)off);
                    return;
                }
            }
            if (std::memcmp(r.data.va,r.data.va+block,block)) {
                std::printf("ps5sd: APRTEST MISMATCH at %llu, discard result\n",(unsigned long long)off);
                return;
            }
        }
    }
    const double mib=double(count*16);
    for (int pass=0;pass<2;pass++) {
        const double a=elapsed[1][pass], p=elapsed[0][pass];
        if (a<=0 || p<=0) {std::printf("ps5sd: APRTEST timer error\n");return;}
        std::printf("ps5sd: APRTEST %s %.0f MiB each, pread %.1f MiB/s, APR %.1f MiB/s, ratio %.3fx\n",
                    pass?"second":"first",mib,mib/p,mib/a,p/a);
    }
    std::printf("ps5sd: APRTEST verified %u MiB, byte comparison OK\n",(unsigned)(32*count));
}

// Two windows per loader worker when prefetch is enabled. Only the aligned direct-memory buffer is
// exposed to APR. Tensor offsets and destinations can have arbitrary alignment.
namespace {
std::atomic<bool> apr_wait_failed{false};
unsigned cache_limit() {
    const char* setting = std::getenv("PS5SD_APR_CACHE_MIB");
    if (!setting) return 0;
    const auto* end = setting + std::strlen(setting);
    unsigned mib = 0;
    const auto parsed = std::from_chars(setting, end, mib);
    if (parsed.ec != std::errc{} || parsed.ptr != end || mib > 128 || mib % 8) return 0;
    return mib / 8;
}
// Only immutable /app0 content is eligible. Keep a bounded LRU of aligned blocks
// across loader instances, opt-in on machines with enough headroom.
struct Retained {
    struct Entry {
        std::string path;
        uint64_t start = 0, bytes = 0, age = 0;
        uint8_t* data = nullptr;
    };
    Entry slots[16];
    std::mutex mutex;
    uint64_t clock = 0;
    ~Retained() { for (auto& e : slots) std::free(e.data); }

    bool trim() {
        std::lock_guard<std::mutex> guard(mutex);
        bool released = false;
        for (auto& e : slots) {
            released |= (e.data != nullptr);
            std::free(e.data);
            e = {};
        }
        return released;
    }

    bool access(unsigned limit, std::string_view path, uint64_t start, uint64_t bytes,
                uint8_t* data, bool save) {
        if (!limit || !bytes) return false;
        std::lock_guard<std::mutex> guard(mutex);
        auto* oldest = &slots[0];
        for (unsigned i = 0; i < limit; ++i) {
            auto& e = slots[i];
            if (e.data && e.start == start && e.bytes == bytes && e.path == path) {
                // A hint only looks. The demand open checks the cache again
                // under this lock, in case a trim or eviction intervened.
                if (!data) return true;
                if (!save) std::memcpy(data, e.data, bytes);
                e.age = ++clock;
                return true;
            }
            if (e.age < oldest->age) oldest = &e;
        }
        if (!save || !data) return false;
        // Retention is optional. A failed key allocation must not discard
        // a verified read or reserve a new block under memory pressure.
        try {
            oldest->path = path;
        } catch (const std::bad_alloc&) {
            return false;
        }
        if (!oldest->data) oldest->data = static_cast<uint8_t*>(std::malloc(Reader::block));
        if (!oldest->data) return false;
        oldest->start = start;
        oldest->bytes = bytes;
        std::memcpy(oldest->data, data, bytes);
        oldest->age = ++clock;
        return true;
    }
};
Retained retained;

struct WeightWindow {
    std::string path;
    unsigned limit = 0, cached = 0;
    bool ready = false, from_retained = false;
    Reader reader;
    uint64_t size = 0, start = 0, valid = 0, transferred = 0, delivered = 0;
    bool disabled = false;
    static constexpr uint64_t page = ps5sd::WeightPlan::page;
    static_assert(Reader::block == ps5sd::WeightPlan::block, "APR window size mismatch");
    ps5sd::WeightPlan plan;
    uintptr_t owner = 0;
    bool hint = false, verified = false;
    uint64_t used = 0;

    ~WeightWindow() { spare.release(); }

    void retire() {
        if (!from_retained && used < valid) perf::add(perf::apr_discard_bytes, valid - used);
        used = valid = 0;
    }
    // At most one command is in flight. Its command storage and destination
    // stay live until wait succeeds, even on a seek or an early loader exit.
    Reader::dmem_block spare;
    ps5_ampr_cb cb{};
    uint32_t job = 0;
    uint64_t pending_start = 0, pending_len = 0;
    unsigned submitted = 0, hits = 0;
    bool pending = false, uncertain = false, prefetch = false;

    bool submit(uint64_t at, uint64_t len, uint8_t* dst) {
        if (pending || uncertain || at >= size) return false;
        pending_start = at;
        pending_len = std::min<uint64_t>(std::min<uint64_t>(Reader::block, len), size - at);
        pending_len -= pending_len % page;
        if (!pending_len) return false;
        Reader::init_cb(cb, reader.cmd.va, Reader::CMD_SLOT_BYTES);
        if (!Reader::add_read_cmds(cb, reader.id, dst, pending_len, at)) return false;
        const int rc = sceKernelAprSubmitCommandBufferAndGetId(&cb, 1, &job);
        if (rc) {
            std::printf("ps5sd: APRLOAD submit rc=%#x\n", (unsigned)rc);
            return false;
        }
        pending = true;
        perf::add(perf::apr_submits);
        perf::add(perf::apr_bytes, pending_len);
        perf::record(hint ? 'H' : 'A', reader.id, at, pending_len);
        return true;
    }

    bool finish() {
        if (!pending) return !uncertain;
        const uint64_t begin = perf::enabled() ? perf::now() : 0;
        const int rc = sceKernelAprWaitCommandBuffer(job);
        pending = false;
        if (begin) {
            const auto spent = perf::now() - begin;
            perf::add(perf::apr_wait_us, spent);
            if (hint) perf::add(perf::apr_hint_wait_us, spent);
        }
        if (rc) {
            perf::add(perf::apr_wait_errors);
            uncertain = true;
            apr_wait_failed.store(true);
            std::printf("ps5sd: APRLOAD wait rc=%#x, retaining DMA buffers until exit\n", (unsigned)rc);
            return false;
        }
        transferred += pending_len;
        return true;
    }

    void lookahead(uint64_t end) {
        if (!prefetch || pending || ready || end - start < valid / 2) return;
        const auto span = plan.window(start + valid, size, true);
        if (span.at == span.end) return;
        const auto len = span.end - span.at;
        if (retained.access(limit, path, span.at, len, spare.va, false)) {
            pending_start = span.at;
            pending_len = len;
            ready = true;
            return;
        }
        if (submit(span.at, len, spare.va)) {
            ++submitted;
            perf::add(perf::apr_prefetches);
        } else {
            prefetch = false;
            std::printf("ps5sd: APRLOAD prefetch unavailable, using synchronous APR\n");
        }
    }

    bool accept(int fd, bool from_cache) {
        start = pending_start;
        valid = pending_len;
        from_retained = from_cache;
        if (!verified) {
            // Includes an adopted hint. The descriptor belongs to the actual
            // demand open. Only use command storage after a successful wait.
            perf::add(perf::apr_page_checks);
            perf::Timer verify_timer(perf::apr_verify_us);
            auto* reference = reader.cmd.va + Reader::CMD_SLOT_BYTES;
            ssize_t got;
            do {
                got = ::pread(fd, reference, page, (off_t)start);
            } while (got < 0 && errno == EINTR);
            if (got != (ssize_t)page || std::memcmp(reference, reader.data.va, page)) {
                std::printf("ps5sd: APRLOAD first page verification failed\n");
                return false;
            }
            verified = true;
            std::printf("ps5sd: APRLOAD first page OK\n");
        }
        if (from_cache) {
            ++cached;
            perf::add(perf::apr_cache_hits);
        } else {
            retained.access(limit, path, start, valid, reader.data.va, true);
        }
        return true;
    }

    bool fill(int fd, uint64_t off) {
        retire();
        if (pending || ready) {
            const bool from_cache = ready, from_hint = hint;
            ready = false;
            if (!finish()) return false;
            hint = false;
            if (off >= pending_start && off - pending_start < pending_len) {
                std::swap(reader.data, spare);
                if (!accept(fd, from_cache)) return false;
                if (from_hint) {
                    perf::add(perf::apr_hint_hits);
                } else if (!from_cache) {
                    ++hits;
                    perf::add(perf::apr_prefetch_hits);
                }
                return true;
            }
            if (!from_cache) perf::add(perf::apr_discard_bytes, pending_len);
        }
        const auto span = plan.window(off, size, false);
        const auto len = span.end - span.at;
        if (!len) return false;
        // Even the first window can be retained. accept() still compares its
        // first page with this open's descriptor before copying any weights.
        if (retained.access(limit, path, span.at, len, reader.data.va, false)) {
            pending_start = span.at;
            pending_len = len;
            return accept(fd, true);
        }
        if (!submit(span.at, len, reader.data.va) || !finish()) return false;
        return accept(fd, false);
    }
};

// The pool has one slot: an idle reader or a single speculative read, never
// an alias of an active loader. A failed wait pins both allocations and the
// command object until process exit. Never put that object back in the pool.
std::mutex pool_mutex;
WeightWindow* idle_window = nullptr;

WeightWindow* take_window(uintptr_t owner = 0, bool idle_only = false) {
    std::lock_guard<std::mutex> guard(pool_mutex);
    if (!idle_window || (owner && idle_window->owner != owner) ||
        (idle_only && (idle_window->pending || idle_window->hint))) return nullptr;
    auto* w = idle_window;
    idle_window = nullptr;
    return w;
}

// Keep the ID only with the live reader. The title is immutable. A verified
// idle reader or an in-flight hint can supply its binding to the same file.
// The demand descriptor still has to pass fstat and first-page verification.
WeightWindow* take_bound_window(const char* path, uint64_t expected) {
    std::lock_guard<std::mutex> guard(pool_mutex);
    auto* w = idle_window;
    if (!w || w->disabled || w->uncertain || w->reader.id == Reader::INVALID_ID ||
        w->path != path || w->size < Reader::block || (expected && w->size != expected)) return nullptr;
    const bool idle = w->verified && !w->hint && !w->pending;
    const bool adopting = expected && w->hint && w->pending;
    if (!idle && !adopting) return nullptr;
    idle_window = nullptr;
    return w;
}

bool settle(WeightWindow* w) {
    if (w->pending) perf::add(perf::apr_discard_bytes, w->pending_len);
    if (!w->finish()) return false;
    w->retire();
    w->ready = w->hint = false;
    w->owner = 0;
    return true;
}

void park(WeightWindow* w) {
    if (perf::segment_reads() && !w->disabled && !apr_wait_failed.load()) {
        std::lock_guard<std::mutex> guard(pool_mutex);
        if (!idle_window) {
            idle_window = w;
            return;
        }
    }
    if (settle(w)) delete w;
}

bool eligible(const char* path) {
    if (apr_wait_failed.load() || !path ||
        (std::strncmp(path, "/app0/models/", 13) && std::strncmp(path, "/app0/loras/", 12)) ||
        std::strstr(path, "/../") || std::strstr(path, "//")) return false;
    const char* setting = std::getenv("PS5SD_APR");
    return !setting || std::strcmp(setting, "0");
}

WeightWindow* acquire(const char* path, uint64_t expected, bool speculative) {
    uint32_t bad = 0, id = Reader::INVALID_ID;
    uint64_t size = 0;
    auto* prior = perf::reuse_apr_id() ? take_bound_window(path, expected) : nullptr;
    if (prior) {
        id = prior->reader.id;
        size = prior->size;
        perf::add(perf::apr_id_reuses);
    } else {
        {
            perf::add(perf::apr_resolves);
            perf::Timer resolve_timer(perf::apr_resolve_us);
            if (sceKernelAprResolveFilepathsToIds(&path, 1, &id, &bad) || id == Reader::INVALID_ID ||
                sceKernelAprGetFileSize(id, &size) || size < Reader::block || (expected && size != expected)) return nullptr;
        }
        prior = perf::segment_reads() ? take_window() : nullptr;
    }
    if (prior) {
        perf::add(perf::apr_reuses);
        if (!speculative && prior->hint && prior->path == path && prior->reader.id == id && prior->size == size)
            return prior;
        if (!settle(prior)) return nullptr;
    }
    // No pending DMA from here to release().
    std::unique_ptr<WeightWindow> w(prior ? prior : new (std::nothrow) WeightWindow());
    if (!w) return nullptr;
    auto& r = w->reader;
    if ((!r.cmd.va && !r.cmd.alloc(Reader::CMD_POOL_BYTES, 3, 0xf3)) ||
        (!r.data.va && !r.data.alloc(Reader::block, 0, 0xf3))) return nullptr;
    r.id = id;
    w->path = path;
    w->size = size;
    w->plan.spans.clear();
    w->start = w->transferred = w->delivered = 0;
    w->submitted = w->cached = w->hits = 0;
    w->verified = false;
    w->limit = cache_limit();
    const char* opt = std::getenv("PS5SD_APR_PREFETCH");
    w->prefetch = (!opt || std::strcmp(opt, "0")) && size > Reader::block &&
                  (w->spare.va || w->spare.alloc(Reader::block, 0, 0xf3));
    return w.release();
}
} // namespace

extern "C" void* ps5sd_weights_open(const char* path, int fd) {
    if (fd < 0 || !eligible(path)) return nullptr;
    struct stat st{};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < (off_t)Reader::block) return nullptr;
    try {
        auto* w = acquire(path, (uint64_t)st.st_size, false);
        if (!w) {
            perf::add(perf::apr_fallbacks);
            std::printf("ps5sd: APRLOAD setup failed, using pread %s\n", path);
        } else {
            std::printf("ps5sd: APRLOAD open %s prefetch=%d\n", path, (int)w->prefetch);
        }
        return w;
    } catch (const std::bad_alloc&) {
        perf::add(perf::apr_fallbacks);
        return nullptr;
    }
}

void ps5sd_weights_plan(void* handle, ps5sd::WeightPlan&& plan) {
    static_cast<WeightWindow*>(handle)->plan = std::move(plan);
}

extern "C" void ps5sd_weights_hint(uintptr_t owner, const char* path, uint64_t at, uint64_t bytes) {
    if (!perf::segment_reads() || !eligible(path) || !owner || !bytes || at % WeightWindow::page) return;
    if (retained.access(cache_limit(), path, at, bytes, nullptr, false)) return;
    auto* w = acquire(path, 0, true);
    if (!w) return;
    if (w->prefetch) {
        w->hint = true;
        w->owner = owner;
        if (w->submit(at, bytes, w->spare.va)) {
            perf::add(perf::apr_hints);
            perf::add(perf::apr_hint_bytes, w->pending_len);
        } else {
            w->owner = 0;
            w->hint = false;
        }
    }
    park(w);
}

extern "C" void ps5sd_weights_end(uintptr_t owner) {
    if (!owner || !perf::segment_reads()) return;
    auto* w = take_window(owner);
    if (w && settle(w)) park(w);
}

extern "C" bool ps5sd_weights_trim(bool idle_only) {
    bool freed = retained.trim();
    auto* w = take_window(0, idle_only);
    if (w && settle(w)) {
        delete w;
        freed = true;
    }
    if (freed) perf::add(perf::cache_trims);
    return freed;
}

extern "C" bool ps5sd_weights_read(void* handle, int fd, char* dst, size_t n, uint64_t off) {
    auto* w = static_cast<WeightWindow*>(handle);
    if (!w || w->disabled || off > w->size || n > w->size - off) return false;
    perf::record('R', w->reader.id, off, n);
    while (n) {
        if (off < w->start || off - w->start >= w->valid) {
            // Leave the short final page to pread, without re-reading the tensor.
            if (w->size - off <= w->size % WeightWindow::page) {
                perf::Timer timer(perf::pread_us);
                while (n) {
                    const auto got = ::pread(fd, dst, n, (off_t)off);
                    if (got < 0 && errno == EINTR) continue;
                    if (got <= 0) return false;
                    perf::add(perf::pread_bytes, got);
                    n -= got;
                    dst += got;
                    off += got;
                }
                return true;
            }
            if (!w->fill(fd, off)) {
                perf::add(perf::apr_fallbacks);
                w->disabled = true;
                std::printf("ps5sd: APRLOAD fallback to pread at %llu\n", (unsigned long long)off);
                return false; // outer reader retries the entire request
            }
        }
        const size_t pos = (size_t)(off - w->start);
        const size_t take = std::min<size_t>(n, w->valid - pos);
        w->lookahead(off + take);
        {
            perf::Timer timer(perf::apr_copy_us);
            std::memcpy(dst, w->reader.data.va + pos, take);
        }
        perf::add(perf::apr_delivered_bytes, take);
        w->used += take;
        w->delivered += take;
        n -= take;
        dst += take;
        off += take;
    }
    return true;
}

extern "C" void ps5sd_weights_close(void* handle) {
    auto* w = static_cast<WeightWindow*>(handle);
    if (!w) return;
    if (!settle(w)) return; // quarantine an uncertain command and all its memory
    std::printf("ps5sd: APRLOAD prefetch hits=%u submitted=%u cache_hits=%u\n", w->hits, w->submitted, w->cached);
    std::printf("ps5sd: APRLOAD fetched %.2f MiB, copied %.2f MiB%s\n",
                w->transferred / 1048576., w->delivered / 1048576., w->disabled ? " (fallback)" : "");
    park(w);
}
