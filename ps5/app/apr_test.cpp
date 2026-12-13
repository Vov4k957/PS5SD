// SPDX-License-Identifier: GPL-3.0-or-later
// APR ABI and memory helpers adapted from cobanov/PS5LM, 95dc512,
// patches/0041-ps5-apr-prefetch.patch. Benchmark and packaged weight reader.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <cstdlib>
#include <atomic>
#include <string>
#include <mutex>
#include <new>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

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
            return true;
        }

        void release() {
            if (va != nullptr) {
                munmap(va, size);
                va = nullptr;
            }
            if (phys >= 0) {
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

    bool access(unsigned limit, const std::string& path, uint64_t start, uint64_t bytes,
                uint8_t* data, bool save) {
        if (!limit || !bytes) return false;
        std::lock_guard<std::mutex> guard(mutex);
        auto* oldest = &slots[0];
        for (unsigned i = 0; i < limit; ++i) {
            auto& e = slots[i];
            if (e.data && e.start == start && e.bytes == bytes && e.path == path) {
                if (!save) std::memcpy(data, e.data, bytes);
                e.age = ++clock;
                return true;
            }
            if (e.age < oldest->age) oldest = &e;
        }
        if (!save) return false;
        if (!oldest->data) oldest->data = static_cast<uint8_t*>(std::malloc(Reader::block));
        if (!oldest->data) return false;
        oldest->path = path;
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
    bool ready = false;
    Reader reader;
    uint64_t size = 0, start = 0, valid = 0, transferred = 0, delivered = 0;
    bool disabled = false;
    static constexpr uint64_t page = 16384;
    // At most one command is in flight. Its command storage and destination
    // stay live until wait succeeds, even on a seek or an early loader exit.
    Reader::dmem_block spare;
    ps5_ampr_cb cb{};
    uint32_t job = 0;
    uint64_t pending_start = 0, pending_len = 0;
    unsigned submitted = 0, hits = 0;
    bool pending = false, uncertain = false, prefetch = false;

    bool submit(uint64_t at, uint8_t* dst) {
        if (pending || uncertain || at >= size) return false;
        pending_start = at;
        pending_len = std::min<uint64_t>(Reader::block, size - at);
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
        return true;
    }

    bool finish() {
        if (!pending) return !uncertain;
        const int rc = sceKernelAprWaitCommandBuffer(job);
        pending = false;
        if (rc) {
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
        const uint64_t next = start + valid;
        if (size - next < page) return;
        const uint64_t len = std::min<uint64_t>(Reader::block, size - next);
        if (retained.access(limit, path, next, len - len % page, spare.va, false)) {
            pending_start = next;
            pending_len = len - len % page;
            ready = true;
            return;
        }
        if (submit(next, spare.va)) {
            ++submitted;
        } else {
            prefetch = false;
            std::printf("ps5sd: APRLOAD prefetch unavailable, using synchronous APR\n");
        }
    }

    bool fill(int fd, uint64_t off) {
        if (pending || ready) {
            const bool from_cache = ready;
            ready = false;
            if (!finish()) return false;
            if (off >= pending_start && off - pending_start < pending_len) {
                std::swap(reader.data, spare);
                start = pending_start;
                valid = pending_len;
                if (from_cache) ++cached;
                else {
                    ++hits;
                    retained.access(limit, path, start, valid, reader.data.va, true);
                }
                return true;
            }
        }
        const bool first = transferred == 0;
        const uint64_t at = off - off % page;
        const uint64_t len = std::min<uint64_t>(Reader::block, size - at);
        if (!first && retained.access(limit, path, at, len - len % page, reader.data.va, false)) {
            start = at;
            valid = len - len % page;
            ++cached;
            return true;
        }
        if (!submit(at, reader.data.va) || !finish()) return false;
        start = pending_start;
        valid = pending_len;
        if (first) {
            // The command has finished. Reuse its spare space for a reference read.
            auto *reference = reader.cmd.va + Reader::CMD_SLOT_BYTES;
            if (::pread(fd, reference, page, (off_t)start) != (ssize_t)page ||
                std::memcmp(reference, reader.data.va, page)) {
                std::printf("ps5sd: APRLOAD first page verification failed\n");
                return false;
            }
            std::printf("ps5sd: APRLOAD first page OK\n");
        }
        retained.access(limit, path, start, valid, reader.data.va, true);
        return true;
    }
};
}

extern "C" void* ps5sd_weights_open(const char* path, int fd) {
    if (apr_wait_failed.load()) return nullptr;
    if (fd < 0 || !path || (std::strncmp(path, "/app0/models/", 13) && std::strncmp(path, "/app0/loras/", 12)) ||
        std::strstr(path, "/../") || std::strstr(path, "//")) return nullptr;
    const char* setting = std::getenv("PS5SD_APR");
    if (setting && !std::strcmp(setting, "0")) return nullptr;
    struct stat st{};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < (off_t)Reader::block) return nullptr;
    auto* w = new (std::nothrow) WeightWindow();
    if (!w) return nullptr;
    uint32_t bad = 0;
    auto& r = w->reader;
    if (sceKernelAprResolveFilepathsToIds(&path, 1, &r.id, &bad) || r.id == Reader::INVALID_ID ||
        sceKernelAprGetFileSize(r.id, &w->size) || w->size != (uint64_t)st.st_size ||
        !r.cmd.alloc(Reader::CMD_POOL_BYTES, 3, 0xf3) || !r.data.alloc(Reader::block, 0, 0xf3)) {
        std::printf("ps5sd: APRLOAD setup failed, using pread %s\n", path);
        delete w;
        return nullptr;
    }
    w->path = path;
    const char* cache = std::getenv("PS5SD_APR_CACHE_MIB");
    if (cache) w->limit = (unsigned)std::clamp(std::atoi(cache) / 8, 0, 16);
    const char* opt = std::getenv("PS5SD_APR_PREFETCH");
    if ((!opt || std::strcmp(opt, "0")) && w->size > Reader::block)
        w->prefetch = w->spare.alloc(Reader::block, 0, 0xf3);
    std::printf("ps5sd: APRLOAD open %s prefetch=%d\n", path, (int)w->prefetch);
    return w;
}

extern "C" bool ps5sd_weights_read(void* handle, int fd, char* dst, size_t n, uint64_t off) {
    auto* w = static_cast<WeightWindow*>(handle);
    if (!w || w->disabled || off > w->size || n > w->size - off) return false;
    while (n) {
        if (off < w->start || off - w->start >= w->valid) {
            // Leave the short final page to pread, without re-reading the tensor.
            if (w->size - off <= w->size % WeightWindow::page) {
                while (n) {
                    const auto got = ::pread(fd, dst, n, (off_t)off);
                    if (got < 0 && errno == EINTR) continue;
                    if (got <= 0) return false;
                    n -= got;
                    dst += got;
                    off += got;
                }
                return true;
            }
            if (!w->fill(fd, off)) {
                w->disabled = true;
                std::printf("ps5sd: APRLOAD fallback to pread at %llu\n", (unsigned long long)off);
                return false; // outer reader retries the entire request
            }
        }
        const size_t pos = (size_t)(off - w->start);
        const size_t take = std::min<size_t>(n, w->valid - pos);
        w->lookahead(off + take);
        std::memcpy(dst, w->reader.data.va + pos, take);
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
    if (!w->finish()) return; // quarantine the entire outstanding command and its memory
    w->spare.release();
    std::printf("ps5sd: APRLOAD prefetch hits=%u submitted=%u cache_hits=%u\n", w->hits, w->submitted, w->cached);
    std::printf("ps5sd: APRLOAD fetched %.2f MiB, copied %.2f MiB%s\n",
                w->transferred / 1048576., w->delivered / 1048576., w->disabled ? " (fallback)" : "");
    delete w;
}
