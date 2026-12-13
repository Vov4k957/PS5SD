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

// One window per loader worker. Only the aligned direct-memory buffer is
// exposed to APR. Tensor offsets and destinations can have arbitrary alignment.
namespace {
std::atomic<bool> apr_wait_failed{false};
struct WeightWindow {
    Reader reader;
    uint64_t size = 0, start = 0, valid = 0, transferred = 0, delivered = 0;
    bool disabled = false;
    static constexpr uint64_t page = 16384;
    bool fill(int fd, uint64_t off) {
        start = off - off % page;
        valid = std::min<uint64_t>(Reader::block, size - start);
        valid -= valid % page;
        if (!valid) return false;
        ps5_ampr_cb cb{};
        Reader::init_cb(cb, reader.cmd.va, Reader::CMD_SLOT_BYTES);
        if (!Reader::add_read_cmds(cb, reader.id, reader.data.va, valid, start)) return false;
        uint32_t job = 0;
        int rc = sceKernelAprSubmitCommandBufferAndGetId(&cb, 1, &job);
        if (!rc) {
            rc = sceKernelAprWaitCommandBuffer(job);
            if (rc) {
                // Completion is uncertain. Never recycle a possible DMA target.
                apr_wait_failed.store(true);
                reader.cmd = {};
                reader.data = {};
            }
        }
        if (rc) {
            std::printf("ps5sd: APRLOAD command rc=%#x\n", (unsigned)rc);
            return false;
        }
        if (!transferred) {
            // The command has finished. Reuse its spare space for a reference read.
            auto *reference = reader.cmd.va + Reader::CMD_SLOT_BYTES;
            if (::pread(fd, reference, page, (off_t)start) != (ssize_t)page ||
                std::memcmp(reference, reader.data.va, page)) {
                std::printf("ps5sd: APRLOAD first page verification failed\n");
                return false;
            }
            std::printf("ps5sd: APRLOAD first page OK\n");
        }
        transferred += valid;
        return true;
    }
};
}

extern "C" void* ps5sd_weights_open(const char* path, int fd) {
    if (apr_wait_failed.load()) return nullptr;
    if (fd < 0 || !path || std::strncmp(path, "/app0/models/", 13) ||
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
    std::printf("ps5sd: APRLOAD open %s\n", path);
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
    std::printf("ps5sd: APRLOAD fetched %.2f MiB, copied %.2f MiB%s\n",
                w->transferred / 1048576., w->delivered / 1048576., w->disabled ? " (fallback)" : "");
    delete w;
}
