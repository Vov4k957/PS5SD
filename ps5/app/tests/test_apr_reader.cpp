// SPDX-License-Identifier: GPL-3.0-or-later
// Link the ordinary reader to a POSIX host implementation of the small APR
// interface it uses. No console, title mount, SDK, model files or server.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ps5sd_perf.hpp"
#include "weight_plan.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

extern "C" void* ps5sd_weights_open(const char*, int);
extern "C" bool ps5sd_weights_read(void*, int, char*, size_t, uint64_t);
extern "C" void ps5sd_weights_close(void*);
extern "C" void ps5sd_weights_hint(uintptr_t, const char*, uint64_t, uint64_t);
extern "C" void ps5sd_weights_end(uintptr_t);
extern "C" bool ps5sd_weights_trim(bool);
void ps5sd_weights_plan(void*, ps5sd::WeightPlan&&);

namespace {
using Plan = ps5sd::WeightPlan;
namespace perf = ps5sd::perf;
constexpr auto page = Plan::page;
constexpr auto length = Plan::block + 2 * page + 7;
constexpr const char* net = "/app0/models/diffusion_models/model.safetensors";
constexpr const char* text = "/app0/models/text_encoders/8B.gguf";
struct Transfer {
    unsigned char* dst;
    uint64_t len, offset;
};
std::vector<Transfer> transfers;
unsigned resolves = 0, sizes = 0, allocated = 0, waits = 0;
uint32_t expected_id = 1;
bool in_flight = false, corrupt = false;
int source = -1;

uint64_t count(perf::Counter key) { return perf::snapshot().values[key]; }

// Read only a small fraction of one page to keep the test independent of
// the sequential prefetch threshold.
bool demand(const char* path, uint64_t at) {
    auto* handle = ps5sd_weights_open(path, source);
    assert(handle);
    Plan plan;
    assert(plan.add(at, page));
    ps5sd_weights_plan(handle, std::move(plan));
    std::array<char, 37> bytes{}, expected{};
    const auto offset = at + 3;
    const bool ok = ps5sd_weights_read(handle, source, bytes.data(), bytes.size(), offset);
    ps5sd_weights_close(handle);
    assert(!in_flight);
    assert(::pread(source, expected.data(), expected.size(), offset) == static_cast<ssize_t>(expected.size()));
    if (ok) assert(bytes == expected);
    return ok;
}
}  // namespace

// Each submission becomes visible only after a successful wait. Command
// storage is opaque to the stub. There is one worker and one outstanding job.
extern "C" {
struct ps5_ampr_cb;
int sceKernelAprResolveFilepathsToIds(const char** paths, uint32_t n, uint32_t* ids, uint32_t*) {
    assert(n == 1 && (!std::strcmp(*paths, net) || !std::strcmp(*paths, text)));
    *ids = !std::strcmp(*paths, net) ? 1 : 2;
    ++resolves;
    return 0;
}
int sceKernelAprGetFileSize(uint32_t id, uint64_t* size) {
    assert(id == 1 || id == 2);
    ++sizes;
    *size = length;
    return 0;
}
size_t sceKernelGetDirectMemorySize() { return 64u << 20; }
int sceKernelAllocateDirectMemory(int64_t, int64_t, size_t, size_t, int, int64_t* phys) {
    *phys = ++allocated;
    return 0;
}
int sceKernelMapDirectMemory(void** addr, size_t len, int, int, int64_t, size_t) {
    *addr = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return *addr == MAP_FAILED ? -1 : 0;
}
int sceKernelReleaseDirectMemory(int64_t, size_t) {
    assert(allocated && !in_flight);
    --allocated;
    return 0;
}
int sceAmprCommandBufferConstructor(ps5_ampr_cb*) { return 0; }
int sceAmprCommandBufferReset(ps5_ampr_cb*) { return 0; }
int sceAmprCommandBufferSetBuffer(ps5_ampr_cb*, void*, uint32_t) { return 0; }
uint32_t sceAmprCommandBufferGetCurrentOffset(ps5_ampr_cb*) { return 0; }
int sceAmprAprCommandBufferConstructor(ps5_ampr_cb*, uint64_t*, uint64_t*) { return 0; }
int sceAmprAprCommandBufferReadFile(ps5_ampr_cb*, uint64_t*, uint64_t*, uint32_t id,
                                    void* dst, uint64_t size, uint64_t off) {
    assert(!in_flight && id == expected_id && off + size <= length);
    assert(size > 0 && size % page == 0 && off % page == 0);
    transfers.push_back({static_cast<unsigned char*>(dst), size, off});
    return 0;
}
int sceKernelAprSubmitCommandBufferAndGetId(ps5_ampr_cb*, uint32_t, uint32_t* job) {
    assert(!in_flight && !transfers.empty());
    in_flight = true;
    *job = waits + 1;
    return 0;
}
int sceKernelAprWaitCommandBuffer(uint32_t job) {
    assert(in_flight && job == waits + 1);
    for (const auto& t : transfers) {
        assert(::pread(source, t.dst, t.len, t.offset) == static_cast<ssize_t>(t.len));
        if (corrupt) t.dst[0] ^= 0x80;
    }
    transfers.clear();
    in_flight = false;
    ++waits;
    return 0;
}
}  // extern "C"

int main(int argc, char** argv) {
    assert(argc == 2);
    const bool reuse = !std::strcmp(argv[1], "1");
    assert(::setenv("PS5SD_APR_REUSE_ID", argv[1], 1) == 0);
    for (const auto* key : {"PS5SD_APR", "PS5SD_APR_SEGMENT", "PS5SD_APR_PREFETCH"})
        assert(::setenv(key, "1", 1) == 0);
    assert(::setenv("PS5SD_APR_CACHE_MIB", "0", 1) == 0);
    perf::state().level = 1;
    auto* file = std::tmpfile();
    assert(file);
    source = ::fileno(file);
    std::array<unsigned char, page> data{};
    for (uint64_t pos = 0; pos < length; pos += page) {
        data.fill(static_cast<unsigned char>(pos / page + 1));
        const auto n = std::min(page, length - pos);
        assert(std::fwrite(data.data(), 1, n, file) == n);
    }
    assert(std::fflush(file) == 0);
    // A wrapped offset would read byte 1 of the fixture. No large file
    // is needed and the out-of-range read must leave its length unchanged.
    struct stat status{};
    static_assert(sizeof(off_t) >= 8 && sizeof(status.st_size) >= 8, "weight offsets must be 64-bit");
    unsigned char byte = 0;
    assert(::pread(source, &byte, 1, (uint64_t{1} << 32) + 1) == 0);
    assert(::fstat(source, &status) == 0 && static_cast<uint64_t>(status.st_size) == length);
    assert(!ps5sd_weights_open("/data/PS5SD/models/download.gguf", source));
    assert(!ps5sd_weights_open("/app0/models/../other", source));
    assert(!resolves);

    ps5sd_weights_hint(5, net, 0, page);
    assert(in_flight && !ps5sd_weights_trim(true));
    ps5sd_weights_end(7);
    assert(in_flight && resolves == 1);
    assert(demand(net, 0) && count(perf::apr_hint_hits) == 1);
    assert(demand(net, page));
    assert(resolves == (reuse ? 1u : 3u) && sizes == resolves);
    assert(count(perf::apr_id_reuses) == (reuse ? 2u : 0u));
    assert(count(perf::apr_page_checks) == 2 && count(perf::apr_delivered_bytes) == 74);

    // An identical byte count is insufficient for a different file.
    expected_id = 2;
    const auto before_change = resolves;
    assert(demand(text, 2 * page) && resolves == before_change + 1);
    auto* shorter = std::tmpfile();
    assert(shorter && ::ftruncate(::fileno(shorter), Plan::block) == 0);
    assert(!ps5sd_weights_open(text, ::fileno(shorter)) && resolves == before_change + 2);
    assert(std::fclose(shorter) == 0);

    // A canceled hint never supplied a validated page for the idle reader.
    ps5sd_weights_hint(9, text, page, page);
    assert(in_flight);
    ps5sd_weights_end(9);
    const auto after_cancel = resolves;
    assert(!in_flight && demand(text, 0) && resolves == after_cancel + 1);
    assert(ps5sd_weights_trim(false) && !allocated);
    const auto after_trim = resolves;
    assert(demand(text, page) && resolves == after_trim + 1);

    // Even a confirmed identity must never bypass the descriptor comparison.
    corrupt = true;
    const auto checked = count(perf::apr_page_checks);
    assert(!demand(text, page) && count(perf::apr_page_checks) == checked + 1);
    assert(!allocated && !in_flight && count(perf::apr_fallbacks) == 2);
    assert(count(perf::apr_resolves) == resolves && sizes == resolves);
    // The first window of a repeated open can already be in the optional
    // immutable package cache. A hint must neither duplicate nor consume it.
    corrupt = false;
    // A malformed budget must not reserve memory from the model's pool.
    for (const char* value : {"8MB", "9", "129", "16.0", "9999999999999999999999", "-8"}) {
        assert(::setenv("PS5SD_APR_CACHE_MIB", value, 1) == 0);
        const auto initial = waits;
        assert(demand(text, 3 * page) && demand(text, 3 * page));
        assert(waits == initial + 2 && count(perf::apr_cache_hits) == 0);
        assert(ps5sd_weights_trim(false) && !allocated);
    }
    assert(::setenv("PS5SD_APR_CACHE_MIB", "8", 1) == 0);
    const auto at = 3 * page;
    const auto start = waits;
    assert(demand(text, at) && waits == start + 1);
    const auto verified = count(perf::apr_page_checks);
    const auto discarded = count(perf::apr_discard_bytes);
    const auto delivered = count(perf::apr_delivered_bytes);
    const auto transferred = count(perf::apr_bytes);
    assert(demand(text, at) && waits == start + 1);
    ps5sd_weights_hint(11, text, at, page);
    assert(!in_flight && demand(text, at));
    ps5sd_weights_end(11);
    assert(waits == start + 1 && count(perf::apr_cache_hits) == 2);
    assert(count(perf::apr_page_checks) == verified + 2 && count(perf::apr_bytes) == transferred);
    assert(count(perf::apr_delivered_bytes) == delivered + 74 && count(perf::apr_discard_bytes) == discarded);

    // Check the bytes against the new descriptor, even on an exact cache hit.
    auto* different = std::tmpfile();
    assert(different && ::ftruncate(::fileno(different), length) == 0);
    source = ::fileno(different);
    assert(!demand(text, at) && waits == start + 1);
    assert(count(perf::apr_page_checks) == verified + 3 && count(perf::apr_fallbacks) == 3);
    assert(count(perf::apr_cache_hits) == 2 && !allocated);
    source = ::fileno(file);
    assert(std::fclose(different) == 0);

    // A different path must miss. A pressure trim must evict the new entry.
    expected_id = 1;
    assert(demand(net, at) && waits == start + 2);
    assert(ps5sd_weights_trim(false) && !allocated);
    assert(demand(net, at) && waits == start + 3);
    assert(ps5sd_weights_trim(false) && !allocated && !in_flight);
    assert(std::fclose(file) == 0);
}
