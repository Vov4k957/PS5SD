// SPDX-License-Identifier: GPL-3.0-or-later
// No checkpoint, console or network required. These are admission checks, not a memory benchmark.
#include "mem_fit.hpp"
#include "moss_chinoll.hpp"
#include <cstdio>
#include <limits>

int main() {
    using namespace sd::moss_chinoll;
    int failures = 0;
    auto check = [&](bool ok, const char * what) {
        if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++failures; }
    };
    constexpr uint64_t mib = 1ull << 20;
    constexpr uint64_t need = dit_bytes + adapter_bytes + ps5sd::kRunReserve;
    auto fits = [](uint64_t pool, uint64_t free, uint64_t largest) {
        return memory_error(pool, free, largest, ps5sd::kRunReserve).empty();
    };
    check(!fits(11712 * mib, 10923 * mib, 5256 * mib), "BF16 reserve on FAT");
    check(!fits(need - 1, need - 1, need - 1), "one byte below reserve");
    check(!fits(need, need - 1, 1024 * mib), "live free below reserve");
    check(!fits(need, need, 394 * mib), "fragmented pool");
    check(!fits(need, need, 0) && !fits(0, 0, 0), "unavailable telemetry");
    check(fits(need, need, 884 * mib), "boundary");

    std::map<std::string, float> manual;
    auto job = manual;
    check(select_adapter(filename, job, false).empty() && job.at(filename) == 1.f, "auto");
    check(select_adapter(filename, job, false).empty() && job.size() == 1 && job.at(filename) == 1.f, "no duplicate");
    check(manual.empty(), "no automatic entry in the next job");
    manual[filename] = .65f;
    job = manual;
    check(select_adapter(filename, job, false).empty() && job == manual, "keep manual strength");
    job[filename] = 0.f;
    check(!select_adapter(filename, job, false).empty() && job.at(filename) == 0.f, "manual off");
    job[filename] = std::numeric_limits<float>::quiet_NaN();
    check(!select_adapter(filename, job, false).empty(), "NaN");
    job = { { "other", .3f } };
    check(!select_adapter(filename, job, false).empty() && job.size() == 1 && job.count("other"), "no replacement");
    job.clear();
    check(!select_adapter("", job, false).empty() && !select_adapter(filename, job, true).empty() && job.empty(),
          "no fallback");

    uint8_t sample = 0;
    sd_image_t image{128, 128, 3, &sample};
    auto get = [&](int) { return image; };
    for (int n = 1; n <= 4; ++n) check(valid_images(192, 352, n, get), "small reference");
    check(!valid_images(192, 352, 5, get) && !valid_images(192, 352, 0, get), "count");
    check(!valid_images(416, 608, 1, get) && !valid_images(193, 352, 1, get), "output");
    image.width = image.height = 256;
    check(valid_images(128, 128, 1, get) && !valid_images(128, 128, 2, get), "shared reference budget");
    return failures ? 1 : 0;
}
