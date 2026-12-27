// SPDX-License-Identifier: GPL-3.0-or-later
#include "klein_condition.hpp"
#include "klein_package.hpp"
#include "models.hpp"
#include "mem_fit.hpp"
#include "net_family.hpp"
#include "ps5sd_perf.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <mutex>
#include <sys/stat.h>
#include "lora_info.hpp"

namespace ps5sd::klein {
namespace {
constexpr char saved[] = "/data/PS5SD/klein-condition.bin";
constexpr char pending[] = "/data/PS5SD/klein-condition.bin.tmp";
constexpr uint64_t max_floats = (64u << 20) / sizeof(float);
std::mutex mutex;
bool ready = false;
Key scope{};

struct Hash {
    Sha256 digest;
    void append(const void* data, size_t bytes) {
        const uint64_t length = bytes;
        digest.update(&length, sizeof(length));
        if (bytes) digest.update(data, bytes);
    }
    void text(const std::string& value) { append(value.data(), value.size()); }
    bool finish(Key& out) noexcept {
        try {
            const auto hex = digest.finish();
            if (hex.size() != out.size()) return false;
            std::copy(hex.begin(), hex.end(), out.begin());
            return true;
        } catch (...) {
            return false;
        }
    }
};

uint64_t size_of(const std::string& path) {
    struct stat s{};
    return stat(path.c_str(), &s) == 0 && S_ISREG(s.st_mode) && s.st_size > 0 ? uint64_t(s.st_size) : 0;
}

// Fixed PS5 little-endian record. Never deserialize pointers, model code or
// unchecked tensor dimensions. A partial write cannot replace a good entry.
using Header = std::array<uint64_t, 7>; // magic, rank, up to 4 dimensions, elements
constexpr uint64_t magic = 0x31434b4453355350ull;

bool valid(const Header& h) {
    if (h[0] != magic || !h[1] || h[1] > 4 || !h[6] || h[6] > max_floats) return false;
    uint64_t n = 1;
    for (size_t i = 0; i < h[1]; ++i) {
        const auto d = h[i + 2];
        if (!d || d > max_floats / n) return false;
        n *= d;
    }
    return n == h[6];
}

bool checksum(const Key& key, const Header& h, const std::vector<float>& values, Key& out) {
    Hash digest;
    digest.append(key.data(), key.size());
    digest.append(h.data(), sizeof(h));
    digest.append(values.data(), values.size() * sizeof(float));
    return digest.finish(out);
}
} // namespace

void configure(const std::vector<std::string>& args, const std::vector<std::string>& tuning) noexcept {
    std::lock_guard<std::mutex> guard(mutex);
    ready = false;
    if (perf::enabled()) {
        auto& current = perf::state();
        std::lock_guard<std::mutex> hold(current.stamp_mutex);
        current.stamp.package[0] = current.stamp.denoiser[0] = current.stamp.encoder[0] = 0;
        current.stamp.previous[0] = 0;
        current.stamp.klein_9b_components = false;
        if (args.empty()) ++current.stamp.load_index;
    }
    const bool persist = perf::flag("PS5SD_KLEIN_CONDITION");
    if (args.empty() || !(persist || perf::enabled()) || !perf::flag("PS5SD_PKG_ONLY")) return;
    try {
        if (!package_error(args).empty()) return;
        Inventory sealed;
        const auto title = pkg::root().parent_path();
        if (title.empty() || !sealed.read(title / "ps5sd-inventory.json") ||
            !sealed.covers(title, title / "eboot.bin")) return;
        const auto components = weight_files(args);
        for (const auto& file : components) {
            if (!sealed.covers(title, std::filesystem::u8path(file.second))) return;
        }
        const auto& manifest = sealed.bytes;
        if (perf::enabled()) {
            Hash comparison;
            comparison.text(manifest);
            for (const auto& arg : args) comparison.text(arg);
            for (const auto& row : tuning) {
                const auto key = row.substr(0, row.find('='));
                bool reported = false;
                for (auto known : perf::switches) reported |= (key == known);
                if (!reported) comparison.text(row);
            }
            Key fingerprint{};
            if (comparison.finish(fingerprint)) {
                const auto weights = model_weights(args);
                const auto denoiser = weights.file.empty() ? "" : net_precision(weights.file);
                std::string encoder;
                for (const auto& file : components) {
                    if (file.first == "llm") encoder = net_precision(file.second);
                }
                const bool primary = primary_components(components);
                auto& current = perf::state();
                std::lock_guard<std::mutex> hold(current.stamp_mutex);
                std::copy(fingerprint.begin(), fingerprint.end(), current.stamp.package);
                current.stamp.klein_9b_components = primary;
                std::snprintf(current.stamp.denoiser, sizeof(current.stamp.denoiser), "%s", denoiser.c_str());
                std::snprintf(current.stamp.encoder, sizeof(current.stamp.encoder), "%s", encoder.c_str());
            }
        }
        if (!persist) return;
        Hash hash;
        hash.text("ps5sd/klein/crossattn/1");
        hash.text(manifest);
        const auto count = args.size();
        hash.append(&count, sizeof(count));
        for (const auto& arg : args) hash.text(arg);
        for (const auto& value : tuning) hash.text(value);
        ready = hash.finish(scope);
    } catch (...) {
        ready = false;
    }
}

bool make_key(const std::string& text, std::initializer_list<int64_t> fields, Key& key) noexcept {
    std::lock_guard<std::mutex> guard(mutex);
    if (!ready) return false;
    Hash hash;
    hash.append(scope.data(), scope.size());
    hash.text(text);
    hash.append(fields.begin(), fields.size() * sizeof(int64_t));
    return hash.finish(key);
}

bool load(const Key& key, std::vector<int64_t>& shape, std::vector<float>& values) noexcept {
    try {
        std::unique_ptr<std::FILE, decltype(&std::fclose)> f(std::fopen(saved, "rb"), &std::fclose);
        if (!f) return false;
        Key stored{}, expected{}, actual{};
        Header h{};
        auto read = [&](void* data, size_t bytes) { return std::fread(data, 1, bytes, f.get()) == bytes; };
        if (!read(stored.data(), stored.size()) || stored != key || !read(h.data(), sizeof(h)) || !valid(h) ||
            !read(expected.data(), expected.size()) ||
            size_of(saved) != sizeof(h) + 2 * key.size() + h[6] * sizeof(float)) return false;
        std::vector<float> raw(h[6]);
        if (!read(raw.data(), raw.size() * sizeof(float)) || !checksum(key, h, raw, actual) || actual != expected) return false;
        shape.assign(h.begin() + 2, h.begin() + 2 + h[1]);
        values.swap(raw);
        return true;
    } catch (...) {
        return false;
    }
}

bool save(const Key& key, const std::vector<int64_t>& shape, const std::vector<float>& values) noexcept {
    if (shape.empty() || shape.size() > 4 || values.empty() || values.size() > max_floats) return false;
    Header h{magic, shape.size(), 0, 0, 0, 0, values.size()};
    std::copy(shape.begin(), shape.end(), h.begin() + 2);
    Key sum{};
    if (!valid(h) || !checksum(key, h, values, sum)) return false;
    auto* f = std::fopen(pending, "wb");
    if (!f) return false;
    auto write = [&](const void* data, size_t bytes) { return std::fwrite(data, 1, bytes, f) == bytes; };
    const bool ok = write(key.data(), key.size()) && write(h.data(), sizeof(h)) && write(sum.data(), sum.size()) &&
                    write(values.data(), values.size() * sizeof(float)) && std::fflush(f) == 0;
    if (std::fclose(f) == 0 && ok && std::rename(pending, saved) == 0) return true;
    std::remove(pending);
    return false;
}
} // namespace ps5sd::klein
