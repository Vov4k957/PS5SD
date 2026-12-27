// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <tuple>
#include <vector>

namespace ps5sd {

// A key identifies the encoder *inside this process*. Reset on runner,
// model or adapter changes. Only the exact post-resize tensor is compared.
// Non-empty extension tiling strings are deliberately ineligible.
struct PhotoKey {
    const void* owner;
    const void* vae;
    uint64_t revision;
    int version, threads;
    bool circular_x, circular_y, tiled, temporal;
    int tile_w, tile_h;
    float overlap, rel_w, rel_h;

    auto fields() const {
        return std::tie(owner, vae, revision, version, threads, circular_x, circular_y,
                        tiled, temporal, tile_w, tile_h, overlap, rel_w, rel_h);
    }
};

// One CPU entry for the one active title worker. No files. Copy values out
// before the VAE samples them, which can mutate or consume the tensor.
class PhotoCache {
    static constexpr size_t max_values = (32u << 20) / sizeof(float);
    struct Entry {
        PhotoKey key{};
        std::vector<int64_t> shape, encoded_shape;
        std::vector<float> input, encoded;
        uint64_t cost_us = 0;
    } entry;
    std::mutex mutex;

public:
    bool clear() {
        std::lock_guard<std::mutex> lock(mutex);
        const bool kept = !entry.encoded.empty();
        entry = {};
        return kept;
    }

    template<class Tensor>
    bool get(const PhotoKey& key, const Tensor& x, Tensor& raw, uint64_t& cost_us) {
        std::lock_guard<std::mutex> lock(mutex);
        if (entry.encoded.empty()) return false;
        if (entry.key.fields() == key.fields() && entry.shape == x.shape() &&
            entry.input.size() == x.values().size() &&
            std::memcmp(entry.input.data(), x.data(), entry.input.size() * sizeof(float)) == 0) {
            try {
                raw = Tensor(entry.encoded_shape, entry.encoded);
                cost_us = entry.cost_us;
                return true;
            } catch (const std::bad_alloc&) {
                // Release the saved entry before normal encoding.
            }
        }
        entry = {};
        return false;
    }

    template<class Tensor>
    size_t save(const PhotoKey& key, const Tensor& x, const Tensor& raw, uint64_t cost_us) {
        const auto n = x.values().size(), m = raw.values().size();
        if (!n || !m || n > max_values || m > max_values - n) return 0;
        std::lock_guard<std::mutex> lock(mutex);
        entry = {};
        try {
            entry = {key, x.shape(), raw.shape(), x.values(), raw.values(), cost_us};
            return (n + m) * sizeof(float);
        } catch (const std::bad_alloc&) {
            return 0;
        }
    }
};

inline PhotoCache& photo_cache() {
    static PhotoCache cache;
    return cache;
}

} // namespace ps5sd
