// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <new>
#include <vector>

namespace ps5sd {

// Owned by one LLM runner for an immutable, packaged Qwen3-8B table. Store
// raw Q8_0 rows, never floats. Read adjacent misses in file order and scatter
// back to the original compact table slots. GGML still does the lookup.
class KleinRows {
    static constexpr size_t slots = 256;
    static constexpr size_t batch = 16;
    static constexpr size_t stride = 4096 / 32 * 34;
    std::vector<uint8_t> bytes;
    int32_t tags[slots]{};
    size_t hand = 0;

public:
    template<class Read>
    bool gather(const std::map<int32_t, int32_t>& ids, size_t row_size, std::vector<uint8_t>& output,
                Read read, uint64_t& hits) {
        if (row_size != stride || ids.size() > output.size() / stride) return false;
        for (const auto& pair : ids) {
            if (pair.first < 0 || pair.second < 0 || size_t(pair.second) >= output.size() / stride) return false;
        }
        if (bytes.empty()) {
            try {
                bytes.resize((slots + batch) * stride);
                std::fill_n(tags, slots, -1);
            } catch (const std::bad_alloc&) {
                return false;
            }
        }
        // A prompt often shares framing and padding tokens with its predecessor.
        // Look up *all* residents before replacing any. Token numbers are not a
        // hash: ids 42, 298, ... must be able to coexist. The index lives on the
        // stack and is bounded even when the prompt exceeds the cache capacity.
        std::array<int32_t, slots> warm;
        std::array<bool, slots> keep{};
        size_t used = 0;
        for (size_t i = 0; i < slots; ++i) {
            if (tags[i] < 0) continue;
            const auto dest = ids.find(tags[i]);
            if (dest == ids.end()) continue;
            std::memcpy(output.data() + dest->second * stride, bytes.data() + i * stride, stride);
            keep[i] = true;
            warm[used++] = tags[i];
        }
        const size_t found = used;
        hits += found;
        if (found == ids.size()) return true;
        std::sort(warm.begin(), warm.begin() + found);

        auto* scratch = bytes.data() + slots * stride;
        auto it = ids.begin();
        size_t next = 0;
        while (it != ids.end()) {
            const auto token = it->first;
            if (next < found && warm[next] == token) {
                ++next;
                ++it;
                continue;
            }
            auto start = it;
            size_t n = 0;
            do {
                ++n;
                ++it;
            } while (n < batch && it != ids.end() && it->first == int64_t(token) + int64_t(n) &&
                     (next == found || it->first != warm[next]));
            read(token, scratch, n * stride);
            for (size_t j = 0; j < n; ++j, ++start) {
                std::memcpy(output.data() + start->second * stride, scratch + j * stride, stride);
                // Keep hits through a burst of new ids. Once full, stream the
                // rest into the original compact table without extra storage.
                if (used == slots) continue;
                while (keep[hand]) hand = (hand + 1) % slots;
                std::memcpy(bytes.data() + hand * stride, scratch + j * stride, stride);
                tags[hand] = start->first;
                keep[hand] = true;
                hand = (hand + 1) % slots;
                ++used;
            }
        }
        return true;
    }
};

} // namespace ps5sd
