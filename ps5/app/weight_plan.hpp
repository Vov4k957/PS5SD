// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ps5sd {

// Half-open page ranges. A missing or invalid range is never an instruction
// to skip a demand read. Short tails remain the descriptor reader's job.
struct WeightPlan {
    static constexpr uint64_t page = 16384;
    static constexpr uint64_t block = 8u << 20;
    struct Span { uint64_t at, end; };
    std::vector<Span> spans;

    bool add(uint64_t offset, uint64_t bytes) {
        if (!bytes) return true;
        if (offset > UINT64_MAX - bytes || offset + bytes > UINT64_MAX - (page - 1)) return false;
        spans.push_back({offset - offset % page, (offset + bytes + page - 1) & ~(page - 1)});
        return true;
    }

    void merge() {
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.at < b.at; });
        size_t used = 0;
        for (auto span : spans) {
            if (used && span.at <= spans[used - 1].end) {
                auto& previous = spans[used - 1];
                previous.end = std::max(previous.end, span.end);
            } else {
                spans[used++] = span;
            }
        }
        spans.resize(used);
    }

    Span window(uint64_t offset, uint64_t size, bool speculative) const {
        const auto limit = size - size % page;
        const auto page_start = offset - offset % page;
        if (page_start >= limit) return {};
        auto at = page_start, end = limit;
        if (!spans.empty()) {
            auto iter = std::lower_bound(spans.begin(), spans.end(), at,
                                         [](const Span& span, uint64_t pos) { return span.end <= pos; });
            if (iter == spans.end()) {
                if (speculative) return {};
            } else if (speculative || iter->at <= at) {
                at = std::max(at, iter->at);
                end = std::min(end, iter->end);
            }
        }
        if (at >= end) return {};
        return {at, at + std::min(block, end - at)};
    }
};

} // namespace ps5sd
