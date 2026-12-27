// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <array>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace ps5sd::klein {
using Key = std::array<char, 64>;
void configure(const std::vector<std::string>& args, const std::vector<std::string>& tuning) noexcept;
bool make_key(const std::string& text, std::initializer_list<int64_t> fields, Key& key) noexcept;
bool load(const Key& key, std::vector<int64_t>& shape, std::vector<float>& values) noexcept;
bool save(const Key& key, const std::vector<int64_t>& shape, const std::vector<float>& values) noexcept;
} // namespace ps5sd::klein
