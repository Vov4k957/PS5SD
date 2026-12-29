// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "ps5sd_chat.hpp"

#include <cstdio>
#include <filesystem>
#include <string>

namespace ps5sd::chat {

// A missing marker means an ordinary launch. A malformed or unconsumed
// marker must never fall back to an ordinary server or an ONESHOT job.
// The controller owns this path exclusively until the launch is confirmed.
template<class Unlink>
bool take_start(const char* path, std::string& token, Unlink erase) {
    namespace fs = std::filesystem;
    if (!token.empty()) return false;
    std::error_code ec;
    const auto status = fs::symlink_status(path, ec);
    if (status.type() == fs::file_type::not_found) return !ec || ec == std::errc::no_such_file_or_directory;
    if (ec || !fs::is_regular_file(status)) return false;

    // One 32-byte id and, optionally, a single LF or CRLF. Read one byte
    // past the maximum instead of parsing arbitrary lines as configuration.
    char data[35];
    auto* in = std::fopen(path, "rb");
    if (!in) return false;
    const auto n = std::fread(data, 1, sizeof(data), in);
    const bool complete = std::feof(in) && !std::ferror(in);
    if (std::fclose(in) != 0 || !complete) return false;
    if (n != 32 && !(n == 33 && data[32] == '\n') &&
        !(n == 34 && data[32] == '\r' && data[33] == '\n')) return false;
    std::string id(data, 32);
    if (!valid_id(id) || erase(path) != 0) return false;
    token.swap(id);
    return true;
}

}  // namespace ps5sd::chat
