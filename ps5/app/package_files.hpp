// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <filesystem>
#include <string>

namespace ps5sd::pkg {
namespace fs = std::filesystem;
inline fs::path root(bool lora = false) {
#if defined(PS5SD_TEST_APP0)
    return fs::path(PS5SD_TEST_APP0) / (lora ? "loras" : "models");
#elif defined(__PROSPERO__)
    return fs::path("/app0") / (lora ? "loras" : "models");
#else
    (void)lora;
    return {};
#endif
}
inline bool regular(const fs::path& path) {
    std::error_code ec;
    return !path.empty() && fs::is_regular_file(path, ec) && !ec;
}
inline fs::path packaged(const std::string& name, bool lora = false) {
    const auto base = root(lora);
    if (base.empty() || name.empty() || name.find('\\') != std::string::npos) return {};
    const auto rel = fs::u8path(name).lexically_normal();
    if (rel.empty() || rel.has_root_path() || *rel.begin() == "..") return {};
    const auto file = base / rel;
    return regular(file) ? file : fs::path{};
}
inline fs::path read(const std::string& dir, const std::string& name, bool lora = false) {
    auto p = packaged(name, lora);
    return p.empty() ? (fs::u8path(dir) / fs::u8path(name)).lexically_normal() : p;
}
inline bool inside(const std::string& path, bool lora = false) {
    auto base = root(lora);
    if (base.empty()) return false;
    const auto rel = fs::u8path(path).lexically_normal().lexically_relative(base);
    return !rel.empty() && rel.is_relative() && *rel.begin() != ".." && rel != ".";
}
} // namespace ps5sd::pkg
