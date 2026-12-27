// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "models.hpp"
#include "package_files.hpp"
#include "json.hpp"
#include <algorithm>

#include <filesystem>
#include <fstream>
#include <string>

namespace ps5sd::klein {

// Hashing the complete weights belongs to the PC. The mounted title is
// immutable. Keep its exact inventory bytes for the conditioning cache key.
struct Inventory {
    std::string bytes;
    nlohmann::json doc;

    bool read(const std::filesystem::path & file) {
        std::error_code ec;
        const auto n = std::filesystem::file_size(file, ec);
        if (ec || n == 0 || n > (2u << 20)) return false;
        bytes.resize(n);
        std::ifstream in(file, std::ios::binary);
        if (!in.read(bytes.data(), n)) return false;
        doc = nlohmann::json::parse(bytes, nullptr, false);
        return doc.is_object() && doc.contains("schema") && doc.at("schema").is_number_unsigned() &&
               doc.at("schema") == 1 && doc.contains("files") && doc.at("files").is_object();
    }

    bool covers(const std::filesystem::path & title, const std::filesystem::path & file) const {
        const auto name = file.lexically_normal().lexically_relative(title);
        if (name.empty() || !name.is_relative() || *name.begin() == ".." || !pkg::regular(file)) return false;
        std::error_code ec;
        const auto n = std::filesystem::file_size(file, ec);
        if (ec || n == 0) return false;
        const auto & files = doc.at("files");
        const auto row = files.find(name.generic_u8string());
        if (row == files.end() || !row->is_object() || !row->contains("sha256") || !row->contains("bytes") ||
            !row->at("bytes").is_number_unsigned() || !row->at("sha256").is_string()) return false;
        const auto & sha = row->at("sha256").get_ref<const std::string &>();
        return row->at("bytes").get<uint64_t>() == n && sha.size() == 64 &&
               sha.find_first_not_of("0123456789abcdef") == std::string::npos;
    }
};

inline bool primary_components(const std::vector<std::pair<std::string, std::string>> & files) {
    if (files.size() != 3) return false;
    bool net = false, llm = false, vae = false;
    for (const auto & file : files) {
        const auto part = klein_part(file.second);
        if (file.first == "diffusion-model" && part == KleinPart::diffusion) net = true;
        if (file.first == "llm" && part == KleinPart::llm) llm = true;
        if (file.first == "vae" && part == KleinPart::vae) vae = true;
    }
    return net && llm && vae;
}

// An explicit package declaration, never an inference from file names.
// Run once before the ordinary library and HTTP workers start.
inline std::string install_profile(const ModelLibrary & library) noexcept {
    namespace fs = std::filesystem;
    try {
        const auto models = pkg::root();
        if (models.empty()) return {};
        const auto title = models.parent_path();
        const auto path = title / "ps5sd-inventory.json";
        if (!pkg::regular(path)) return {};
        const std::string id = "flux2-klein-9b-bf16-pkg";
        std::error_code ec;
        if (fs::exists(fs::u8path(library.presets_dir) / (id + ".txt"), ec)) return {};
        if (ec) return "cannot check existing Klein preset";
        Inventory manifest;
        if (!manifest.read(path)) return "invalid package inventory";
        auto it = manifest.doc.find("klein_9b");
        if (it == manifest.doc.end()) return {};
        if (!it->is_object() || it->size() != 3 || !manifest.covers(title, title / "eboot.bin"))
            return "invalid Klein package binding";

        std::string text = "# name: FLUX.2 Klein 9B BF16 (PKG)\n"
                           "# defaults: steps=4 cfg=1 width=512 height=512 sampler=euler\n";
        for (const char * role : { "diffusion", "llm", "vae" }) {
            const auto & name = it->at(role).get_ref<const std::string &>();
            if (name.empty() || name.front() == '-' || name.front() == '#' || name.front() == ' ' ||
                name.back() == ' ' || name.find_first_of("\\:") != std::string::npos ||
                std::any_of(name.begin(), name.end(), [](unsigned char ch) { return ch < 32 || ch == 127; }) ||
                name.back() == '.' || name.find("./") != std::string::npos || name.find(" /") != std::string::npos ||
                fs::u8path(name).lexically_normal().generic_u8string() != name)
                return "invalid Klein component path";
            const auto component = pkg::packaged(name);
            if (component.empty() || !manifest.covers(title, component))
                return std::string("missing or unsealed Klein ") + role;
            text += std::string(role) == "diffusion" ? "--diffusion-model\n" : std::string("--") + role + "\n";
            // Pin to /app0 even if a future package drops this file and a
            // download with the same relative name exists in writable storage.
            text += (component.is_absolute() ? component.generic_u8string() : name) + "\n";
        }
        text += "--params-backend\ndiffusion=disk\n";
        const auto entry = library.parse_preset(id, text);
        if (!package_error(entry.args).empty() || !primary_components(weight_files(entry.args)))
            return "expected Klein 9B BF16, Qwen3 8B Q8_0 and FLUX.2 VAE";
        std::string created, error;
        if (!library.free_id(id, created, error) || created != id) return "reserved Klein preset name is in use";
        if (!library.new_preset(id, text, created, error)) return error;
        return {};
    } catch (...) {
        return "cannot read packaged Klein profile";
    }
}

}  // namespace ps5sd::klein
