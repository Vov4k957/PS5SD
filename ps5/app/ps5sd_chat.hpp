// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "ps5sd_perf.hpp"
#include <atomic>
#include <map>
#include <string>

bool ps5sd_chat_preset(const char* id, std::map<std::string, float>& loras,
                       const std::string& revision = {});
extern "C" bool ps5sd_chat_claim(const char* id);

namespace ps5sd::chat {
// Set once, before the HTTP worker starts. An ordinary launch stays available
// to the web UI even when support for a chat launch is configured.
inline std::string visit;
inline bool configured() {
    return perf::flag("PS5SD_CHAT") && perf::flag("PS5SD_PKG_ONLY");
}

inline bool enabled() { return !visit.empty(); }

inline bool valid_id(const std::string& id) {
    return id.size() == 32 && id.find_first_not_of("0123456789abcdef") == std::string::npos;
}

// These are the only mutations in a reserved launch. The operator's
// standard API credentials and the current visit token are also required.
inline bool route(const std::string& method, const std::string& path) {
    if (method != "POST") return false;
    if (path == "/sdcpp/v1/img_gen" || path == "/ps5sd/v1/app/fit" ||
        path == "/ps5sd/v1/app/models/active") return true;
    constexpr char prefix[] = "/sdcpp/v1/jobs/job_chat_";
    const auto at = sizeof(prefix) - 1;
    return path.size() == at + 32 + 7 && path.compare(0, at, prefix) == 0 &&
           path.compare(at + 32, 7, "/cancel") == 0 && valid_id(path.substr(at, 32));
}

// Called before the general sd.cpp parser, which may ignore unknown fields
// or narrow a JSON number. A masked edit must never turn into a plain edit.
template<class Json>
inline bool admit(const Json& body, int repeat, const char* ref_preset,
                  std::string& operation, std::string& preset, std::string& revision) {
    if (!enabled() || !body.is_object() || !body.contains("ps5sd_chat") || repeat != 1) return false;
    if (!body.contains("prompt") || !body.at("prompt").is_string()) return false;
    const auto& prompt = body.at("prompt").template get_ref<const std::string&>();
    if (prompt.size() > 32768 || prompt.find_first_not_of(" \t\r\n\f\v") == std::string::npos ||
        prompt.find('\0') != std::string::npos) return false;
    const auto& tag = body.at("ps5sd_chat");
    const bool pinned = tag.contains("preset_revision");
    if (!tag.is_object() || tag.size() != (pinned ? 3u : 2u) || !tag.contains("operation") || !tag.contains("preset") ||
        !tag.at("operation").is_string() || !tag.at("preset").is_string()) return false;
    const auto& id = tag.at("operation").template get_ref<const std::string&>();
    const auto& selected = tag.at("preset").template get_ref<const std::string&>();
    if (!valid_id(id) || selected.empty() || selected.find('\0') != std::string::npos) return false;
    if (pinned) {
        const auto& field = tag.at("preset_revision");
        if (!field.is_string()) return false;
        const auto& value = field.template get_ref<const std::string&>();
        if (value.size() != 64 || value.find_first_not_of("0123456789ABCDEF") != std::string::npos) return false;
    }
    for (const char* key : {"batch_count", "repeat"}) {
        if (body.contains(key) && (!body.at(key).is_number_integer() || body.at(key) != 1)) return false;
    }
    // Validate before sd.cpp can narrow a large integer or replace an
    // invalid value with a default. Source photos have separate limits.
    for (const char* key : {"width", "height"}) {
        if (!body.contains(key)) continue;
        const auto& value = body.at(key);
        if (!value.is_number_integer() || value < 1 || value > 4096) return false;
    }
    if (body.contains("output_format") && body.at("output_format") != "png") return false;
    // The title owns the preset, adapters and sampler. Additional fields
    // must not override them or turn an unsupported mask into a full edit.
    for (const auto& item : body.items()) {
        const auto& key = item.key();
        if (key != "ps5sd_chat" && key != "prompt" && key != "batch_count" && key != "repeat" &&
            key != "width" && key != "height" && key != "output_format" && key != "ref_images") return false;
    }
    if (body.contains("ref_images")) {
        const auto& images = body.at("ref_images");
        if (!ref_preset || std::string(ref_preset) != "flux2" || !images.is_array() || images.size() != 1 ||
            !images.at(0).is_string()) return false;
        const auto& ref = images.at(0).template get_ref<const std::string&>();
        if (ref.find_first_not_of(" \t\r\n\f\v") == std::string::npos || ref.find('\0') != std::string::npos) return false;
    }
    operation = id;
    preset = selected;
    revision = pinned ? tag.at("preset_revision").template get<std::string>() : std::string{};
    return true;
}

// The standard loader has resolved the preset's paths. Refuse a writable
// shadow, a dropped adapter, a changed strength or a second set of weights.
inline bool resolved_loras(const std::map<std::string, float>& selected,
                           const std::map<std::string, float>& actual,
                           const std::map<std::string, float>& high_noise) {
    if (!high_noise.empty() || selected.size() != actual.size()) return false;
    for (const auto& item : selected) {
        const auto it = actual.find("/app0/loras/" + item.first);
        if (it == actual.end() || it->second != item.second) return false;
    }
    return true;
}

inline std::atomic<bool> visit_used{false};
inline bool consume_visit() {
    return enabled() && !visit_used.exchange(true);
}

// The request thread acquires the gate before parsing preset defaults.
// The worker (or cancellation handler) releases it after the job finishes.
// A mutex cannot be handed between those two threads.
class Gate {
    static std::atomic<bool>& taken() {
        static std::atomic<bool> flag{false};
        return flag;
    }
    bool held = false;
public:
    Gate() = default;
    Gate(const Gate&) = delete;
    Gate& operator=(const Gate&) = delete;
    bool take() {
        bool expected = false;
        if (held || !taken().compare_exchange_strong(expected, true)) return false;
        held = true;
        return true;
    }
    // Only an exclusive, unclaimed visit can prove there is no image job.
    // 409 requires looking up the original job. 422 permits immediate return.
    template<class Ready>
    int prepare_image(Ready ready) {
        if (!take() || visit_used.load()) return 409;
        return ready() ? 0 : 422;
    }
    void release() {
        if (held) {
            held = false;
            taken().store(false);
        }
    }
    ~Gate() { release(); }
};
} // namespace ps5sd::chat
