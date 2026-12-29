// SPDX-License-Identifier: GPL-3.0-or-later
// No title, server, socket, model, or actual slot. --jsonl accepts only
// synthetic wire samples, one envelope per line. Never use live credentials.
#include "ps5sd_chat.hpp"
#include "lora_info.hpp"
#include "json.hpp"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>

using nlohmann::json;
namespace chat = ps5sd::chat;

static void require(bool test, const char* message) {
    if (!test) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

static json admit_sample(const json& sample) {
    chat::visit.clear();
    const auto token = sample.at("token").get<std::string>();
    const auto raw = sample.at("body").get<std::string>();
    const auto path = sample.at("path").get<std::string>();
    const auto ref = sample.value("ref", "flux2");
    const auto body = json::parse(raw);
    const json denied = {{"admitted", false}};
    if (!chat::valid_id(token) || sample.at("header") != token || !chat::route("POST", path) ||
        path != "/sdcpp/v1/img_gen") return denied;
    chat::visit = token;
    std::string op, preset, revision;
    if (!chat::admit(body, 1, ref.c_str(), op, preset, revision)) return denied;
    chat::Gate gate;
    const auto status = gate.prepare_image([&] {
        return revision.empty() || sample.value("active_revision", "") == revision;
    });
    if (status) return {{"admitted", false}, {"status", status}};
    return {{"admitted", true}, {"id", "job_chat_" + op}, {"visit", ps5sd::sha256_hex(token)},
            {"ps5sd_chat", {{"operation", op}, {"preset", preset}, {"request_sha256", ps5sd::sha256_hex(raw)}}}};
}

static void concurrent_visit() {
    // All contenders have tried before the winner is allowed to release.
    constexpr int n = 16;
    std::atomic<int> arrived{0}, hits{0}, consuming{0};
    std::atomic<bool> start{false};
    std::vector<std::thread> writers;
    for (int i = 0; i < n; ++i) {
        writers.emplace_back([&] {
            while (!start.load()) std::this_thread::yield();
            chat::Gate gate;
            if (gate.take()) ++hits;
            ++arrived;
            if (chat::consume_visit()) ++consuming;
            while (arrived.load() != n) std::this_thread::yield();
        });
    }
    start.store(true);
    for (auto& writer : writers) writer.join();
    require(hits == 1 && consuming == 1, "only one gate and one visit");
    chat::Gate job, selection;
    require(job.take() && !selection.take(), "selection blocked while a job is pending");
    std::thread cancel([&] { job.release(); });
    cancel.join();
    require(selection.take(), "cancel releases the gate on the worker thread");
    job.release();
    chat::Gate other;
    require(!other.take() && !chat::consume_visit(), "double release cannot steal a gate or replay a visit");
    selection.release();
    // A replay must stay ambiguous even when the preset has since changed.
    require(other.prepare_image([] { return false; }) == 409, "consumed visit wins over stale preset");
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--jsonl") {
        std::string line;
        while (std::getline(std::cin, line)) {
            try {
                std::cout << admit_sample(json::parse(line)).dump() << '\n';
            } catch (const json::exception&) {
                std::cout << "{\"admitted\":false}\n";
            }
        }
        return std::cin.bad() ? 1 : 0;
    }
    if (argc != 1) return 2;
    const std::string token(32, 'b'), op(32, 'c');
    const json body = {{"ps5sd_chat", {{"operation", op}, {"preset", "klein-9b"}}}, {"prompt", "test"}};
    json env = {{"token", token}, {"header", token}, {"path", "/sdcpp/v1/img_gen"}, {"body", body.dump()}};
    const auto a = admit_sample(env);
    require(a.at("admitted") && a.at("id") == "job_chat_" + op, "job identity");
    env["body"] = body.dump(2);
    const auto b = admit_sample(env);
    require(a.at("ps5sd_chat").at("request_sha256") != b.at("ps5sd_chat").at("request_sha256"),
            "compare original bytes, not a JSON reserialization");
    auto pinned = body;
    pinned["ps5sd_chat"]["preset_revision"] = std::string(64, 'A');
    env["active_revision"] = std::string(64, 'B');
    env["body"] = pinned.dump();
    const auto stale = admit_sample(env);
    require(!stale.at("admitted").get<bool>() && stale.at("status") == 422, "stale before claim");
    env["active_revision"] = std::string(64, 'A');
    require(admit_sample(env).at("admitted"), "stale request did not consume the visit");
    {
        chat::Gate held, blocked;
        require(held.take(), "exclusive gate");
        require(blocked.prepare_image([] { return false; }) == 409, "busy remains a conflict");
    }
    for (const auto& value : json::array({false, nullptr, 0, "", std::string(63, 'A'), std::string(65, 'A'),
                                         std::string(64, 'a'), std::string(64, 'G')})) {
        pinned["ps5sd_chat"]["preset_revision"] = value;
        env["body"] = pinned.dump();
        require(admit_sample(env) == json{{"admitted",false}}, "malformed revision accepted");
    }
    for (const auto* key : {"lora", "loras", "steps", "seed", "negative_prompt", "future_field"}) {
        auto wrong = body;
        wrong[key] = json::array();
        env["body"] = wrong.dump();
        require(!admit_sample(env).at("admitted").get<bool>(), "preset override accepted");
    }
    auto exact = body;
    exact["width"] = 4096;
    exact["height"] = 64;
    exact["prompt"] = std::string(32768, 'x');
    env["body"] = exact.dump();
    require(admit_sample(env).at("admitted"), "inclusive output and UTF-8 byte limit");
    exact["prompt"] = "test";
    for (const auto& value : json::array({false, 0, -1, 1.5, "384", 4097, 4294967680ULL})) {
        for (const char* key : {"width", "height"}) {
            auto invalid = exact;
            invalid[key] = value;
            env["body"] = invalid.dump();
            require(!admit_sample(env).at("admitted").get<bool>(), "invalid dimension admitted");
        }
    }
    env["body"] = body.dump();
    const std::map<std::string, float> requested{{"style.safetensors", 1.0f}};
    const std::map<std::string, float> resolved{{"/app0/loras/style.safetensors", 1.0f}};
    require(chat::resolved_loras(requested, resolved, {}), "selected package adapter");
    require(!chat::resolved_loras(requested, {}, {}) && !chat::resolved_loras({}, resolved, {}) &&
            !chat::resolved_loras(requested, resolved, resolved), "adapter count");
    require(!chat::resolved_loras(requested, {{"/data/PS5SD/loras/style.safetensors", 1.0f}}, {}) &&
            !chat::resolved_loras(requested, {{"/app0/loras/style.safetensors", 0.5f}}, {}),
            "adapter location or scale changed");
    env["header"] = op;
    require(!admit_sample(env).at("admitted").get<bool>(), "different visit");
    chat::visit = token;
    concurrent_visit();
    return 0;
}
