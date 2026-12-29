// SPDX-License-Identifier: GPL-3.0-or-later
#include "klein_package.hpp"
#include "klein_rows.hpp"
#include "photo_cache.hpp"
#include "load_completion.hpp"
#include "ps5sd_chat.hpp"
#include "ps5sd_job_perf.hpp"
#include "weight_plan.hpp"
#include "json.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

void package_paths() {
    namespace fs = std::filesystem;
    // UTF-8 with two-, three- and four-byte characters, independent of the source encoding.
    const std::string file = "\xd0\xbb\xd0\xb5\xd1\x81 \xe9\x9b\xaa \xf0\x9f\x8c\xb2.gguf";
    const auto path = fs::path("models") / "text_encoders" / fs::u8path(file);
    const auto key = ps5sd::klein::inventory_path(path);
    require(key == "models/text_encoders/" + file, "inventory preserves UTF-8 bytes and separators");
    require(ps5sd::klein::inventory_path(fs::u8path(key)) == key, "preset path round trip");
}

void chat_admission() {
    namespace chat = ps5sd::chat;
    using json = nlohmann::json;
    std::string op, preset, revision;
    const std::string id(32, 'f');
    const json clean = {{"ps5sd_chat", {{"operation", id}, {"preset", "klein-9b"}}},
                        {"prompt", "test"}, {"batch_count", 1}, {"repeat", 1}, {"output_format", "png"}};
    auto accepted = [&](const json& b) { return chat::admit(b, 1, "flux2", op, preset, revision); };
    require(!accepted(clean), "untagged launch");
    chat::visit = std::string(32, 'a');
    require(accepted(clean) && op == id && preset == "klein-9b", "one packaged Klein request");
    auto pinned = clean;
    pinned["ps5sd_chat"]["preset_revision"] = std::string(64, 'D');
    require(accepted(pinned) && revision == std::string(64, 'D'), "forward preset revision");
    require(accepted(clean) && revision.empty(), "legacy request clears revision");
    pinned["ps5sd_chat"]["other"] = 1;
    require(!accepted(pinned), "no extra field on a pinned preset");
    auto missing = clean;
    missing.erase("prompt");
    require(!accepted(missing), "a chat job requires a prompt");
    for (const auto& value : json::array({nullptr, 1, false, "", " \n\t", std::string("ok\0lost", 7)})) {
        auto wrong = clean;
        wrong["prompt"] = value;
        require(!accepted(wrong), "a chat prompt cannot be empty or truncated");
    }
    auto edit = clean;
    edit["ref_images"] = json::array({"data:image/png;base64,eA=="});
    require(accepted(edit) && !chat::admit(edit, 1, nullptr, op, preset, revision) &&
            !chat::admit(edit, 1, "other", op, preset, revision), "only a native flux2 edit");
    for (const auto& value : json::array({nullptr, "1", false, true, 0, 1.5, 2, 4294967297ULL})) {
        for (auto key : {"batch_count", "repeat"}) {
            auto bad = clean;
            bad[key] = value;
            require(!accepted(bad), "strict integer count before conversion");
        }
    }
    for (auto key : {"ps5sd_photo", "edit_id", "mask", "mask_id", "mask_path", "protect_id",
                     "mask_image", "init_image", "control_image", "ip_adapter_image"}) {
        auto bad = edit;
        bad[key] = nullptr;
        require(!accepted(bad), "never silently ignore a masked edit");
    }
    for (const auto& value : json::array({nullptr, "", json::array(), json::array({"a","b"}),
                                         json::array({false}), json::array({""})})) {
        edit["ref_images"] = value;
        require(!accepted(edit), "one non-empty reference required");
    }
    auto bad = clean;
    bad["ps5sd_chat"]["extra"] = "unused";
    require(!accepted(bad), "no unknown chat fields");
    bad = clean;
    bad["ps5sd_chat"]["preset"] = std::string("ok\0other", 8);
    require(!accepted(bad), "no nul truncation");
    bad = clean;
    bad["output_format"] = 1;
    require(!accepted(bad) && !chat::admit(clean, 2, "flux2", op, preset, revision), "output and repeat");
    chat::visit.clear();
}

void windows() {
    using Plan = ps5sd::WeightPlan;
    constexpr auto page = Plan::page;
    Plan p;
    require(p.add(5 * page, 1) && p.add(1, page) && p.add(2 * page, page), "valid ranges");
    require(p.add(1, 1) && !p.add(UINT64_MAX - 2, 4), "overflow");
    p.merge();
    require(p.spans.size() == 2 && p.spans[0].at == 0 && p.spans[0].end == 3 * page, "merge overlap and adjacency");
    auto hint = p.window(3 * page, 9 * page, true);
    require(hint.at == 5 * page && hint.end == 6 * page, "skip the hole");
    require(p.window(6 * page, 9 * page, true).end == 0, "stop at segment boundary");
    require(p.window(4 * page, 9 * page, false).at == 4 * page, "unexpected demand must not be skipped");
    require(p.window(4 * page, 5 * page + 6, true).end == 0, "leave final short page for pread");
    p.spans.clear();
    require(p.add(0, 3 * Plan::block), "large range");
    require(p.window(0, 4 * Plan::block, true).end == Plan::block, "bound window");
    require(p.window(2 * Plan::block, 2 * Plan::block + 7, false).end == 0, "tail only");
}

void rows() {
    constexpr size_t stride = 4352;
    ps5sd::KleinRows table;
    std::map<int32_t, int32_t> ids{{42, 2}, {43, 0}, {87, 1}};
    std::vector<uint8_t> compact(stride * ids.size());
    unsigned calls = 0;
    auto read = [&](int32_t token, uint8_t* dst, size_t count) {
        ++calls;
        require(count && count <= 16 * stride && count % stride == 0, "bounded reads");
        for (size_t i = 0; i < count; ++i) {
            const auto id = size_t(token) + i / stride;
            dst[i] = uint8_t(id ^ (id >> 8));
        }
    };
    uint64_t hits = 0;
    require(table.gather(ids, stride, compact, read, hits) && !hits && calls == 2, "two contiguous ranges");
    require(compact[0] == 43 && compact[stride] == 87 && compact[2 * stride] == 42, "original order");
    const auto saved = compact;
    std::fill(compact.begin(), compact.end(), 0);
    require(table.gather(ids, stride, compact, read, hits) && hits == 3 && calls == 2 && compact == saved,
            "all rows reused without reading the file");
    require(!table.gather(ids, 4000, compact, read, hits), "other layouts use the normal path");
    require(!table.gather({{-1, 0}}, stride, compact, read, hits), "invalid token");
    require(!table.gather({{12, 3}}, stride, compact, read, hits), "invalid output slot");
    require(table.gather({{298, 0}}, stride, compact, read, hits) && calls == 3, "same low byte");
    require(table.gather(ids, stride, compact, read, hits) && calls == 3 && compact == saved, "both ids retained");
    require(table.gather({{42, 1}, {298, 0}}, stride, compact, read, hits) && calls == 3 &&
            compact.front() == 43 && compact[stride] == 42, "same low byte, different row contents");
    hits = 0;
    require(table.gather({{297, 0}, {298, 1}, {299, 2}}, stride, compact, read, hits) &&
            hits == 1 && calls == 5 && compact[stride] == 43, "an existing row splits a contiguous read");

    ps5sd::KleinRows busy;
    std::map<int32_t, int32_t> overflow;
    for (int32_t j = 0; j < 257; ++j) overflow.emplace(j, 256 - j);
    compact.resize(stride * overflow.size());
    hits = 0;
    calls = 0;
    require(busy.gather(overflow, stride, compact, read, hits) && !hits && calls == 17, "stream overflow");
    auto original = compact;
    std::fill(compact.begin(), compact.end(), 0);
    require(busy.gather(overflow, stride, compact, read, hits) && hits == 256 && calls == 18 &&
            original == compact, "oversize repeated input is byte-identical");
    hits = 0;
    require(busy.gather({{0, 0}, {256, 1}}, stride, compact, read, hits) && hits == 1 &&
            compact.front() == 0 && compact[stride] == 1, "preserve a hot slot during replacement");
    hits = 0;
    require(busy.gather({{256, 0}, {0, 1}}, stride, compact, read, hits) && hits == 2 &&
            compact.front() == 1 && compact[stride] == 0, "new and existing rows coexist");
}

struct Tensor {
    std::vector<int64_t> dims;
    std::vector<float> raw;
    Tensor(std::vector<int64_t> s, std::vector<float> v) : dims(std::move(s)), raw(std::move(v)) {}
    const auto& shape() const { return dims; }
    const auto& values() const { return raw; }
    const auto* data() const { return raw.data(); }
};

void photos() {
    ps5sd::PhotoCache cache;
    ps5sd::PhotoKey key{};
    Tensor x({2}, {0.f, 1.f}), out({1}, {9.f}), result({}, {});
    uint64_t us = 0;
    require(cache.save(key, x, out, 99) == 12 && cache.get(key, x, result, us) && us == 99, "same photo");
    result.raw[0] = 4;
    require(cache.get(key, x, result, us) && result.raw == out.raw, "sampling uses a copy");
    x.raw[0] = -0.f;
    require(!cache.get(key, x, result, us), "bitwise comparison");
    cache.save(key, x, out, 99);
    ++key.revision;
    require(!cache.get(key, x, result, us), "catalog change");
    cache.save(key, x, out, 99);
    key.tiled = true;
    require(!cache.get(key, x, result, us), "tiling change");
    cache.save(key, x, out, 99);
    require(cache.clear() && !cache.get(key, x, result, us), "pressure trim");
}

void admission() {
    namespace chat = ps5sd::chat;
    require(chat::valid_id(std::string(32, 'f')) && !chat::valid_id(std::string(31, 'a')) &&
            !chat::valid_id(std::string(31, 'a') + "/"), "operation ids are file-safe");
    require(chat::route("POST", "/sdcpp/v1/img_gen") &&
            chat::route("POST", "/sdcpp/v1/jobs/job_chat_" + std::string(32, 'f') + "/cancel") &&
            !chat::route("POST", "/ps5sd/v1/jobs/cancel") && !chat::route("POST", "/sdcpp/v1/vid_gen") &&
            !chat::route("PUT", "/ps5sd/v1/app/models/active"), "reserved writer routes");
    require(!chat::consume_visit(), "manual start has no reservation");
    chat::visit = std::string(32, 'e');
    require(chat::consume_visit() && !chat::consume_visit(), "one image per visit");
    chat::visit.clear();
    chat::Gate active, other;
    require(active.take() && !active.take() && !other.take(), "one owner through admission and queueing");
    active.release();
    require(other.take(), "the next job can run");
    active.release();
    require(!active.take(), "no double release");
}

void completion() {
    ps5sd::LoadCompletion progress(2);
    progress.finish(20);
    require(!progress.wait(std::chrono::milliseconds(0)), "one worker remains");
    progress.finish(30);
    require(progress.wait(std::chrono::milliseconds(0)), "completed before wait");
    require(progress.tail_us(35) == 5 && progress.tail_us(29) == 0, "time after last reader");
}

void reports() {
    namespace perf = ps5sd::perf;
    perf::state().level = 1;
    const auto ready = perf::now();
    perf::state().boot = ready - 1;
    perf::state().ready = ready;
    perf::JobReport first, second;
    perf::state().stamp.klein_9b_components = true;
    first.begin();
    first.batch = 1;
    std::memset(first.request, 'A', 64);
    perf::add(perf::attempts);
    perf::memory(900, 600, 60);
    perf::memory(700, 500, 80);
    perf::capacity(1200, 100);
    perf::capacity(1100, 90);
    first.change("sampling");
    first.sample(0);
    perf::add(perf::apr_bytes, 42);
    first.sample(1);
    first.finish();
    first.remember(true);
    perf::state().stamp.klein_9b_components = false;
    second.begin();
    perf::add(perf::apr_bytes, 17);
    second.finish();
    nlohmann::json a, b;
    first.append(a);
    second.append(b);
    require(a["performance"]["klein_9b_components"] == true &&
            b["performance"]["klein_9b_components"] == false, "profile evidence is captured per job");
    require(a["performance"]["counters"]["apr_bytes"] == 42 && b["performance"]["counters"]["apr_bytes"] == 17,
            "completed counters do not bleed across jobs");
    require(a["performance"]["steps_us"].size() == 1, "per-step sampling");
    for (const auto* report : {&a, &b}) {
        const auto& p = report->at("performance");
        uint64_t stages = 0;
        for (const auto& value : p.at("stages_us")) stages += value.get<uint64_t>();
        require(stages == p.at("job_us"), "outer stages partition the job clock");
        require(p.at("process_to_ready_us").get<uint64_t>() == 1 &&
                1 + p.at("ready_to_job_us").get<uint64_t>() + stages == p.at("process_elapsed_us"),
                "process clock includes startup, client delay and work exactly once");
    }
    const auto& mem = a.at("performance").at("memory");
    require(mem.at("pool_free_min") == 700 && mem.at("largest_free_min") == 500 && mem.at("heap_high") == 80 &&
            mem.at("backend_free_min") == 1100 && mem.at("runtime_peak_request") == 100 &&
            !b.at("performance").contains("memory"), "memory extrema belong to the correct job");
    require(a["performance"]["previous_request_sha256"] == "" &&
            b["performance"]["previous_request_sha256"] == std::string(64, 'A'), "bind warm-up to last job");
    second.remember(false);
    require(!perf::state().stamp.previous[0], "failed run clears warm-up");
}
} // namespace

int main() {
    package_paths();
    chat_admission();
    windows();
    rows();
    photos();
    admission();
    completion();
    reports();
}
