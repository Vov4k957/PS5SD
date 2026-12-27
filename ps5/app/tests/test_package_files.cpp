// SPDX-License-Identifier: GPL-3.0-or-later
// Build all objects with -DPS5SD_TEST_APP0='"pkg-test"' and run in a temporary directory.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "models.hpp"
#include "klein_package.hpp"
#include "klein_fixtures.hpp"
#include "package_files.hpp"
#include "download_core.hpp"
#include "json.hpp"
#include <cassert>
#include <fstream>
#include <iostream>

namespace {
namespace fs = std::filesystem;
using nlohmann::json;

void tensor_header(const fs::path& path, const klein_fixtures::List& tensors) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    auto u64 = [&](uint64_t n) { out.write(reinterpret_cast<const char*>(&n), 8); };
    if (path.extension() == ".gguf") {
        auto u32 = [&](uint32_t n) { out.write(reinterpret_cast<const char*>(&n), 4); };
        out << "GGUF";
        u32(3); u64(tensors.size()); u64(0);
        for (const auto& t : tensors) {
            u64(t.name.size()); out << t.name;
            u32(static_cast<uint32_t>(t.shape.size()));
            for (auto dim = t.shape.rbegin(); dim != t.shape.rend(); ++dim) u64(*dim);
            u32(t.dtype == "Q8_0" ? 8 : 0);
            u64(0);
        }
    } else {
        json doc;
        for (const auto& t : tensors) {
            doc[t.name] = {{"shape", t.shape}, {"dtype", t.dtype}, {"data_offsets", {0, 0}}};
        }
        const auto text = doc.dump();
        u64(text.size()); out << text;
    }
    assert(out.good());
}

void test_packaged_klein() {
    using namespace ps5sd;
    const auto previous = fs::current_path();
    // Isolate generated presets and files from the ordinary overlay fixtures,
    // including subsequent CTest runs in the same working directory.
    fs::create_directories("klein-profile");
    fs::current_path("klein-profile");
    const auto title = pkg::root().parent_path();
    const auto inventory = title / "ps5sd-inventory.json";
    const std::string id = "flux2-klein-9b-bf16-pkg";
    const ModelLibrary lib{"scratch/models", "scratch/presets"};
    const auto preset = fs::path(lib.presets_dir) / (id + ".txt");
    fs::remove(preset);
    fs::remove(inventory);
    const std::string net = "diffusion_models/9B model.safetensors";
    const std::string llm = "text_encoders/text.gguf";
    const std::string vae = "vae/decoder.safetensors";
    tensor_header(pkg::root() / net, klein_fixtures::diffusion());
    tensor_header(pkg::root() / llm, klein_fixtures::text());
    tensor_header(pkg::root() / vae, klein_fixtures::vae());
    tensor_header(fs::path(lib.models_dir) / llm, klein_fixtures::text());
    std::ofstream(title / "eboot.bin", std::ios::binary) << "title";
    assert(klein::install_profile(lib).empty() && !fs::exists(preset));
    json manifest = {{"schema", 1}};
    for (const auto& name : {std::string("eboot.bin"), "models/" + net, "models/" + llm, "models/" + vae}) {
        manifest["files"][name] = {{"bytes", fs::file_size(title / name)}, {"sha256", std::string(64, 'a')}};
    }
    auto install = [&](const json& document) {
        std::ofstream(inventory, std::ios::binary) << document.dump() << "\n";
        return klein::install_profile(lib);
    };
    assert(install(manifest).empty() && !fs::exists(preset));
    manifest["klein_9b"] = {{"diffusion", net}, {"llm", llm}, {"vae", vae}};
    auto bad = manifest;
    bad["schema"] = 1.5;
    assert(!install(bad).empty() && !fs::exists(preset));
    bad = manifest;
    bad["files"]["models/" + vae]["bytes"] = 1;
    assert(!install(bad).empty() && !fs::exists(preset));
    bad = manifest;
    bad["files"]["eboot.bin"]["sha256"] = "invalid";
    assert(!install(bad).empty() && !fs::exists(preset));
    bad = manifest;
    bad["klein_9b"]["llm"] = "../models/" + llm;
    assert(!install(bad).empty() && !fs::exists(preset));
    bad = manifest;
    bad["klein_9b"]["llm"] = vae;
    assert(!install(bad).empty() && !fs::exists(preset));
    fs::remove(pkg::root() / llm);
    assert(!install(manifest).empty() && !fs::exists(preset));
    tensor_header(pkg::root() / llm, klein_fixtures::text());
    assert(install(manifest).empty() && fs::is_regular_file(preset));
    std::string error;
    ModelEntry entry;
    assert(lib.find(id, entry, error));
    assert(package_error(entry.args).empty() && klein::primary_components(weight_files(entry.args)));
    assert(entry.args.size() == 8 && entry.args.at(6) == "--params-backend" && entry.args.at(7) == "diffusion=disk");
    assert(fs::path(entry.args.at(3)) == pkg::root() / llm);
    const auto defaults = preset_settings(entry.defaults);
    assert(defaults.steps == 4 && defaults.cfg == 1 && defaults.width == 512 && defaults.height == 512 &&
           defaults.sampler == "euler");
    const std::string visit(64, 'A');
    const auto key = preset_key(entry);
    assert(key.size()==64);
    ModelEntry current;
    assert(chat_load_preset(lib, id, current) && current.id == id);
    assert(chat_load_preset(lib, id, current, id));
    assert(!chat_load_preset(lib, "", current));
    assert(!chat_load_preset(lib, "", current, id));
    assert(loaded_chat_preset(lib, id, key, current));
    assert(!loaded_chat_preset(lib, id, "", current));
    for (int field = 0; field != 4; ++field) {
        auto stale = entry;
        if (field == 0) stale.args[3] = "different.gguf";
        if (field == 1) stale.defaults.emplace_back("steps", "2");
        if (field == 2) stale.prompt_starter += "updated";
        if (field == 3) stale.negative_starter += "updated";
        assert(!loaded_chat_preset(lib, id, preset_key(stale), current));
    }
    const auto full = json::parse(models_json(lib, id, id, false, false, visit));
    const auto selected = json::parse(active_model_json(lib, id, id, false, false, visit, key));
    for (const char* key : {"active", "loaded", "switching", "standby", "load_error", "chat_visit"}) {
        assert(selected.at(key) == full.at(key));
    }
    assert(selected.at("chat_visit") == visit && selected.at("models").size() == 1);
    const auto& row = selected.at("models").at(0);
    assert(row.at("id") == id && row.at("kind") == "preset" && row.at("family") == "FLUX.2 Klein 9B");
    assert(row.at("packaged") == true && row.at("installed") == true && row.at("missing") == json::array());
    assert(row.size() == 7 && row.at("preset_loras") == 0 && !selected.contains("prompt"));
    assert(json::parse(active_model_json(lib, id, "", false, true, visit)).at("models").at(0) == row);
    assert(json::parse(active_model_json(lib, id, "", true, false, visit)).at("models").empty());
    assert(json::parse(active_model_json(lib, id, "", false, false, visit)).at("models").empty());
    assert(json::parse(active_model_json(lib, id, "other", false, false, visit, key)).at("models").empty());
    assert(json::parse(active_model_json(lib, id, id, false, false, visit, "")).at("models").empty());
    assert(!json::parse(models_json(lib, id, id, false)).contains("chat_visit"));
    // A user-named 9B variant with non-square defaults and a packaged LoRA.
    // The server exposes the count only. Never fetch the user's actual files.
    const std::string variant = "portrait-ssd-512";
    const auto custom = fs::path(lib.presets_dir) / (variant + ".txt");
    const auto adapter = pkg::root(true) / "styles/a b.safetensors";
    fs::create_directories(adapter.parent_path());
    std::ofstream(adapter) << "fixture";
    const auto text = "--diffusion-model\n" + net + "\n--llm\n" + llm + "\n--vae\n" + vae +
                      "\n--vae-tiling\n--vae-tile-size\n256\n"
                      "# defaults: cfg=1 height=704 loras=styles/a%20b.safetensors:1 sampler=euler scheduler=flux2 steps=4 width=384\n";
    const auto net_line = "--diffusion-model\n" + net + "\n";
    const auto llm_line = "--llm\n" + llm + "\n";
    const auto vae_line = "--vae\n" + vae + "\n";
    auto reject_components = [&](const std::string& args) {
        std::ofstream(custom) << args;
        assert(!chat_load_preset(lib, variant, current));
        assert(!chat_load_preset(lib, variant, current, variant));
        const auto state = json::parse(active_model_json(lib, variant, "", false, true, visit));
        assert(state.at("models").at(0).at("packaged") == false);
    };
    for (const auto& args : { net_line + llm_line, net_line + vae_line, text + net_line,
                              text + llm_line, text + vae_line, text + "-m\n" + net + "\n",
                              net_line + "--llm\n" + vae + "\n--vae\n" + llm + "\n" }) {
        reject_components(args);
    }
    std::ofstream(pkg::root() / vae, std::ios::binary).close();
    reject_components(text);
    tensor_header(pkg::root() / vae, klein_fixtures::vae());
    std::ofstream(custom) << text;
    ModelEntry v;
    assert(lib.find(variant, v, error));
    const auto options = preset_settings(v.defaults);
    assert(options.width == 384 && options.height == 704 && options.steps == 4 && options.cfg == 1 &&
           options.sampler == "euler" && options.scheduler == "flux2");
    std::map<std::string, float> loras;
    assert(preset_loras(v, loras) && loras.size() == 1 && loras.at("styles/a b.safetensors") == 1);
    assert(chat_load_preset(lib, variant, current) && current.id == variant);
    assert(chat_load_preset(lib, variant, current, variant));
    assert(!chat_load_preset(lib, id, current, variant));  // both exist, user changed the selection
    const auto active_row = [&]() {
        return json::parse(active_model_json(lib, variant, variant, false, false, visit, preset_key(v))).at("models").at(0);
    };
    const auto present = active_row();
    assert(present.at("family") == "FLUX.2 Klein 9B" && present.at("preset_loras") == 1 && present.at("packaged") == true);
    assert(present.dump().find("styles/") == std::string::npos && !present.contains("defaults"));
    auto try_list = [&](const std::string& list) {
        ModelEntry test;
        test.defaults = {{"loras", list}};
        return preset_loras(test, loras);
    };
    assert(try_list("disabled.safetensors:0,styles/a%20b.safetensors:-0.75") &&
           loras.size() == 1 && loras.begin()->second == -0.75f);
    const std::string good = "styles/a%20b.safetensors:1";
    const auto unicode = adapter.parent_path() / fs::u8path(u8"\u0442\u0435\u0441\u0442.safetensors");
    std::ofstream(unicode) << "second";
    assert(try_list(good + ",styles/%D1%82%D0%B5%D1%81%D1%82.safetensors:1.75") &&
           loras.size() == 2 && loras.at(u8"styles/\u0442\u0435\u0441\u0442.safetensors") == 1.75f);
    fs::remove(unicode);
    for (const char* invalid : {"%FF", "%C3", "%C0%AF", "%ED%A0%80", "%F8%80%80%80%80", "%FG"}) {
        assert(!try_list(good + ",styles/" + invalid + ".safetensors:1") && loras.empty());
    }
    for (const std::string& bad : {"missing.safetensors:1", "styles/%2e%2e/styles/a%20b.safetensors:1",
            "/styles/a%20b.safetensors:1", "styles%5Ca%20b.safetensors:1", "styles/a%20b.safetensors%00:1",
            "styles/a%20b.safetensors:nan", "styles/a%20b.safetensors:1e90", "styles/a%20b.safetensors:1x",
            "styles/a%20b.safetensors", "styles/a%20b.safetensors:", "styles/a%20b.safetensors:1,"}) {
        assert(!try_list(bad));
    }
    assert(!try_list(good + "," + good));
    std::ofstream(adapter).close();
    assert(!try_list(good));
    fs::remove(adapter);
    assert(!preset_loras(v, loras));
    assert(!chat_load_preset(lib, variant, current));
    assert(!chat_load_preset(lib, variant, current, variant));
    assert(active_row().at("packaged") == false && active_row().at("preset_loras").is_null());
    fs::remove(custom);
    fs::remove(pkg::root() / llm);  // the writable shadow must not satisfy a packaged preset
    assert(!chat_load_preset(lib, id, current));
    assert(!chat_load_preset(lib, id, current, id));
    assert(json::parse(active_model_json(lib, id, id, false, false, visit, key)).at("models").empty());
    tensor_header(pkg::root() / llm, klein_fixtures::text());
    assert(loaded_chat_preset(lib, id, key, current));
    std::ofstream(preset, std::ios::app) << "\n# prompt: changed since load\n";
    assert(!loaded_chat_preset(lib, id, key, current));
    assert(json::parse(active_model_json(lib, id, id, false, false, visit, key)).at("models").empty());
    entry.args.push_back("--taesd");
    entry.args.push_back(entry.args.at(5));
    assert(!klein::primary_components(weight_files(entry.args)));
    std::ofstream(preset) << "# user adjustments\n";
    assert(install(manifest).empty() && !fs::exists(preset.parent_path() / (id + "-2.txt")));
    std::string line;
    std::ifstream saved(preset);
    assert(std::getline(saved, line) && line == "# user adjustments");
    fs::current_path(previous);
}
}  // namespace

int main() {
    namespace fs = std::filesystem;
    using namespace ps5sd;
    using nlohmann::json;
    assert(pkg::root() == "pkg-test/models");
    auto put = [](fs::path p, const char* text) {
        fs::create_directories(p.parent_path());
        std::ofstream(p) << text;
    };
    put("pkg-test/models/other.gguf", "package");
    put("pkg-test/models/text_encoders/new.gguf", "te");
    put("pkg-test/models/vae/any.safetensors", "vae");
    put("pkg-test/loras/sub/style.safetensors", "style");
    put("data/models/other.gguf", "shadow");
    put("data/models/extra.gguf", "download");
    put("data/loras/sub/style.safetensors", "shadow");
    put("data/loras/another.gguf", "external");
    put("data/presets/mix.txt", "--diffusion-model\nother.gguf\n--llm\ntext_encoders/new.gguf\n--vae\nvae/any.safetensors\n");
    ModelLibrary lib{"data/models","data/presets"};
    ModelEntry entry;
    std::string err;
    assert(lib.find("mix", entry, err) && entry.files.size()==3 && entry.bytes==12);
    assert(package_error(entry.args).empty());
    assert(package_error({"-m", "pkg-test/models/other.gguf", "--lora-model-dir", "pkg-test/loras",
                          "--embd-dir=pkg-test/models/embeddings"}).empty());
    assert(!package_error({"-m", "pkg-test/models/other.gguf", "--embd-dir=data/embeddings"}).empty());
    assert(!package_error({"-m", "pkg-test/models/other.gguf", "--lora-model-dir", "data/loras"}).empty());
    assert(!package_error({"-m", "pkg-test/models/other.gguf", "--hires-upscalers-dir", "pkg-test/models/../../tmp"}).empty());
    assert(!package_error({"-m", "pkg-test/models/other.gguf", "--llm=data/models/extra.gguf"}).empty());
    assert(!package_error({"--vae", "pkg-test/models/../absent"}).empty());
    assert(lib.find("other.gguf",entry,err) && fs::path(entry.files.at(0)) == fs::path("pkg-test/models/other.gguf"));
    assert(lib.find("extra.gguf",entry,err) && fs::path(entry.files.at(0)) == fs::path("data/models/extra.gguf"));
    auto models=json::parse(models_json(lib,"","",false))["models"];
    assert(models.size()==3 && models[0]["packaged"]==true && models[0]["installed"]==true);
    const auto unavailable = [&](const std::string& id) {
        return json::parse(active_model_json(lib,id,"",false,true,std::string(64,'B'))).at("models").empty();
    };
    assert(unavailable("") && unavailable("missing") && unavailable("other.gguf"));
    ModelEntry refused;
    assert(!chat_load_preset(lib, "other.gguf", refused));
    assert(unavailable(fs::absolute("data/models/extra.gguf").u8string()));
    put("data/presets/other.gguf.txt", "--diffusion-model\nother.gguf\n");
    assert(unavailable("other.gguf"));  // ambiguous checkpoint/preset id
    fs::remove("data/presets/other.gguf.txt");
    auto files=json::parse(model_files_json("data/models"))["files"];
    assert(files.size()==4);
    auto ls=json::parse(loras_json("data/loras"))["loras"];
    assert(ls.size()==2 && ls[0]["packaged"]==false && ls[1]["packaged"]==true && ls[1]["bytes"]==5);
    assert(pkg::packaged("../loras/sub/style.safetensors").empty());
    assert(catalog_file_present(CatalogFile{"","other.gguf",7,0},"data/models"));
    assert(!catalog_file_present(CatalogFile{"","other.gguf",6,0},"data/models"));
    std::vector<std::string> del,keep;
    assert(!lib.remove("other.gguf",{},del,keep,err) && fs::exists("data/models/other.gguf"));
    test_packaged_klein();
    std::cout << "package overlays OK\n";
}
