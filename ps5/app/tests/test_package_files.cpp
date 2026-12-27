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
