// SPDX-License-Identifier: GPL-3.0-or-later
// Build all objects with -DPS5SD_TEST_APP0='"pkg-test"' and run in a temporary directory.
#include "models.hpp"
#include "package_files.hpp"
#include "download_core.hpp"
#include "json.hpp"
#include <cassert>
#include <fstream>
#include <iostream>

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
    assert(lib.find("other.gguf",entry,err) && entry.files.at(0)=="pkg-test/models/other.gguf");
    assert(lib.find("extra.gguf",entry,err) && entry.files.at(0)=="data/models/extra.gguf");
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
    std::cout << "package overlays OK\n";
}
