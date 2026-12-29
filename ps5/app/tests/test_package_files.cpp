// SPDX-License-Identifier: GPL-3.0-or-later
// Build all objects with -DPS5SD_TEST_APP0='"pkg-test"' and run in a temporary directory.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "models.hpp"
#include "chat_start.hpp"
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

void test_chat_start() {
    using ps5sd::chat::take_start;
    const char* path = "chat-start.fixture";
    const std::string id(32, 'b');
    std::string token;
    int calls = 0;
    auto remove_marker = [&](const char* name) { ++calls; return std::remove(name); };
    assert(!fs::exists(path));
    assert(take_start(path, token, remove_marker) && token.empty() && calls == 0);
    for (const auto& data : std::vector<std::string>{
             "", id.substr(1), std::string(32, 'A'), id + " ", id + "\r", id + "\n\n",
             id + std::string(1, '\0'), "#\n" + id, id + "\n#note", id + "\n" + id, std::string(65536, 'a')}) {
        std::ofstream(path, std::ios::binary) << data;
        assert(!take_start(path, token, remove_marker));
        assert(token.empty() && calls == 0 && fs::file_size(path) == data.size());
    }
    for (const auto* suffix : {"", "\n", "\r\n"}) {
        std::ofstream(path, std::ios::binary) << id << suffix;
        assert(!take_start(path, token, [](const char*) { return -1; }));
        assert(token.empty() && fs::exists(path));
        assert(take_start(path, token, remove_marker) && token == id && !fs::exists(path));
        assert(!take_start(path, token, remove_marker) && token == id);
        token.clear();
    }
    assert(calls == 3);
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
    assert(row.contains("preset_revision") && "standby must pin the selected preset");
    const auto revision = row.at("preset_revision").get<std::string>();
    assert(revision.size() == 64 && revision != key && row.size() == 8);
    assert(revision == preset_revision(visit, key));
    std::string supplied;
    json wake = {{"id", id}, {"preset_revision", revision}};
    assert(id_from_json(wake.dump(), &supplied) == id && supplied == revision);
    for (const json & invalid : json::array({nullptr, 42, "", "A", std::string(64, 'G'), std::string(65, 'A')})) {
        wake["preset_revision"] = invalid;
        assert(id_from_json(wake.dump(), &supplied).empty() && supplied.empty());
        assert(id_from_json(wake.dump()) == id);  // ordinary switches ignore chat metadata
    }
    wake.erase("preset_revision");
    assert(id_from_json(wake.dump(), &supplied) == id && supplied.empty());
    assert(row.at("preset_loras") == 0 && !selected.contains("prompt"));
    const auto another = json::parse(active_model_json(lib, id, id, false, false, std::string(64, 'B'), key));
    assert(another.at("models").at(0).at("preset_revision") != revision);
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
    auto adapter_tensors = [](int width) -> klein_fixtures::List {
        return {{"lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight", {64, width}, "F16"},
                {"lora_unet_double_blocks_0_img_mlp_0.lora_up.weight", {6 * width, 64}, "F16"}};
    };
    tensor_header(adapter, adapter_tensors(4096));
    const auto text = "--diffusion-model\n" + net + "\n--llm\n" + llm + "\n--vae\n" + vae +
                      "\n--vae-tiling\n--vae-tile-size\n256\n"
                      "# defaults: cfg=1 height=704 loras=styles/a%20b.safetensors:1 sampler=euler scheduler=flux2 steps=4 width=384\n";
    const auto net_line = "--diffusion-model\n" + net + "\n";
    const auto llm_line = "--llm\n" + llm + "\n";
    const auto vae_line = "--vae\n" + vae + "\n";
    // Manual selection must catch a known wrong component before unloading
    // the current model, including where both encoders live in one PKG.
    auto manual_issue = [&](const std::string& args) {
        const auto entry = lib.parse_preset("manual", args);
        assert(entry.missing.empty() && model_family(entry) == "FLUX.2 Klein 9B");
        return part_reason(entry);
    };
    ModelEntry raw_klein;
    raw_klein.kind = "file";
    raw_klein.files = { (pkg::root() / net).u8string() };
    assert(part_reason(raw_klein).find("Qwen3 8B") != std::string::npos);
    assert(manual_issue(text).empty());
    assert(manual_issue(net_line + llm_line).find("--vae") != std::string::npos);
    assert(manual_issue(net_line + vae_line).find("--llm") != std::string::npos);
    assert(manual_issue("-m\n" + net + "\n" + vae_line).find("--llm") != std::string::npos);
    assert(!manual_issue(text + net_line).empty());
    assert(!manual_issue(text + "-m\n" + net + "\n").empty());
    // Manual mode leaves an explicit alternate decoder or full checkpoint to the loader.
    assert(manual_issue(net_line + llm_line + "--tae\n" + vae + "\n").empty());
    assert(!manual_issue(net_line + llm_line + "--taesd\n" + vae + "\n--taesd-preview-only\n").empty());
    std::ofstream(pkg::root() / "custom.ckpt") << "unknown";
    assert(manual_issue(net_line + "-m\ncustom.ckpt\n").empty());
    fs::remove(pkg::root() / "custom.ckpt");
    assert(manual_issue(text + llm_line).find("--llm") != std::string::npos);
    assert(manual_issue(text + vae_line).find("--vae") != std::string::npos);
    assert(manual_issue(net_line + llm_line + "--vae\n" + llm + "\n").find("--vae") != std::string::npos);
    assert(manual_issue(net_line + "--llm\n" + vae + "\n" + vae_line).find("--llm") != std::string::npos);
    // The title has no single-file tensor description for an index.
    // Leave sharded models to the loader in manual mode.
    std::ofstream(pkg::root() / "split-encoder.json") << json{{"weight_map", {{"a", llm}}}};
    assert(manual_issue(net_line + "--llm\nsplit-encoder.json\n" + vae_line).empty());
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
    // A component may have the right role but a different Klein interface.
    // Use different paths so a filesystem with coarse timestamps cannot mask a change.
    auto other_llm = klein_fixtures::text();
    other_llm.front().shape[1] = 2560;
    tensor_header(pkg::root() / "incompatible.gguf", other_llm);
    assert(net_part((pkg::root() / "incompatible.gguf").string()) == "text encoder");
    reject_components(net_line + "--llm\nincompatible.gguf\n" + vae_line);
    assert(!manual_issue(net_line + "--llm\nincompatible.gguf\n" + vae_line).empty());
    // A generic text encoder or VAE must not pass just because the role
    // matches. In particular T5-XXL can also be 4096 wide.
    tensor_header(pkg::root() / "clip.safetensors", {
        {"text_model.encoder.layers.0.self_attn.q_proj.weight", {768, 768}, "F16"}});
    tensor_header(pkg::root() / "t5.safetensors", {
        {"encoder.block.0.layer.0.SelfAttention.q.weight", {4096, 4096}, "F16"}});
    tensor_header(pkg::root() / "t5.gguf", {
        {"token_embd.weight", {32128, 4096}, "Q8_0"}, {"enc.blk.0.attn_q.weight", {4096, 4096}, "Q8_0"}});
    tensor_header(pkg::root() / "table-only.gguf", {{"token_embd.weight", {151936, 4096}, "Q8_0"}});
    for (const std::string file : {"clip.safetensors", "t5.safetensors", "t5.gguf", "table-only.gguf"}) {
        assert(net_part((pkg::root() / file).string()) == "text encoder");
        reject_components(net_line + "--llm\n" + file + "\n" + vae_line);
    }
    tensor_header(pkg::root() / "wan.safetensors", {{"decoder.conv1.weight", {384, 16, 3, 3, 3}, "F16"}});
    assert(net_part((pkg::root() / "wan.safetensors").string()) == "VAE");
    reject_components(net_line + llm_line + "--vae\nwan.safetensors\n");
    // MOSS-Image uses Qwen3.5. Its 9B encoder is 4096 wide too but has
    // recurrent layers absent from the Qwen3 encoder used by Klein.
    // sd-server gives both flags the same destination. A lone legacy
    // spelling is valid. Two spellings must not select different weights.
    const std::string alias = "--qwen2vl=" + llm + "\n";
    assert(manual_issue(net_line + alias + vae_line).empty());
    std::ofstream(custom) << net_line + alias + vae_line;
    assert(chat_load_preset(lib, variant, current));
    assert(weight_files(current.args).at(1).first == "llm");
    assert(!manual_issue(text + alias).empty());
    reject_components(text + alias);
    for (const auto& pair : {std::pair{"hybrid.gguf", "blk.0.ssm_conv1d.weight"},
                             std::pair{"hybrid.safetensors", "model.layers.0.linear_attn.conv1d.weight"}}) {
        const klein_fixtures::List hybrid{{"token_embd.weight", {248320, 4096}, "Q8_0"},
                                          {pair.second, {8192, 4}, "F32"}};
        tensor_header(pkg::root() / pair.first, hybrid);
        assert(net_part((pkg::root() / pair.first).string()) == "text encoder");
        assert(manual_issue(net_line + "--llm=" + pair.first + "\n" + vae_line).find("Qwen3") != std::string::npos);
        reject_components(net_line + "--llm\n" + pair.first + "\n" + vae_line);
        const std::string other = "--qwen2vl\n" + std::string(pair.first) + "\n";
        assert(!manual_issue(text + other).empty());
        assert(!manual_issue(other + text).empty());
        assert(!manual_issue(net_line + other + vae_line).empty());
        reject_components(text + other);
        reject_components(other + text);
    }

    tensor_header(pkg::root() / "other-vocabulary.gguf", {{"token_embd.weight", {248320, 4096}, "Q8_0"}});
    reject_components(net_line + "--llm\nother-vocabulary.gguf\n" + vae_line);
    other_llm = klein_fixtures::text();
    other_llm.front().shape[0] = 151643;
    tensor_header(pkg::root() / "no-pad-token.gguf", other_llm);
    reject_components(net_line + "--llm\nno-pad-token.gguf\n" + vae_line);
    other_llm.front().shape[0] = 151936;
    other_llm.pop_back();
    tensor_header(pkg::root() / "missing-norm.gguf", other_llm);
    reject_components(net_line + "--llm\nmissing-norm.gguf\n" + vae_line);
    auto other_net = klein_fixtures::diffusion();
    other_net.pop_back();
    tensor_header(pkg::root() / "missing-block.safetensors", other_net);
    reject_components("--diffusion-model\nmissing-block.safetensors\n" + llm_line + vae_line);
    other_net = klein_fixtures::diffusion();
    other_net[1].shape[1] = 7680;
    tensor_header(pkg::root() / "condition-7680.safetensors", other_net);
    reject_components("--diffusion-model\ncondition-7680.safetensors\n" + llm_line + vae_line);
    other_net = klein_fixtures::diffusion(true);
    other_net[0].shape[1] = 64;
    tensor_header(pkg::root() / "patch-64.safetensors", other_net);
    reject_components("--diffusion-model\npatch-64.safetensors\n" + llm_line + vae_line);

    auto other_vae = klein_fixtures::vae();
    other_vae.back().shape[1] = 16;
    tensor_header(pkg::root() / "latent-16.safetensors", other_vae);
    assert(net_part((pkg::root() / "latent-16.safetensors").string()) == "VAE");
    reject_components(net_line + llm_line + "--vae\nlatent-16.safetensors\n");
    assert(!manual_issue(net_line + llm_line + "--vae\nlatent-16.safetensors\n").empty());
    other_vae = klein_fixtures::vae();
    other_vae.front().shape[0] = 32;
    tensor_header(pkg::root() / "encoder-32.safetensors", other_vae);
    reject_components(net_line + llm_line + "--vae\nencoder-32.safetensors\n");

    std::ofstream(pkg::root() / "truncated.gguf", std::ios::binary) << "GGUF";
    reject_components(net_line + "--llm\ntruncated.gguf\n" + vae_line);
    tensor_header(pkg::root() / "empty.safetensors", {});
    reject_components(net_line + llm_line + "--vae\nempty.safetensors\n");
    // The activation check is independent of the recipe's Q8_0 and F32.
    auto half_llm = klein_fixtures::text();
    for (auto& t : half_llm) if (t.dtype == "Q8_0") t.dtype = "F16";
    tensor_header(pkg::root() / "text-half.safetensors", half_llm);
    auto half_vae = klein_fixtures::vae();
    for (auto& t : half_vae) t.dtype = "F16";
    tensor_header(pkg::root() / "vae-half.safetensors", half_vae);
    std::ofstream(custom) << net_line + "--llm\ntext-half.safetensors\n--vae\nvae-half.safetensors\n";
    assert(chat_load_preset(lib, variant, current, variant));
    assert(part_reason(current).empty());
    auto hf = half_llm;
    hf.front().name = "model.embed_tokens.weight";
    for (int i = 0; i < 36; ++i) {
        const auto prefix = "model.layers." + std::to_string(i) + ".self_attn.";
        hf[1 + 3 * i].name = prefix + "q_proj.weight";
        hf[2 + 3 * i].name = prefix + "k_proj.weight";
        hf[3 + 3 * i].name = prefix + "q_norm.weight";
    }
    tensor_header(pkg::root() / "hf.safetensors", hf);
    std::ofstream(custom) << net_line + "--llm\nhf.safetensors\n" + vae_line;
    assert(chat_load_preset(lib, variant, current, variant));

    // A real file with a valid scale is insufficient if the adapter
    // targets the wrong hidden width. Disabled adapters remain irrelevant.
    const auto smaller = adapter.parent_path() / "smaller.safetensors";
    tensor_header(smaller, adapter_tensors(3072));
    assert(net_family(smaller.string()) == "FLUX.2 Klein 4B");
    auto replaced = [&](const std::string& list) {
        auto body = text;
        const std::string good = "styles/a%20b.safetensors:1";
        body.replace(body.find(good), good.size(), list);
        return body;
    };
    reject_components(replaced("styles/smaller.safetensors:1"));
    reject_components(replaced("styles/a%20b.safetensors:1,styles/smaller.safetensors:0.1"));
    std::ofstream(custom) << replaced("styles/smaller.safetensors:0,styles/a%20b.safetensors:1");
    assert(chat_load_preset(lib, variant, current, variant));
    std::ofstream(adapter.parent_path() / "broken.safetensors", std::ios::binary) << "broken";
    reject_components(replaced("styles/broken.safetensors:1"));
    tensor_header(adapter.parent_path() / "whole.safetensors", klein_fixtures::diffusion());
    reject_components(replaced("styles/whole.safetensors:1"));
    fs::copy_file(pkg::root() / "clip.safetensors", adapter.parent_path() / "clip.safetensors",
                  fs::copy_options::overwrite_existing);
    reject_components(replaced("styles/clip.safetensors:1"));
    // Family and precision alone cannot distinguish an adapter from a
    // complete 9B network. Check both directions outside the BF16 recipe.
    auto half_net = klein_fixtures::diffusion();
    for (auto& t : half_net) t.dtype = "F16";
    tensor_header(adapter.parent_path() / "diffusion-half.safetensors", half_net);
    tensor_header(pkg::root() / "net-half.safetensors", half_net);
    std::ofstream(custom) << "--diffusion-model\nnet-half.safetensors\n" + llm_line + vae_line;
    assert(chat_load_preset(lib, variant, current, variant));
    tensor_header(adapter.parent_path() / "llm-half.safetensors", half_llm);
    reject_components(replaced("styles/diffusion-half.safetensors:1"));
    reject_components(replaced("styles/llm-half.safetensors:1"));
    tensor_header(pkg::root() / "only-adapter.safetensors", adapter_tensors(4096));
    reject_components("--diffusion-model\nonly-adapter.safetensors\n" + llm_line + vae_line);

    std::ofstream(pkg::root() / vae, std::ios::binary).close();
    // An empty weight fails the package check before a row is offered.
    std::ofstream(custom) << text;
    assert(!chat_load_preset(lib, variant, current));
    assert(!chat_load_preset(lib, variant, current, variant));
    assert(json::parse(active_model_json(lib, variant, "", false, true, visit)).at("models").empty());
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
    // The selection and adapter count can stay the same between the client's
    // GET, wake request and worker load, while the actual strength has changed.
    const auto accepted_key = preset_key(v);
    assert(chat_load_preset(lib, variant, current, variant, accepted_key));
    auto rescaled = text;
    rescaled.replace(rescaled.find(":1 sampler"), 2, ":0.5");
    std::ofstream(custom) << rescaled;
    assert(!chat_load_preset(lib, variant, current, {}, accepted_key));
    const auto changed = json::parse(active_model_json(lib, variant, "", false, true, visit)).at("models").at(0);
    assert(changed.at("preset_loras") == 1 && changed.at("preset_revision") != present.at("preset_revision"));
    std::ofstream(custom) << text;
    assert(chat_load_preset(lib, variant, current, {}, accepted_key));
    auto try_list = [&](const std::string& list) {
        ModelEntry test;
        test.defaults = {{"loras", list}};
        return preset_loras(test, loras);
    };
    assert(try_list("disabled.safetensors:0,styles/a%20b.safetensors:-0.75") &&
           loras.size() == 1 && loras.begin()->second == -0.75f);
    const std::string good = "styles/a%20b.safetensors:1";
    const auto unicode = adapter.parent_path() / fs::u8path(u8"\u0442\u0435\u0441\u0442.safetensors");
    tensor_header(unicode, adapter_tensors(4096));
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

void test_moss_preset() {
    using namespace ps5sd;
    const ModelLibrary lib{"data/models", "data/presets"};
    const auto root = fs::path(lib.models_dir);
    tensor_header(root / "moss.safetensors", {
        {"model.diffusion_model.video_embedder.weight", {3072, 128}, "BF16"},
        {"model.diffusion_model.shared_block_modulation.weight", {18432, 3072}, "BF16"}});
    tensor_header(root / "moss-text.gguf", {
        {"token_embd.weight", {248320, 4096}, "Q8_0"}, {"blk.0.ssm_conv1d.weight", {8192, 4}, "F32"}});
    tensor_header(root / "moss-text.safetensors", {
        {"model.language_model.embed_tokens.weight", {248320, 4096}, "BF16"},
        {"model.language_model.layers.0.linear_attn.conv1d.weight", {8192, 1, 4}, "BF16"}});
    tensor_header(root / "klein-text.gguf", klein_fixtures::text());
    tensor_header(root / "flux2.safetensors", klein_fixtures::vae());
    tensor_header(root / "other.safetensors", {{"decoder.conv_in.weight", {512, 16, 3, 3}, "F32"}});
    fs::create_directories(root / "tokenizers");
    // Only the file envelope is inspected here. sd.cpp loads the vocabulary.
    std::ofstream(root / "tokenizers/text.json") << " { \"model\": " << std::string(248044, ' ') << "{} }\n";
    std::ofstream(root / "tokenizers/short.json") << "{}";
    std::ofstream(root / "tokenizers/binary.json") << "GGUF" << std::string(248044, 'x');
    const std::string net = "--diffusion-model\nmoss.safetensors\n";
    const std::string enc = "--llm\nmoss-text.gguf\n";
    const std::string tok = "--tokenizer\ntokenizers/text.json\n";
    const std::string vae = "--vae\nflux2.safetensors\n";
    const auto issue = [&](const std::string & args) {
        const auto e = lib.parse_preset("moss", args);
        assert(e.missing.empty() && model_family(e) == "MOSS-Image");
        return part_reason(e);
    };
    assert(issue(net + enc + tok + vae).empty());
    assert(issue(net + "--qwen2vl=moss-text.gguf\n" + tok + vae).empty());
    assert(!issue(net + enc + tok + vae + "--qwen2vl=klein-text.gguf\n").empty());
    assert(issue(net + "--llm\nmoss-text.safetensors\n" + tok + vae).empty());
    assert(issue(net + enc + vae).find("--tokenizer") != std::string::npos);
    assert(issue(net + tok + vae).find("--llm") != std::string::npos);
    assert(issue(net + enc + tok).find("--vae") != std::string::npos);
    assert(!issue(net + "--llm\nklein-text.gguf\n" + tok + vae).empty());
    assert(!issue(net + enc + tok + "--vae\nother.safetensors\n").empty());
    assert(!issue(net + enc + enc + tok + vae).empty());
    assert(!issue(net + enc + tok + tok + vae).empty());
    assert(!issue(net + enc + tok + vae + vae).empty());
    assert(!issue(net + net + enc + tok + vae).empty());
    assert(!issue(net + "-m\nmoss.safetensors\n" + enc + tok + vae).empty());
    assert(!issue(net + enc + "--tokenizer\ntokenizers/short.json\n" + vae).empty());
    assert(!issue(net + enc + "--tokenizer\ntokenizers/binary.json\n" + vae).empty());
    ModelEntry raw;
    std::string error;
    assert(lib.find("moss.safetensors", raw, error));
    assert(part_reason(raw).find("Qwen3.5") != std::string::npos);
    const auto rows = json::parse(models_json(lib, "", "", false)).at("models");
    bool found = false;
    for (const auto& m : rows) {
        if (m.at("id") != raw.id) continue;
        assert(m.at("part") == "diffusion model" && m.at("stored_type") == "BF16");
        found = true;
    }
    assert(found);
}

void test_package_status() {
    using namespace ps5sd;
    const auto previous = fs::current_path();
    fs::create_directories("package-status");
    fs::current_path("package-status");
    const ModelLibrary lib{"data/models", "data/presets"};
    const auto put = [](const fs::path& file) {
        fs::create_directories(file.parent_path());
        std::ofstream(file, std::ios::binary) << "fixture";
    };
    fs::create_directories(lib.presets_dir);
    for (const auto* path : {"net.safetensors", "llm.gguf", "vae/ae.safetensors", "tokenizers/text.json"})
        put(pkg::root() / path);
    put(pkg::root(true) / "folder/my style.safetensors");
    put("data/models/local.gguf");
    put("data/models/local.json");
    put("data/loras/extra.safetensors");
    put(pkg::root() / "empty.gguf");
    std::ofstream(pkg::root() / "empty.gguf").close();

    const std::string net = "--diffusion-model\nnet.safetensors\n";
    const std::string enc = "--llm\nllm.gguf\n";
    const std::string tok = "--tokenizer\ntokenizers/text.json\n";
    const std::string vae = "--vae\nvae/ae.safetensors\n";
    auto verify = [&](const std::string& text, bool installed, bool complete, bool primary = true) {
        std::ofstream(fs::path(lib.presets_dir) / "split.txt") << text;
        const auto entries = json::parse(models_json(lib, "", "", false)).at("models");
        for (const auto& row : entries) {
            if (row.at("id") != "split") continue;
            assert(row.at("packaged") == primary);  // the primary file alone
            assert(row.at("installed") == installed);
            assert(row.contains("all_packaged") && row.at("all_packaged") == complete);
            return;
        }
        assert(false && "missing split preset");
    };
    verify(net + enc + tok + vae, true, true);
    verify(enc + tok + vae, true, false, false);  // an encoder alone is not the main file
    const auto joined = "--diffusion-model=net.safetensors\n--llm=llm.gguf\n"
                        "--tokenizer=tokenizers/text.json\n--vae=vae/ae.safetensors\n";
    const auto compact = lib.parse_preset("joined", joined);
    assert(compact.args == lib.parse_preset("lines", net + enc + tok + vae).args);
    assert(compact.files.size() == 4 && compact.missing.empty());
    verify(joined, true, true);
    const auto combined = lib.parse_preset("joined", std::string(joined) +
        "--lora-model-dir=pkg-test/loras\n--embd-dir=pkg-test/models/embeddings\n"
        "--hires-upscalers-dir=pkg-test/models/upscalers\n--params-backend=diffusion=disk\n");
    const auto lines = lib.parse_preset("lines", net + enc + tok + vae +
        "--lora-model-dir\npkg-test/loras\n--embd-dir\npkg-test/models/embeddings\n"
        "--hires-upscalers-dir\npkg-test/models/upscalers\n--params-backend\ndiffusion=disk\n");
    assert(combined.args == lines.args && combined.files == compact.files);
    assert(package_error(combined.args).empty());
    verify(net + enc + "--tokenizer=\n" + vae, false, false);
    verify(net + "--llm\nlocal.gguf\n" + tok + vae, true, false);
    verify(net + enc + "--tokenizer\nlocal.json\n" + vae, true, false);
    verify(net + enc + tok + "--vae\nmissing.safetensors\n", false, false);
    verify(net + "--llm\nempty.gguf\n" + tok + vae, true, false);
    verify(net + enc + tok + vae + "# defaults: loras=folder/my%20style.safetensors:1\n", true, true);
    verify(net + enc + tok + vae + "# defaults: loras=extra.safetensors:1\n", true, false);
    verify(net + enc + tok + vae + "# defaults: loras=extra.safetensors:0\n", true, true);
    verify(net + enc + tok + vae + "--lora-model-dir\ndata/loras\n", true, false);
    assert(!package_error({"-m", (pkg::root() / "empty.gguf").u8string()}).empty());
    // The pinned loader treats any weight path ending in .json as an
    // index. A tokenizer is a different kind of JSON, even in a preset
    // which also declares a multi-file text encoder.
    const auto folder = pkg::root() / "split";
    fs::create_directories(folder);
    put(folder / "first.safetensors");
    put("data/models/split/missing.safetensors");
    std::ofstream(folder / "empty.safetensors").close();
    const auto split = net + "--llm=split/encoder.json\n" + tok + vae;
    const auto index = folder / "encoder.json";
    const auto declaration = [&](const std::string& name) {
        return json{{"weight_map", {{"a", "first.safetensors"}, {"b", "first.safetensors"}, {"c", name}}}}.dump();
    };
    for (const auto& bad : std::vector<std::string>{
             declaration("missing.safetensors"), declaration("empty.safetensors"),
             declaration("encoder.json"), declaration("first.safetensors/"),
             declaration("../net.safetensors"), declaration("./first.safetensors"),
             declaration("sub//first.safetensors"), declaration(fs::absolute(folder / "first.safetensors").u8string()),
             "{}", "{", R"({"weight_map":{}})", R"({"weight_map":{"a":4}})", std::string((2 << 20) + 1, ' ')}) {
        std::ofstream(index, std::ios::binary) << bad;
        verify(split, false, false);
        assert(!package_error(lib.parse_preset("bad", split).args).empty());
    }
    put(folder / "nested/second.safetensors");
    std::ofstream(index, std::ios::binary) << declaration("nested/second.safetensors");
    verify(split, true, true);
    const auto multi = lib.parse_preset("multi", split);
    assert(multi.files.size() == 4 && multi.missing.empty());
    assert(multi.bytes == fs::file_size(index) + 5 * std::string("fixture").size());
    assert(package_error(multi.args).empty());
    fs::current_path(previous);
}
}  // namespace

int main() {
    namespace fs = std::filesystem;
    using namespace ps5sd;
    using nlohmann::json;
    assert(pkg::root() == "pkg-test/models");
    test_chat_start();
    test_packaged_klein();
    test_moss_preset();
    test_package_status();
    // Count only this overlay's files, including on repeated CTest runs.
    fs::create_directories("overlay-profile");
    fs::current_path("overlay-profile");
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
    std::cout << "package overlays OK\n";
}
