// What net_family.hpp says.
#include "net_family.hpp"
#include "ps5sd_perf.hpp"

#include <algorithm>
#include <bitset>
#include <cctype>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>

#include "json.hpp"

namespace fs = std::filesystem;

namespace ps5sd {

namespace {

// ---------- reading the tensor list ----------

bool starts(const std::string & s, const std::string & p) { return s.compare(0, p.size(), p) == 0; }

bool ends(const std::string & s, const std::string & p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}


struct Reader {
    std::ifstream & in;
    bool            bad = false;
    const bool      buffered = perf::flag("PS5SD_GGUF_BUFFERED");
    uint64_t        seeks = 0, skips = 0, bytes = 0;

    template <typename T> T get() {
        T v{};
        if (!in.read(reinterpret_cast<char *>(&v), sizeof v)) {
            bad = true;
        }
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (bad || n > (1u << 20)) {
            bad = true;
            return {};
        }
        std::string s(n, '\0');
        if (n && !in.read(&s[0], (std::streamsize) n)) {
            bad = true;
        }
        return s;
    }
    void skip(uint64_t n) {
        if (bad || n > uint64_t((std::numeric_limits<std::streamoff>::max)()) || n > UINT64_MAX - bytes) {
            bad = true;
            return;
        }
        bytes += n;
        // A Qwen GGUF can have hundreds of thousands of short strings.
        // Consume them through the current file buffer without repeatedly
        // invalidating it. Large metadata arrays still cost a single seek.
        if (buffered && n <= 256) {
            ++skips;
            if (n) {
                in.ignore(static_cast<std::streamsize>(n));
                bad = !in || in.gcount() != static_cast<std::streamsize>(n);
            }
        } else {
            ++seeks;
            in.seekg(static_cast<std::streamoff>(n), std::ios::cur);
            bad = !in;
        }
    }
    // One metadata value of GGUF type t (the tokenizer's arrays hold 100k+ strings: skipped, not kept).
    void skip_value(uint32_t t, int depth = 0) {
        static const int size[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
        if (t == 8) {
            const uint64_t n = get<uint64_t>();
            skip(n);
        } else if (t == 9 && depth == 0) {
            const uint32_t et = get<uint32_t>();
            const uint64_t n  = get<uint64_t>();
            if (et < 13 && et != 8 && et != 9) {
                if (n > UINT64_MAX / size[et]) bad = true;
                else skip(n * size[et]);
            } else {
                for (uint64_t i = 0; i < n && !bad; i++) {
                    skip_value(et, depth + 1);
                }
            }
        } else if (t < 13 && t != 8 && t != 9) {
            skip(size[t]);
        } else {
            bad = true;
        }
    }
};

bool read_gguf(std::ifstream & in, std::vector<NetTensor> & out) {
    perf::Timer clock(perf::gguf_scan_us);
    Reader         r{ in };
    const uint32_t version = r.get<uint32_t>();
    const uint64_t n_t     = r.get<uint64_t>();
    const uint64_t n_kv    = r.get<uint64_t>();
    if (r.bad || (version != 2 && version != 3) || n_t > 200000 || n_kv > 100000) {
        return false;
    }
    for (uint64_t i = 0; i < n_kv && !r.bad; i++) {
        r.str();
        r.skip_value(r.get<uint32_t>());
    }
    for (uint64_t i = 0; i < n_t && !r.bad; i++) {
        NetTensor      t;
        t.name             = r.str();
        const uint32_t nd  = r.get<uint32_t>();
        if (nd > 8) {
            return false;
        }
        for (uint32_t d = 0; d < nd; d++) {
            const auto dim = r.get<uint64_t>();
            if (dim > INT32_MAX) return false;
            t.shape.push_back(static_cast<int64_t>(dim));
        }
        std::reverse(t.shape.begin(), t.shape.end());  // ggml's ne[0] is torch's last dimension
        // Numeric type ids from the pinned ggml.h. Preserve unknown ids
        // instead of inferring a quantization from the file name.
        const auto type = r.get<uint32_t>();
        switch (type) {
            case 0: t.dtype = "F32"; break;
            case 1: t.dtype = "F16"; break;
            case 2: t.dtype = "Q4_0"; break;
            case 8: t.dtype = "Q8_0"; break;
            case 12: t.dtype = "Q4_K"; break;
            case 13: t.dtype = "Q5_K"; break;
            case 14: t.dtype = "Q6_K"; break;
            case 30: t.dtype = "BF16"; break;
            default: t.dtype = "ggml_" + std::to_string(type); break;
        }
        r.get<uint64_t>();                             // offset
        out.push_back(std::move(t));
    }
    if (!r.bad) {
        perf::add(perf::gguf_scans);
        perf::add(perf::gguf_skipped_bytes, r.bytes);
        perf::add(perf::gguf_seeks, r.seeks);
        perf::add(perf::gguf_buffered_skips, r.skips);
    }
    return !r.bad;
}

// The "format" of a ComfyUI quantization JSON ({"format": "int8_tensorwise", ...}); "" for anything else.
std::string comfy_format(const std::string & text) {
    const nlohmann::json j = nlohmann::json::parse(text, nullptr, false);
    if (!j.is_object()) {
        return "";
    }
    const auto it = j.find("format");
    return it != j.end() && it->is_string() ? it->get<std::string>() : "";
}

bool read_safetensors(std::ifstream & in, std::vector<NetTensor> & out, ComfyQuant * quant) {
    uint64_t n = 0;
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(&n), sizeof n) || n < 2 || n > (100u << 20)) {
        return false;
    }
    std::string head(n, '\0');
    if (!in.read(&head[0], (std::streamsize) n)) {
        return false;
    }
    const nlohmann::json j = nlohmann::json::parse(head, nullptr, false);
    if (!j.is_object()) {
        return false;
    }
    for (const auto & kv : j.items()) {
        if (kv.key() == "__metadata__") {
            // ComfyUI: {"_quantization_metadata": "{\"layers\": {\"<module>\": {\"format\": ...}}}"}
            const auto qm = kv.value().is_object() ? kv.value().find("_quantization_metadata") : kv.value().end();
            if (quant && qm != kv.value().end() && qm->is_string()) {
                const nlohmann::json m = nlohmann::json::parse(qm->get<std::string>(), nullptr, false);
                const auto layers = m.is_object() ? m.find("layers") : m.end();
                if (layers != m.end() && layers->is_object()) {
                    for (const auto & layer : layers->items()) {
                        const auto f = layer.value().is_object() ? layer.value().find("format") : layer.value().end();
                        if (f != layer.value().end() && f->is_string()) {
                            quant->in_metadata.insert(f->get<std::string>());
                        }
                    }
                }
            }
            continue;
        }
        if (!kv.value().is_object()) {
            continue;
        }
        const auto it = kv.value().find("shape");
        if (it == kv.value().end() || !it->is_array()) {
            continue;
        }
        NetTensor t;
        t.name = kv.key();
        for (const auto & d : *it) {
            if (!d.is_number_integer() || d.get<uint64_t>() > INT32_MAX) return false;
            t.shape.push_back(d.get<int64_t>());
        }
        const auto dt = kv.value().find("dtype");
        if (dt != kv.value().end() && dt->is_string()) {
            t.dtype = dt->get<std::string>();
        }
        // a ".comfy_quant" tensor holds its module's quantization as JSON bytes (sd.cpp reads these)
        const auto off = kv.value().find("data_offsets");
        if (quant && ends(t.name, ".comfy_quant") && off != kv.value().end() && off->is_array() && off->size() == 2 &&
            (*off)[0].is_number_unsigned() && (*off)[1].is_number_unsigned()) {
            const uint64_t begin = (*off)[0].get<uint64_t>(), end = (*off)[1].get<uint64_t>();
            if (end > begin && end - begin <= 4096) {
                std::string text(end - begin, '\0');
                in.clear();
                in.seekg((std::streamoff) (8 + n + begin));
                if (in.read(&text[0], (std::streamsize) text.size())) {
                    const std::string f = comfy_format(text);
                    quant->in_tensors.insert(f.empty() ? "?" : f);
                } else {
                    quant->in_tensors.insert("?");  // the data is not there (a cut file): sd.cpp would fail on it
                }
            }
        }
        out.push_back(std::move(t));
    }
    return true;
}

// ---------- telling the network ----------

// A tensor name as the network holds it, lower case with '_' as '.' (kohya
// writes double_blocks_3_img_mlp_0 for double_blocks.3.img_mlp.0), and what
// the tensor is: a weight, a LoRA's down (A) or up (B) half, or other.
enum class Role { weight, down, up, other };

struct Key {
    std::string k;
    Role        role = Role::other;
};

Key key_of(const std::string & name) {
    std::string s = name;
    // the wrappers of checkpoints and LoRAs (diffusers, kohya, PEFT)
    for (bool again = true; again;) {
        again = false;
        for (const char * p : { "model.diffusion_model.", "diffusion_model.", "transformer.", "lora_unet_",
                                "lora_transformer_", "base_model.model.", "unet." }) {
            if (starts(s, p)) {
                s     = s.substr(std::strlen(p));
                again = true;
            }
        }
    }
    for (char & c : s) {
        c = c == '_' ? '.' : (char) std::tolower((unsigned char) c);
    }
    Key out;
    for (const auto & r : std::initializer_list<std::pair<const char *, Role>>{
             { ".lora.down.weight", Role::down }, { ".lora.a.weight", Role::down }, { ".lora.up.weight", Role::up },
             { ".lora.b.weight", Role::up },
             // PEFT names the adapter: "...lora_A.default.weight"
             { ".lora.a.default.weight", Role::down }, { ".lora.b.default.weight", Role::up },
             { ".weight", Role::weight } }) {
        if (ends(s, r.first)) {
            out.k    = s.substr(0, s.size() - std::strlen(r.first));
            out.role = r.second;
            return out;
        }
    }
    out.k = s;
    return out;
}

// The number after a prefix ("double.blocks.12.img..." -> 12), or -1.
int index_after(const std::string & k, const std::string & prefix) {
    if (!starts(k, prefix) || k.size() <= prefix.size() || !std::isdigit((unsigned char) k[prefix.size()])) {
        return -1;
    }
    // The family detector adds one for the layer count. Saturate oversized
    // indices instead of wrapping a corrupt name to a valid Klein block.
    const auto index = std::strtoul(k.c_str() + prefix.size(), nullptr, 10);
    return static_cast<int>(std::min<unsigned long>(index, (std::numeric_limits<int>::max)() - 1));
}

// The rest after "<prefix><number>.", or "" when k does not start so.
std::string after_index(const std::string & k, const std::string & prefix) {
    if (index_after(k, prefix) < 0) {
        return "";
    }
    size_t i = prefix.size();
    while (i < k.size() && std::isdigit((unsigned char) k[i])) {
        i++;
    }
    return i < k.size() && k[i] == '.' ? k.substr(i + 1) : "";
}

// A weight's or a LoRA down half's input width; a weight's or an up half's output width.
int64_t in_dim(const Key & key, const NetTensor & t) {
    return (key.role == Role::weight || key.role == Role::down) && t.shape.size() >= 2 ? t.shape[1] : 0;
}

int64_t out_dim(const Key & key, const NetTensor & t) {
    return (key.role == Role::weight || key.role == Role::up) && t.shape.size() >= 2 ? t.shape[0] : 0;
}

}  // namespace

bool read_net_tensors(const std::string & path, std::vector<NetTensor> & out, ComfyQuant * quant) {
    out.clear();
    if (quant) {
        *quant = ComfyQuant{};
    }
    std::ifstream in(fs::u8path(path), std::ios::binary);
    char          magic[4] = {};
    if (!in.read(magic, 4)) {
        return false;
    }
    if (std::memcmp(magic, "GGUF", 4) == 0) {
        return read_gguf(in, out);
    }
    return read_safetensors(in, out, quant);
}

std::string net_family_of(const std::vector<NetTensor> & tensors) {
    int     flux_double = 0, flux_single = 0;  // the highest block index + 1
    bool    flux3 = false, bfl_double = false, sd3 = false, wan = false, zimage = false, unet = false, moss = false,
            krea2 = false, anima = false;
    int64_t hidden = 0, mlp = 0, linear1 = 0, wan_dim = 0, context = 0;
    bool moss_gate = false, moss_down = false;
    for (const NetTensor & t : tensors) {
        const Key key = key_of(t.name);
        if (key.role == Role::other) {
            // Chinoll stores layers.N.proj.*.lora_A/B without a trailing .weight.
            // Family hints only. These are not authorization to run an edit.
            if (t.shape.size() == 2 && t.dtype == "BF16") {
                const auto part = after_index(key.k, "layers.");
                if (part == "proj.ffn.up.gate.lora.b" && t.shape[0] == 16384 && t.shape[1] == 64) moss_gate = true;
                if (part == "proj.ffn.down.lora.a" && t.shape[0] == 64 && t.shape[1] == 8192) moss_down = true;
            }
            continue;
        }
        const std::string & k = key.k;
        std::string         rest;
        if (k.find("content.mode.blocks") != std::string::npos || k.find("txt.mode.blocks") != std::string::npos ||
            ends(after_index(k, "single.blocks."), "mlp.in")) {
            flux3 = true;
        }
        if (!(rest = after_index(k, "double.blocks.")).empty() || !(rest = after_index(k, "transformer.blocks.")).empty()) {
            bfl_double  = bfl_double || index_after(k, "double.blocks.") >= 0;
            flux_double = std::max(flux_double, std::max(index_after(k, "double.blocks."), index_after(k, "transformer.blocks.")) + 1);
            if (rest == "img.attn.qkv" || rest == "attn.to.q") {
                hidden = std::max(hidden, in_dim(key, t));
            }
            // diffusers names FLUX.2's gated MLP ff.linear_in
            if (rest == "img.mlp.0" || rest == "ff.net.0.proj" || rest == "ff.linear.in") {
                mlp = std::max(mlp, out_dim(key, t));
            }
        }
        if (!(rest = after_index(k, "single.blocks.")).empty() || !(rest = after_index(k, "single.transformer.blocks.")).empty()) {
            flux_single = std::max(flux_single, std::max(index_after(k, "single.blocks."), index_after(k, "single.transformer.blocks.")) + 1);
            if (rest == "linear1" || rest == "attn.to.qkv.mlp.proj") {  // the second: diffusers' FLUX.2
                linear1 = std::max(linear1, out_dim(key, t));
                hidden  = std::max(hidden, in_dim(key, t));
            }
        }
        sd3 = sd3 || index_after(k, "joint.blocks.") >= 0;
        rest = after_index(k, "blocks.");
        // MOSS-Image: its blocks' gated MLP (proj.ffn_up_gate, proj.ffn_down), and the model's shared modulation
        if (starts(rest, "proj.ffn.up.gate") || starts(rest, "proj.ffn.down") || k == "shared.block.modulation" ||
            k == "video.head.modulation") {
            moss = true;
        }
        // Krea 2: its text fusion (txtfusion.*, diffusers: text_fusion.*) and its blocks' attention (attn.wq ...)
        if (starts(k, "txtfusion.") || starts(k, "text.fusion.") || starts(rest, "attn.wq") || starts(rest, "attn.wk")) {
            krea2 = true;
        }
        // Anima (Cosmos-Predict2's blocks): q_proj / output_proj where Wan has q / o, mlp.layer1, and the
        // adapter in front of them that reads the LLM's states
        if (starts(rest, "self.attn.q.proj") || starts(rest, "self.attn.output.proj") ||
            starts(rest, "cross.attn.q.proj") || starts(rest, "cross.attn.output.proj") || starts(rest, "mlp.layer") ||
            starts(rest, "adaln.modulation") || starts(k, "llm.adapter.")) {
            anima = true;
        }
        if (starts(rest, "self.attn") || starts(rest, "cross.attn") || starts(rest, "ffn")) {
            wan = true;
            if (rest == "self.attn.q") {
                wan_dim = std::max(wan_dim, std::max(in_dim(key, t), out_dim(key, t)));
            }
        }
        rest = after_index(k, "layers.");
        if (starts(rest, "attention") || starts(rest, "feed.forward") || starts(rest, "adaln") ||
            starts(k, "noise.refiner") || starts(k, "context.refiner")) {
            zimage = true;
        }
        if (ends(k, ".attn2.to.k") || ends(k, ".attn2.to.v")) {
            unet    = true;
            context = std::max(context, in_dim(key, t));
        }
    }

    if (moss || (moss_gate && moss_down)) {
        return "MOSS-Image";
    }
    if (krea2) {
        return "Krea 2";
    }
    if (flux3) {
        return "FLUX.3 Klein";
    }
    // diffusers' transformer_blocks alone are SD 3 as well: FLUX only with single blocks or FLUX.1's width
    if (flux_single || bfl_double || (flux_double && hidden == 3072)) {
        // FLUX.1 and FLUX.2 share the names; the MLP says which (4x wide, or gated 3x: 6x),
        // else the block count (FLUX.2 Klein 4B has 5 double and 20 single blocks).
        int gen = 0;
        if (hidden && mlp) {
            gen = mlp == 4 * hidden ? 1 : mlp == 6 * hidden ? 2 : 0;
        } else if (hidden && linear1) {
            gen = linear1 == 7 * hidden ? 1 : linear1 == 9 * hidden ? 2 : 0;
        }
        if (!gen && hidden && hidden != 3072) {
            gen = 2;  // FLUX.1 is 3072 wide
        }
        // FLUX.2 has at most 8 double blocks (XLabs LoRAs name no layer this reads, only blocks)
        if (!gen && (flux_double > 8 || (hidden == 3072 && (flux_double > 5 || flux_single > 20)))) {
            gen = 1;
        }
        if (gen == 1) {
            return "FLUX.1";
        }
        if (gen == 2) {
            return hidden == 3072 ? "FLUX.2 Klein 4B" : hidden == 4096 ? "FLUX.2 Klein 9B" : hidden == 6144 ? "FLUX.2 Dev" : "FLUX.2";
        }
        return "FLUX";
    }
    if (sd3) {
        return "SD 3";
    }
    if (anima) {
        return "Anima";
    }
    if (wan) {
        return wan_dim == 1536 ? "Wan 1.3B" : wan_dim == 3072 ? "Wan 5B" : wan_dim == 5120 ? "Wan 14B" : "Wan";
    }
    if (zimage) {
        return "Z-Image";
    }
    if (unet) {
        return context == 2048 ? "SDXL" : context == 1024 ? "SD 2.1" : context == 768 ? "SD 1.5" : "";
    }
    return "";
}

struct ComponentHeader {
    bool conflict = false;
    bool primary  = false;
    bool adapter  = false;
    bool recurrent = false;
    bool qwen35_table = false;
    bool flux2_decoder = false;
};

// The last row used for padding is 151643. Qwen3.5 has the same width
// but a different vocabulary and recurrent layers.
static bool klein_embedding(const std::vector<int64_t> & shape) {
    return shape.size() == 2 && shape[0] > 151643 && shape[0] != 248320 && shape[1] == 4096;
}

static bool recurrent_layer(const std::string & key) {
    return ends(key, ".ssm.conv1d") || ends(key, ".linear.attn.conv1d");
}

// The header cache already knows the family. Do not classify all tensor
// names a second time just to decide whether this is a standalone part.
static std::string classify_part(const std::vector<NetTensor> & tensors, bool net, ComponentHeader * header = nullptr) {
    bool text_encoder = false, vae = false;
    for (const NetTensor & t : tensors) {
        const auto key = key_of(t.name);
        const auto & k = key.k;
        // A 9B chat preset can name a different Qwen encoder or an older
        // VAE. Their roles match, but the dimensions fed to Klein do not.
        if (header && (key.role == Role::down || key.role == Role::up)) header->adapter = true;
        if (header && key.role == Role::weight) {
            const auto & dims = t.shape;
            const bool table = k == "token.embd" || k == "model.embed.tokens" || k == "model.language.model.embed.tokens";
            const bool image = k == "img.in" || k == "x.embedder";
            const bool text = k == "txt.in" || k == "context.embedder";
            const bool encoder = ends(k, "encoder.conv.out"), decoder = ends(k, "decoder.conv.in");
            const bool recurrent = recurrent_layer(k);
            if (recurrent) header->recurrent = true;
            if (table && dims.size() == 2 && dims[0] == 248320 && dims[1] == 4096) header->qwen35_table = true;
            if (decoder && dims.size() == 4 && dims[1] == 32) header->flux2_decoder = true;
            if (table || image || text || encoder || decoder) header->primary = true;
            if (recurrent || (table && !klein_embedding(dims)) ||
                (image && (dims.size() != 2 || dims[0] != 4096 || dims[1] != 128)) ||
                (text && (dims.size() != 2 || dims[0] != 4096 || dims[1] != 12288)) ||
                (encoder && (dims.size() != 4 || dims[0] != 64)) ||
                (decoder && (dims.size() != 4 || dims[1] != 32))) header->conflict = true;
        }
        // CLIP (text_model, OpenCLIP's resblocks), T5 (encoder.block), an LLM
        // (llama.cpp's blk.N and token_embd, or Hugging Face's layers.N.self_attn),
        // and the text encoders inside a checkpoint (cond_stage_model, conditioner)
        if (k.find("text.model.") != std::string::npos || k.find("resblocks.") != std::string::npos ||
            k.find("encoder.block.") != std::string::npos || starts(k, "blk.") || starts(k, "enc.blk.") ||
            k == "model.language.model.embed.tokens" ||
            starts(k, "token.embd") || (k.find("layers.") != std::string::npos && k.find(".self.attn.") != std::string::npos) ||
            starts(k, "cond.stage.model.") || starts(k, "conditioner.embedders.")) {
            text_encoder = true;
        }
        // a VAE's decoder (ldm and diffusers: conv_in; Wan: conv1 and upsamples)
        if (k.find("decoder.conv.in") != std::string::npos || k.find("decoder.conv1") != std::string::npos ||
            k.find("decoder.upsamples.") != std::string::npos) {
            vae = true;
        }
    }
    if (net) {
        return text_encoder ? "" : "diffusion model";
    }
    return text_encoder ? "text encoder" : vae ? "VAE" : "";
}

std::string net_part_of(const std::vector<NetTensor> & tensors) {
    return classify_part(tensors, !net_family_of(tensors).empty());
}

NetFormat net_format_of(const std::vector<NetTensor> & tensors, const ComfyQuant & quant) {
    const auto  named = [&](const char * f) { return quant.in_tensors.count(f) || quant.in_metadata.count(f); };
    bool        fp8 = false, fp4 = false, scaled = false, i8 = false;
    std::string torchao;  // the dtype of a torchao layer's data (unsloth's files: <layer>._weight_qdata)
    for (const NetTensor & t : tensors) {
        if (ends(t.name, ".weight") && (t.dtype == "F8_E4M3" || t.dtype == "F8_E5M2")) {
            fp8 = true;
        }
        i8     = i8 || (ends(t.name, ".weight") && t.dtype == "I8");
        fp4    = fp4 || ends(t.name, ".weight_scale_2");  // NVFP4's second scale
        scaled = scaled || ends(t.name, ".weight_scale") || ends(t.name, ".scale_weight");
        if (torchao.empty() && ends(t.name, "._weight_qdata")) {
            torchao = t.dtype.empty() ? "?" : t.dtype;
        }
    }
    NetFormat out;
    const char * gguf = " A GGUF of the model (Q4_K_M, Q8_0) runs on the PS5.";
    if (!torchao.empty()) {
        out.label = torchao == "I8" ? "torchao INT8" : torchao.rfind("F8", 0) == 0 ? "torchao FP8" : "torchao";
        out.note  = "The file is quantized with torchao (its layers are _weight_qdata and _weight_scale), and "
                    "stable-diffusion.cpp does not read that." + std::string(gguf);
        out.loads = false;
        return out;
    }
    if (named("nvfp4") || fp4) {
        out.label = "ComfyUI NVFP4";
        out.note  = std::string("NVFP4 is a 4-bit format for NVIDIA's newest GPUs, and stable-diffusion.cpp cannot read it.") + gguf;
        out.loads = false;
        return out;
    }
    const bool w4a8 = named("asym_w4a8_int8"), w4a4 = named("convrot_w4a4"), int8 = named("int8_tensorwise");
    const bool unread = quant.in_tensors.count("?") > 0;
    if (w4a8 || w4a4 || int8 || unread) {
        out.label = w4a8 ? "ComfyUI W4A8" : w4a4 ? "ComfyUI INT4 (W4A4)" : int8 ? "ComfyUI INT8" : "ComfyUI quantized";
        if (quant.in_tensors.empty()) {
            // sd.cpp reads a layer's format from its .comfy_quant tensor only: without one, the I8 weights mean nothing
            out.note  = "The file names the format of its layers only in its metadata (_quantization_metadata), "
                        "and stable-diffusion.cpp does not read that, so it cannot run the file." + std::string(gguf);
            out.loads = false;
        } else if (unread) {
            out.note  = "A .comfy_quant tensor of the file cannot be read: the file is damaged or incomplete.";
            out.loads = false;
        } else {
            // sd.cpp runs such layers on the CPU when the GPU has no INT8 dot product; on the PS5 that ends the
            // title with SIGBUS (an INT8 Qwen3-VL text encoder, twice, 2026-11-22, CONSOLE.md)
            out.note  = "stable-diffusion.cpp reads it, but the PS5's GPU has no INT8 dot product, and running these "
                        "layers on the CPU instead ends PS5SD." + std::string(gguf);
            out.loads = false;
        }
        return out;
    }
    if (i8) {
        // I8 weights without .comfy_quant or ComfyUI's metadata: sd.cpp has nothing that says how to use them
        out.label = "INT8";
        out.note  = "Its INT8 layers come without a format stable-diffusion.cpp reads (ComfyUI's .comfy_quant tensors), "
                    "so it cannot run the file." + std::string(gguf);
        out.loads = false;
        return out;
    }
    if (fp8) {
        out.label = scaled || named("float8_e4m3fn") ? "FP8 (scaled)" : "FP8";
        out.note  = "The PS5's GPU has no FP8, so stable-diffusion.cpp turns each layer into BF16 while it runs. "
                    "It works, but takes about 1.7 times as long as a Q8_0 GGUF of the model.";
    }
    return out;
}

std::string net_precision_of(const std::vector<NetTensor> & tensors) {
    // By parameter count, so a few F32 layer norms do not mask BF16 matrices.
    std::map<std::string, long double> counts;
    for (const auto & t : tensors) {
        if (t.dtype.empty() || t.shape.size() < 2) continue;
        long double n = 1;
        for (auto dim : t.shape) {
            if (dim <= 0 || dim > INT32_MAX) { n = 0; break; }
            n *= dim;
        }
        if (n > 0) counts[t.dtype] += n;
    }
    const auto best = std::max_element(counts.begin(), counts.end(),
                                        [](const auto & a, const auto & b) { return a.second < b.second; });
    return best == counts.end() ? "" : best->first;
}

// Matrix precision alone is ambiguous (e.g. a Q8_0 Qwen3-4B). Recognize
// the three separate components of the packaged 9B profile by their tensors.
// Shapes here have already been converted from GGML order to torch order.
// A custom chat preset may change precision while retaining the same blocks.
static KleinPart klein_layout(const std::vector<NetTensor> & tensors, bool reference) {
    std::bitset<8>  dual;
    std::bitset<24> single;
    std::bitset<36> query, key, norm;
    bool input = false, text = false, table = false;
    bool encoder = false, decoder = false;
    for (const auto & t : tensors) {
        const auto info = key_of(t.name);
        if (info.role == Role::down || info.role == Role::up) return KleinPart::none;
        if (info.role != Role::weight) continue;
        const auto & k = info.k;
        const auto & dims = t.shape;
        const bool bf16 = !reference || t.dtype == "BF16";
        const bool q8 = !reference || t.dtype == "Q8_0";
        auto matrix = [&](int64_t out, int64_t in) {
            return dims.size() == 2 && dims[0] == out && dims[1] == in;
        };
        if (k == "img.in" || k == "x.embedder") input = matrix(4096, 128) && bf16;
        if (k == "txt.in" || k == "context.embedder") text = matrix(4096, 12288) && bf16;
        for (const char * prefix : { "double.blocks.", "transformer.blocks." }) {
            const int i = index_after(k, prefix);
            if (i < 0) continue;
            if (size_t(i) >= dual.size()) return KleinPart::none;
            const auto part = after_index(k, prefix);
            if (bf16 && ((part == "img.attn.qkv" && matrix(12288, 4096)) ||
                          (part == "attn.to.q" && matrix(4096, 4096)))) dual.set(i);
        }
        for (const char * prefix : { "single.blocks.", "single.transformer.blocks." }) {
            const int i = index_after(k, prefix);
            if (i < 0) continue;
            if (size_t(i) >= single.size()) return KleinPart::none;
            const auto part = after_index(k, prefix);
            if ((part == "linear1" || part == "attn.to.qkv.mlp.proj") &&
                matrix(36864, 4096) && bf16) single.set(i);
        }
        if (recurrent_layer(k)) return KleinPart::none;
        if (k == "token.embd" || k == "model.embed.tokens") {
            table = klein_embedding(dims) && q8;
        }
        for (const char * prefix : { "blk.", "model.layers." }) {
            const int i = index_after(k, prefix);
            if (i < 0) continue;
            if (size_t(i) >= query.size()) return KleinPart::none;
            const auto part = after_index(k, prefix);
            if ((part == "attn.q" || part == "self.attn.q.proj") && matrix(4096, 4096) && q8)
                query.set(i);
            if ((part == "attn.k" || part == "self.attn.k.proj") && matrix(1024, 4096) && q8)
                key.set(i);
            if ((part == "attn.q.norm" || part == "self.attn.q.norm") && dims.size() == 1 && dims[0] == 128)
                norm.set(i);
        }
        if (dims.size() == 4 && dims[2] == 3 && dims[3] == 3 &&
            (!reference || t.dtype == "F16" || t.dtype == "BF16" || t.dtype == "F32")) {
            if (ends(k, "encoder.conv.out") && dims[0] == 64 && dims[1] > 0) encoder = true;
            if (ends(k, "decoder.conv.in") && dims[0] > 0 && dims[1] == 32) decoder = true;
        }
    }
    if (input && text && dual.all() && single.all() && !table && !decoder) return KleinPart::diffusion;
    if (table && query.all() && key.all() && norm.all() && !input && !decoder) return KleinPart::llm;
    if (encoder && decoder && !input && !table) return KleinPart::vae;
    return KleinPart::none;
}

KleinPart klein_part_of(const std::vector<NetTensor> & tensors) {
    return klein_layout(tensors, true);
}

namespace {

struct Seen {
    uint64_t           size;
    fs::file_time_type time;
    std::string        family, part;
    NetFormat          format;
    std::string        precision;
    KleinPart          klein = KleinPart::none;
    KleinPart          layout = KleinPart::none;
    ComponentHeader    header{};
};

// A file's family, part and format, read once per path, size and modification time.
bool seen(const std::string & path, Seen & out) {
    struct Entry {
        std::mutex          mutex;
        std::optional<Seen> value;
    };
    static std::mutex                   index;
    static std::map<std::string, Entry> cache;

    std::error_code ec;
    const auto p = fs::u8path(path);
    auto size = fs::file_size(p, ec);
    if (ec) return false;

    // Map entries are never erased. Other files can be inspected while this
    // path's first reader parses a large tokenizer.
    Entry * entry;
    {
        std::lock_guard<std::mutex> lock(index);
        entry = &cache[path];
    }
    std::unique_lock<std::mutex> lock(entry->mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
        lock.lock();
        size = fs::file_size(p, ec);
        if (ec) return false;
    }
    const auto time = fs::last_write_time(p, ec);
    const bool dated = !ec;
    if (dated && entry->value && entry->value->size == size && entry->value->time == time) {
        out = *entry->value;
        return true;
    }
    std::vector<NetTensor> tensors;
    ComfyQuant             quant;
    out = Seen{ size, time, "", "", {}, "" };
    if (read_net_tensors(path, tensors, &quant)) {
        out.header.conflict = tensors.empty();
        out.family = net_family_of(tensors);
        out.part   = classify_part(tensors, !out.family.empty(), &out.header);
        out.format = net_format_of(tensors, quant);
        out.precision = net_precision_of(tensors);
        if (out.format.loads && ((out.family == "FLUX.2 Klein 9B" && out.precision == "BF16") ||
                                 (out.part == "text encoder" && out.precision == "Q8_0") || out.part == "VAE"))
            out.klein = klein_part_of(tensors);
        out.layout = out.klein;
        if (out.layout == KleinPart::none && out.format.loads && !out.header.conflict && !out.header.adapter &&
            (out.family == "FLUX.2 Klein 9B" || out.part == "text encoder" || out.part == "VAE"))
            out.layout = klein_layout(tensors, false);
    } else {
        // Do not mistake a truncated tensor header for an unfamiliar
        // but usable part. Other container types keep their old fallback.
        auto ext = p.extension().u8string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) { return (char)std::tolower(ch); });
        out.header.conflict = ext == ".gguf" || ext == ".safetensors" || ext == ".sft";
    }
    // Never publish descriptors if the file changed during discovery.
    if (fs::file_size(p, ec) != size || ec) return false;
    if (dated) {
        if (fs::last_write_time(p, ec) != time || ec) return false;
        entry->value = out;
    }
    return true;
}

}  // namespace

std::string net_part(const std::string & path) {
    Seen s;
    return seen(path, s) ? s.part : "";
}

std::string net_family(const std::string & path) {
    Seen s;
    return seen(path, s) ? s.family : "";
}

bool klein_9b_component(const std::string & path, const std::string & role) {
    Seen s;
    if (!seen(path, s) || !s.size || !s.format.loads || s.header.conflict) return false;
    // A small adapter may carry only a shared FLUX hint. Neither a full
    // component nor an adapter for another family can substitute for it.
    if (role == "lora")
        return !s.header.primary && (s.header.adapter || s.part.empty()) && starts("FLUX.2 Klein 9B", s.family);
    if (s.header.adapter || s.part != role) return false;
    if (role == "text encoder") return s.layout == KleinPart::llm;
    if (role == "VAE") return s.layout == KleinPart::vae;
    return role == "diffusion model" && s.layout == KleinPart::diffusion;
}

bool klein_9b_conflict(const std::string & path, const std::string & role) {
    Seen s;
    return seen(path, s) && (s.header.conflict || s.header.adapter || (!s.part.empty() && s.part != role));
}

bool moss_component(const std::string & path, const std::string & role) {
    Seen s;
    if (!seen(path, s) || !s.size || !s.format.loads || s.header.adapter) return false;
    if (role == "llm") return s.part == "text encoder" && s.header.qwen35_table && s.header.recurrent;
    return role == "vae" && s.part == "VAE" && s.header.flux2_decoder;
}

KleinPart klein_part(const std::string & path) {
    Seen s;
    return seen(path, s) ? s.klein : KleinPart::none;
}

std::string net_precision(const std::string & path) {
    Seen s;
    return seen(path, s) ? s.precision : "";
}

NetFormat net_format(const std::string & path) {
    Seen s;
    return seen(path, s) ? s.format : NetFormat{};
}

}  // namespace ps5sd
