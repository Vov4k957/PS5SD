// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "net_family.hpp"
#include <string>
#include <vector>

// Header descriptors only. No tensor payloads or tokenizer entries.
namespace klein_fixtures {
using List = std::vector<ps5sd::NetTensor>;

inline List diffusion(bool diffusers = false) {
    List t{{diffusers ? "x_embedder.weight" : "img_in.weight", {4096, 128}, "BF16"},
           {diffusers ? "context_embedder.weight" : "txt_in.weight", {4096, 12288}, "BF16"}};
    for (int i = 0; i < 8; ++i) {
        const auto layer = std::to_string(i);
        if (diffusers) t.push_back({"transformer_blocks." + layer + ".attn.to_q.weight", {4096, 4096}, "BF16"});
        else t.push_back({"double_blocks." + layer + ".img_attn.qkv.weight", {12288, 4096}, "BF16"});
    }
    for (int i = 0; i < 24; ++i) {
        const auto layer = std::to_string(i);
        const auto name = diffusers ? "single_transformer_blocks." + layer + ".attn.to_qkv_mlp_proj.weight"
                                    : "single_blocks." + layer + ".linear1.weight";
        t.push_back({name, {36864, 4096}, "BF16"});
    }
    return t;
}

inline List text() {
    List t{{"token_embd.weight", {151936, 4096}, "Q8_0"}};
    for (int i = 0; i < 36; ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        t.push_back({prefix + "attn_q.weight", {4096, 4096}, "Q8_0"});
        t.push_back({prefix + "attn_k.weight", {1024, 4096}, "Q8_0"});
        t.push_back({prefix + "attn_q_norm.weight", {128}, "F32"});
    }
    return t;
}

inline List vae() {
    return {{"encoder.conv_out.weight", {64, 512, 3, 3}, "F32"},
            {"decoder.conv_in.weight", {512, 32, 3, 3}, "F32"}};
}
}  // namespace klein_fixtures
