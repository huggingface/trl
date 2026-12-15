# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
import tempfile

import torch
from safetensors.torch import load_file, save_file
from transformers import (
    AutoTokenizer,
    DeepseekV41Config,
    DeepseekV41ForCausalLM,
    DeepseekV41TextConfig,
    DeepseekV41VisionConfig,
    FineGrainedFP8Config,
)

from .._common import (
    check_dtype_pattern,
    check_transformers_version,
    init_weights_tiny_model,
    print_config_diff,
    push_dir_to_hub,
    set_seed,
    smoke_test,
)


check_transformers_version("5.28.0")

set_seed()

# DeepSeek-V4.1-Flash-1017 has the same config
MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash"

# The reference ships no processor or generation config: the tiny model has none either
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

text_config = DeepseekV41TextConfig(
    vocab_size=129280,
    hidden_size=32,
    moe_intermediate_size=32,
    # 7 layers, so that each per-layer pattern of the reference appears at least once: 2 sliding-window layers, then
    # compression ratio 2 (layer 2 makes the KV and index entries and is an Engram layer, layer 3 reuses them), then
    # ratio 1 (layer 4 makes the KV, index and candidate entries, layer 5 reuses them, layer 6 makes index entries only)
    num_hidden_layers=7,
    num_attention_heads=4,
    num_key_value_heads=1,
    # The KV, the grouped output input and the index keys are rounded to FP8 in blocks of 32 values
    head_dim=64,
    qk_rope_head_dim=8,
    q_lora_rank=32,
    o_lora_rank=16,
    o_groups=2,
    n_routed_experts=4,
    n_shared_experts=1,
    num_experts_per_tok=2,
    index_n_heads=2,
    index_head_dim=32,
    # Smaller than the test sequences, so that the sparse attention paths actually drop keys
    index_topk=4,
    sliding_window=8,
    candidate_topk_blocks=2,
    candidate_block_size=2,
    # The last 3 entries are the DSpark layers
    compress_ratios=[0, 0, 2, 2, 1, 1, 1, 0, 0, 0],
    kv_source_layer_ids=[2, 4],
    index_source_layer_ids=[2, 4, 6],
    candidate_source_layer_id=4,
    engram_layer_ids=[1, 2],
    heads_per_ngram=2,
    # The FP8 Engram tables are scaled in blocks of 32 values per row
    ngram_head_dim=32,
    ngram_vocab_size_base=32,
    # The primes above `ngram_vocab_size_base` that the n-gram hasher picks, summed per Engram layer
    ngram_num_embeddings=[280, 434],
    dspark_target_layer_ids=[4, 5, 6],
    topk_method="noaux_tc",
)
vision_config = DeepseekV41VisionConfig(
    num_hidden_layers=2,
    hidden_size=16,
    num_attention_heads=2,  # head size 16 // 2 = 8, as Flash Attention requires
    intermediate_size=32,
)
config = DeepseekV41Config(text_config=text_config, vision_config=vision_config, image_token_id=129264)
model = DeepseekV41ForCausalLM(config).to(dtype=torch.bfloat16)
init_weights_tiny_model(model)

# Restore float32 for the parameters the reference keeps in fp32: the attention sinks, the router biases and the mHC
for layer in model.model.language_model.layers:
    layer.self_attn.sinks.data = layer.self_attn.sinks.data.float()
    layer.mlp.gate.e_score_correction_bias.data = layer.mlp.gate.e_score_correction_bias.data.float()
    layer.mlp.gate.e_score_correction_bias_vl.data = layer.mlp.gate.e_score_correction_bias_vl.data.float()
    for hc in (layer.attn_hc, layer.ffn_hc):
        hc.fn.data = hc.fn.data.float()
        hc.base.data = hc.base.data.float()
        hc.scale.data = hc.scale.data.float()

# Quantized like the reference checkpoint, with its 32x32 blocks and power-of-two (ue8m0) scales stored in `scale`:
# the attention, shared expert and Engram linears in FP8 blocks of 32x32, the Engram tables in FP8 blocks of 32 values
# per row, and the routed experts in FP4 (two e2m1 values per byte) blocks of 32 values per row
fp8_weights = re.compile(
    r"layers\.\d+\.(attn\.(wq_a|wq_b|wkv|wo_a|wo_b|indexer\.wq_b)|ffn\.shared_experts\.w[123]|engram\.wkv)\.weight"
)
fp8_tables = re.compile(r"layers\.\d+\.engram\.embed\.weight")
fp4_weights = re.compile(r"layers\.\d+\.ffn\.experts\.\d+\.w[123]\.weight")
fp4_values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def quantize(weight, block_rows, max_value):
    rows, cols = weight.shape
    blocks = weight.float().view(rows // block_rows, block_rows, cols // 32, 32)
    scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(dim=(1, 3)) / max_value)))
    return (blocks / scale[:, None, :, None]).view(rows, cols), scale.to(torch.float8_e8m0fnu)


with tempfile.TemporaryDirectory() as tmp_dir:
    # Saved with the checkpoint names of the reference
    model.save_pretrained(tmp_dir)
    state_dict = load_file(os.path.join(tmp_dir, "model.safetensors"))
    # Not stored in the reference, which needs `set_ngram_token_map` after loading
    del state_dict["model.language_model.ngram_hasher.token_map"]
    for name, weight in list(state_dict.items()):
        if fp8_weights.fullmatch(name) or fp8_tables.fullmatch(name):
            block_rows = 32 if fp8_weights.fullmatch(name) else 1
            weight, scale = quantize(weight, block_rows, torch.finfo(torch.float8_e4m3fn).max)
            state_dict[name] = weight.to(torch.float8_e4m3fn)
        elif fp4_weights.fullmatch(name):
            weight, scale = quantize(weight, 1, 6.0)
            codes = (weight[..., None] - fp4_values).abs().argmin(dim=-1).to(torch.uint8)
            state_dict[name] = (codes[:, 0::2] | codes[:, 1::2] << 4).view(torch.int8)
        else:
            continue
        state_dict[name.removesuffix("weight") + "scale"] = scale
    # The other keys of the quantization config are filled in by the config class
    config.quantization_config = {
        "activation_scheme": "dynamic",
        "expert_dtype": "fp4",
        "quant_method": "fp8",
        "scale_fmt": "ue8m0",
        "weight_block_size": [32, 32],
    }
    check_dtype_pattern(MODEL_ID, state_dict)
    print_config_diff(MODEL_ID, model)
    config.save_pretrained(tmp_dir)
    save_file(state_dict, os.path.join(tmp_dir, "model.safetensors"), metadata={"format": "pt"})
    # Dequantized, as TRL loads it: the FP8 kernel fails on single-block weights (huggingface/kernels-community#1426)
    model = DeepseekV41ForCausalLM.from_pretrained(
        tmp_dir, device_map="cuda", quantization_config=FineGrainedFP8Config(dequantize=True)
    )
    model.set_ngram_token_map(tokenizer)
    smoke_test(model, tokenizer)
    push_dir_to_hub(tmp_dir, model, tokenizer, None, "tiny")
