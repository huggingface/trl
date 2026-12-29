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
    AutoProcessor,
    GenerationConfig,
    GlmLoopConfig,
    GlmLoopForConditionalGeneration,
    GlmLoopTextConfig,
    GlmLoopVisionConfig,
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

MODEL_ID = "zai-org/GLM-5.4"

processor = AutoProcessor.from_pretrained(MODEL_ID)
generation_config = GenerationConfig.from_pretrained(MODEL_ID)
# save_pretrained rejects top_p without do_sample
generation_config.top_p = None

text_config = GlmLoopTextConfig(
    vocab_size=154880,
    hidden_size=32,
    intermediate_size=32,
    # Not 32: the FP8 experts kernels return wrong values for 32x32 expert weights
    moe_intermediate_size=64,
    # 3 dense prelude, 2 looped sparse and 1 sparse coda layers
    num_hidden_layers=6,
    loop_prelude_layers=3,
    loop_layers=2,
    loop_cycles=2,
    loop_coda_layers=1,
    # Smaller than the test sequences, so the window drops keys
    loop_swa_window=8,
    indexer_types=["full", "full", "full", "shared", "full", "shared"],
    num_attention_heads=4,
    num_key_value_heads=4,
    n_shared_experts=1,
    n_routed_experts=4,
    num_experts_per_tok=2,
    kv_lora_rank=32,
    q_lora_rank=32,
    qk_rope_head_dim=8,
    qk_nope_head_dim=8,
    v_head_dim=8,
    index_head_dim=16,
    index_n_heads=2,
    # Smaller than the test sequences, so the selection drops keys
    index_topk=8,
    first_k_dense_replace=3,
    index_share_for_mtp_iteration=True,
    indexer_rope_interleave=True,
    moe_router_dtype="float32",
    num_nextn_predict_layers=1,
    rope_interleave=True,
    rope_parameters={
        "mrope_section": [1, 1, 2],
        "partial_rotary_factor": 1.0,
        "rope_theta": 8000000,
        "rope_type": "default",
    },
    scoring_func="sigmoid",
    topk_method="noaux_tc",
    eos_token_id=[154820, 154827, 154829],
    pad_token_id=154820,
)
vision_config = GlmLoopVisionConfig(
    depth=2,
    hidden_size=16,
    num_heads=2,  # head size 16 // 2 = 8, as Flash Attention requires
    intermediate_size=32,
    out_hidden_size=32,
    projection_intermediate_size=32,
    image_size=448,
)
config = GlmLoopConfig(text_config=text_config, vision_config=vision_config, eos_token_id=[154820, 154827, 154829])
model = GlmLoopForConditionalGeneration(config).to(dtype=torch.bfloat16)
init_weights_tiny_model(model)

# The reference keeps only the router's correction bias in fp32
for layer in model.model.language_model.layers[3:]:
    layer.mlp.gate.e_score_correction_bias.data = layer.mlp.gate.e_score_correction_bias.data.float()

# Modules the reference keeps unquantized (layer 6 is the MTP layer)
vision_block_modules = ["attn.k_norm", "attn.proj", "attn.proj.bias", "attn.q_norm", "attn.qkv", "attn.qkv.bias"]
vision_block_modules += [
    f"mlp.{proj}{suffix}" for proj in ["down_proj", "gate_proj", "up_proj"] for suffix in ["", ".bias"]
]
vision_block_modules += ["norm1", "norm2"]
vision_modules = ["downsample", "downsample.bias", "merger.down_proj", "merger.gate_proj"]
vision_modules += ["merger.post_projection_norm", "merger.post_projection_norm.bias", "merger.proj", "merger.up_proj"]
vision_modules += ["patch_embed.proj", "patch_embed.proj.bias", "post_layernorm"]
layer_modules = ["input_layernorm", "post_attention_layernorm", "self_attn.kv_a_layernorm", "self_attn.q_a_layernorm"]
indexer_modules = [f"self_attn.indexer.{name}" for name in ["k_norm", "k_norm.bias", "weights_proj"]]
modules_to_not_convert = ["lm_head", "model.language_model.embed_tokens", "model.language_model.norm", "visual"]
modules_to_not_convert += [f"model.language_model.loop_damp_gates.{i}{s}" for i in range(2) for s in ["", ".bias"]]
modules_to_not_convert += [f"model.language_model.layers.{i}.{name}" for i in range(7) for name in layer_modules]
modules_to_not_convert += [
    f"model.language_model.layers.{i}.{name}" for i in [0, 1, 2, 4, 6] for name in indexer_modules
]
modules_to_not_convert += [
    f"model.language_model.layers.{i}.mlp.gate{s}" for i in range(3, 7) for s in ["", ".e_score_correction_bias"]
]
modules_to_not_convert += [
    f"model.language_model.layers.6.{name}" for name in ["eh_proj", "enorm", "hnorm", "shared_head.norm"]
]
modules_to_not_convert += [f"model.visual.{name}" for name in vision_modules]
modules_to_not_convert += [f"model.visual.blocks.{i}.{name}" for i in range(2) for name in vision_block_modules]
# MXFP8 weights, like the reference
fp8_weights = re.compile(
    r"model\.language_model\.layers\.\d+\.(mlp\.(experts\.\d+\.|shared_experts\.)?(gate|up|down)_proj"
    r"|self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj|indexer\.wk|indexer\.wq_b))\.weight"
)
with tempfile.TemporaryDirectory() as tmp_dir:
    # Saved with the checkpoint names of the reference (unfused experts)
    model.save_pretrained(tmp_dir)
    state_dict = load_file(os.path.join(tmp_dir, "model.safetensors"))
    for name, weight in list(state_dict.items()):
        if fp8_weights.fullmatch(name):
            blocks = weight.float().unflatten(-1, (-1, 32))
            amax = blocks.abs().amax(dim=-1).clamp(min=torch.finfo(torch.float32).tiny)
            exponent = torch.ceil(torch.log2(amax / torch.finfo(torch.float8_e4m3fn).max))
            state_dict[name] = (blocks / torch.exp2(exponent)[..., None]).flatten(-2).to(torch.float8_e4m3fn)
            state_dict[f"{name}_scale_inv"] = (exponent + 127).to(torch.uint8)
    config.quantization_config = {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "modules_to_not_convert": sorted(modules_to_not_convert),
        "quant_method": "mxfp8",
        "scale_fmt": "ue8m0",
        "weight_block_size": [1, 32],
    }
    check_dtype_pattern(MODEL_ID, state_dict)
    print_config_diff(MODEL_ID, model)
    config.save_pretrained(tmp_dir)
    save_file(state_dict, os.path.join(tmp_dir, "model.safetensors"), metadata={"format": "pt"})
    model = GlmLoopForConditionalGeneration.from_pretrained(tmp_dir, device_map="cuda")
    smoke_test(model, processor)
    push_dir_to_hub(tmp_dir, model, processor, generation_config, "tiny")
