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
    MiniCPMV4_7Config,
    MiniCPMV4_7ForConditionalGeneration,
    MiniCPMV4_7VisionConfig,
    Qwen3_5MoeTextConfig,
)

from .._common import (
    check_dtype_pattern,
    check_transformers_version,
    print_config_diff,
    push_dir_to_hub,
    set_seed,
    smoke_test,
)


check_transformers_version("5.18.0")

set_seed()

MODEL_ID = "openbmb/MiniCPM-V-4.7-35B-A3B"

processor = AutoProcessor.from_pretrained(MODEL_ID)
generation_config = GenerationConfig.from_pretrained(MODEL_ID)

text_config = Qwen3_5MoeTextConfig(
    vocab_size=248144,
    hidden_size=32,
    # 4 layers, so the reference pattern (3 linear attention layers, then a full attention one) appears once
    num_hidden_layers=4,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    full_attention_interval=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    # Kept: the multimodal rotary sections cover head_dim 256 * partial_rotary_factor 0.25
    head_dim=256,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    attention_bias=False,
    attention_dropout=0.0,
    attn_output_gate=True,
    hidden_act="silu",
    initializer_range=0.02,
    mamba_ssm_dtype="float32",
    max_position_embeddings=262144,
    mtp_num_hidden_layers=1,
    mtp_use_dedicated_embeddings=False,
    output_router_logits=False,
    partial_rotary_factor=0.25,
    rms_norm_eps=1e-06,
    rope_parameters={
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    router_aux_loss_coef=0.001,
    tie_word_embeddings=False,
)
vision_config = MiniCPMV4_7VisionConfig(
    hidden_size=16,
    num_hidden_layers=2,
    num_attention_heads=2,  # head size 16 // 2 = 8, as Flash Attention requires
    intermediate_size=32,
    attention_dropout=0.0,
    hidden_act="gelu_pytorch_tanh",
    image_size=980,
    layer_norm_eps=1e-06,
    num_channels=3,
    patch_size=14,
)
config = MiniCPMV4_7Config(
    text_config=text_config,
    vision_config=vision_config,
    # After the first of the 2 vision layers (the reference: after layer 6 of 27), so the window-attention merger runs
    insert_layer_id=0,
    downsample_mode="16x",
    mrope_mode="canvas",
    image_token_id=248056,
    video_token_id=248057,
    image_start_id=248078,
    image_end_id=248079,
    slice_start_id=248088,
    slice_end_id=248089,
    newline_id=198,
    version=4.7,
    tie_word_embeddings=False,
)
model = MiniCPMV4_7ForConditionalGeneration(config).to(dtype=torch.bfloat16)

smoke_test(model, processor)
print_config_diff(MODEL_ID, model)

expert_weight = re.compile(r"(model\.language_model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.weight")
with tempfile.TemporaryDirectory() as tmp_dir:
    # Saved with the checkpoint names of the reference: fused experts (`gate_up_proj`, `down_proj`), not one per expert
    model.save_pretrained(tmp_dir)
    state_dict = load_file(os.path.join(tmp_dir, "model.safetensors"))
    experts = {}
    for name in list(state_dict):
        if match := expert_weight.fullmatch(name):
            prefix, index, proj = match.groups()
            experts.setdefault(prefix, {}).setdefault(proj, {})[int(index)] = state_dict.pop(name)
    for prefix, projs in experts.items():
        num_experts = len(projs["down"])
        state_dict[f"{prefix}.gate_up_proj"] = torch.stack(
            [torch.cat([projs["gate"][i], projs["up"][i]]) for i in range(num_experts)]
        )
        state_dict[f"{prefix}.down_proj"] = torch.stack([projs["down"][i] for i in range(num_experts)])
    check_dtype_pattern(MODEL_ID, state_dict)
    save_file(state_dict, os.path.join(tmp_dir, "model.safetensors"), metadata={"format": "pt"})
    model = MiniCPMV4_7ForConditionalGeneration.from_pretrained(tmp_dir)
    smoke_test(model, processor)
    push_dir_to_hub(tmp_dir, model, processor, generation_config, "tiny", "4.7")
