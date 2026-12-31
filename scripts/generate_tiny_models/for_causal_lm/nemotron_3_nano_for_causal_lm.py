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
import tempfile

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, GenerationConfig, NemotronHConfig, NemotronHForCausalLM
from transformers.utils import is_kernels_available

from .._common import (
    check_dtype_pattern,
    check_transformers_version,
    init_weights_tiny_model,
    print_config_diff,
    push_dir_to_hub,
    set_seed,
    smoke_test,
)


check_transformers_version("5.3.0")
# Remove once the version above is raised past 5.3.0 (fixed in transformers 5.4.0, transformers#44887)
if is_kernels_available():
    raise RuntimeError("Uninstall kernels: transformers 5.3.0 fails to load the Mamba Hub kernels (TypeError).")

set_seed()

MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
generation_config = GenerationConfig.from_pretrained(MODEL_ID)
config = NemotronHConfig(
    vocab_size=len(tokenizer.vocab),
    hidden_size=16,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=32,
    layers_block_type=["mamba", "attention", "moe"],  # one of each block type
    mamba_num_heads=8,
    mamba_head_dim=4,
    mamba_n_groups=1,
    ssm_state_size=16,
    mamba_d_conv=4,
    mamba_expand=2,
    n_routed_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    moe_shared_expert_intermediate_size=32,
    use_mamba_kernels=True,
    max_position_embeddings=262144,
    routed_scaling_factor=2.5,
    # Reference-only keys; `norm_eps` is the reference's alias for `layer_norm_epsilon`.
    norm_eps=1e-05,
    partial_rotary_factor=1.0,
    rope_theta=10000,
)
model = NemotronHForCausalLM(config).to(dtype=torch.bfloat16)
init_weights_tiny_model(model)

# Restore float32 for the Mamba mixer weights that the upstream model keeps in fp32.
for i, block_type in enumerate(config.layers_block_type):
    if block_type == "mamba":
        mixer = model.model.layers[i].mixer
        mixer.A_log.data = mixer.A_log.data.float()
        mixer.D.data = mixer.D.data.float()

smoke_test(model, tokenizer)
check_dtype_pattern(MODEL_ID, model)
print_config_diff(MODEL_ID, model)
with tempfile.TemporaryDirectory() as tmp_dir:
    model.save_pretrained(tmp_dir)
    # transformers 5.16.0+ doesn't load the singular embedding key that 5.3.0 saves (#9208)
    state_dict = load_file(os.path.join(tmp_dir, "model.safetensors"))
    state_dict["backbone.embeddings.weight"] = state_dict.pop("backbone.embedding.weight")
    save_file(state_dict, os.path.join(tmp_dir, "model.safetensors"), metadata={"format": "pt"})
    model = NemotronHForCausalLM.from_pretrained(tmp_dir, device_map="cuda")
    smoke_test(model, tokenizer)
    push_dir_to_hub(tmp_dir, model, tokenizer, generation_config, "tiny", "nano")
