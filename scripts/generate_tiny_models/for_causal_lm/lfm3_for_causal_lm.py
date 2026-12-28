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

import torch
from transformers import AutoTokenizer, GenerationConfig, Lfm3Config, Lfm3ForCausalLM

from .._common import (
    check_dtype_pattern,
    check_transformers_version,
    init_weights_tiny_model,
    print_config_diff,
    push_to_hub,
    set_seed,
    smoke_test,
)


# LFM3 was introduced in transformers 5.23.0, above TRL's floor, so the floor CI job skips the tests using it.
check_transformers_version("5.23.0")

set_seed()

MODEL_ID = "LiquidAI/LFM3-1.7B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
generation_config = GenerationConfig.from_pretrained(MODEL_ID)
config = Lfm3Config(
    vocab_size=128000,
    hidden_size=8,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,  # a multiple of 8, as Flash Attention requires
    num_hidden_layers=3,
    intermediate_size=32,
    # One layer of each type the reference interleaves.
    layer_types=["conv", "sliding_attention", "full_attention"],
    # Non-size fields kept aligned with the reference so the tiny config only differs in what we scale down.
    max_position_embeddings=262144,
    norm_eps=1e-05,
    rope_parameters={
        "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
        "sliding_attention": {"rope_theta": 10000, "rope_type": "default"},
    },
    sliding_window=256,
    conv_bias=False,
    conv_L_cache=7,
    use_sandwich_norm=True,
    bos_token_id=124894,
    eos_token_id=124900,
    pad_token_id=124893,
    tie_word_embeddings=True,
    use_cache=True,
)
model = Lfm3ForCausalLM(config).to(dtype=torch.bfloat16)
init_weights_tiny_model(model)
smoke_test(model, tokenizer)
check_dtype_pattern(MODEL_ID, model)
print_config_diff(MODEL_ID, model)
push_to_hub(model, tokenizer, generation_config, "tiny")
