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
from transformers import AutoTokenizer, BartConfig, BartModel

from .._common import check_dtype_pattern, check_transformers_version, print_config_diff, push_to_hub, set_seed


check_transformers_version()

set_seed()

MODEL_ID = "facebook/bart-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
config = BartConfig(
    d_model=96,  # head size 96 // 12 = 8, as Flash Attention requires
    encoder_layers=6,
    decoder_layers=6,
    encoder_attention_heads=12,
    decoder_attention_heads=12,
    encoder_ffn_dim=3072,
    decoder_ffn_dim=3072,
    activation_dropout=0.1,
    attention_dropout=0.1,
    classif_dropout=0.1,
    add_bias_logits=False,
    add_final_layer_norm=False,
    normalize_before=False,
    normalize_embedding=True,
    gradient_checkpointing=False,
    forced_bos_token_id=0,
    early_stopping=True,
    no_repeat_ngram_size=3,
    num_beams=4,
    task_specific_params={
        "summarization": {"length_penalty": 1.0, "max_length": 128, "min_length": 12, "num_beams": 4},
        "summarization_cnn": {"length_penalty": 2.0, "max_length": 142, "min_length": 56, "num_beams": 4},
        "summarization_xsum": {"length_penalty": 1.0, "max_length": 62, "min_length": 11, "num_beams": 6},
    },
)
model = BartModel(config).to(dtype=torch.float32)
check_dtype_pattern(MODEL_ID, model)
print_config_diff(MODEL_ID, model)
push_to_hub(model, tokenizer, None, "tiny")
