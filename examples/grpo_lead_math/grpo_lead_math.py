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

# /// script
# dependencies = [
#     "trl[peft]",
#     "math-verify",
#     "latex2sympy2_extended",
#     "trackio",
#     "kernels",
# ]
# ///

"""
GRPO with the length-scaled accuracy reward from GRPO-LEAD (https://huggingface.co/papers/2504.09696), to curb
overthinking: among the correct completions of a prompt, shorter ones get more reward.

For each prompt, the lengths (in tokens) of the correct completions are standardized to a z-score `z` within the
group. A correct completion gets `exp(-alpha * z)`, an incorrect one gets `-1`. Unlike `get_cosine_scaled_reward` in
`trl.rewards`, there is no fixed length budget: the pressure toward shorter answers is relative to the prompt's own completions, so it
applies the same way to easy prompts (all answers short) and hard ones (all answers long).

The paper's difficulty-aware advantage reweighting is not included here: it changes the advantage computation, not the
reward.

A note on `alpha`: GRPO standardizes rewards within each group by default (`scale_rewards="group"`), so when all the
completions of a prompt are correct, `exp(-alpha * z)` is re-standardized into advantages that are nearly identical to
plain `-z`, whatever `alpha` is. `alpha` only matters:

- in mixed groups (some correct, some incorrect), where it sets how strongly length competes with correctness. At
  `alpha=0.5`, the advantage spread among correct completions stays well below the gap between correct and incorrect
  ones; around `alpha=1` they are comparable, and at `alpha=2` the longest correct completions get advantages close
  to the incorrect ones.
- with `--scale_rewards none`, where the rewards are only centered, so `alpha` directly sets the size of the length
  term.

pip install math_verify

python examples/grpo_lead_math/grpo_lead_math.py \
    --model_name_or_path Qwen/Qwen3-0.6B \
    --output_dir grpo-lead-Qwen3-0.6B \
    --learning_rate 1e-6 \
    --dtype bfloat16 \
    --max_completion_length 1024 \
    --use_peft \
    --lora_target_modules q_proj v_proj \
    --log_completions \
    --per_device_train_batch_size 8 \
    --num_generations 8 \
    --beta 0.0 \
    --scale_rewards group \
    --alpha 0.05

For multi-GPU training, replace `python` with `torchrun --nproc_per_node 8` and add `--deepspeed`
`examples/deepspeed_configs/zero3.json`.
"""

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

import torch
from datasets import load_dataset

from trl import (
    GRPOConfig,
    GRPOTrainer,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_peft_config,
    get_quantization_config,
)
from trl.rewards import reasoning_accuracy_reward, think_format_reward


@dataclass
class GRPOLeadArguments:
    alpha: float = field(
        default=0.05,
        metadata={
            "help": "Strength of the length shaping: correct completions get `exp(-alpha * z)`. The paper uses 0.05."
        },
    )


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, GRPOConfig, ModelConfig, GRPOLeadArguments))
    script_args, training_args, model_args, lead_args = parser.parse_args_and_config()
    ################
    # Model
    ################
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    training_args.model_init_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
    )

    ################
    # Dataset
    ################
    train_dataset = load_dataset("AI-MO/NuminaMath-TIR", split="train[:5%]")

    SYSTEM_PROMPT = (
        "A conversation between user and assistant. The user asks a question, and the assistant solves it. The "
        "assistant first thinks about the reasoning process in the mind and then provides the user with the answer. "
        "The reasoning process and answer are enclosed within <think></think> tags, i.e., <think>\nThis is my "
        "reasoning.\n</think>\nThis is my answer."
    )

    def make_conversation(example):
        return {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": example["problem"]},
            ],
        }

    train_dataset = train_dataset.map(make_conversation, remove_columns=["messages", "problem"])

    ################
    # Reward
    ################
    def length_scaled_accuracy_reward(prompts, completions, completion_ids, solution, log_extra=None, **kwargs):
        correct = reasoning_accuracy_reward(completions, solution, log_extra=log_extra)

        # Group the completions by prompt: GRPO generates `num_generations` completions per prompt
        groups = defaultdict(list)
        for i, prompt in enumerate(prompts):
            groups[str(prompt)].append(i)

        rewards = [None if c is None else -1.0 for c in correct]  # unparseable gold: None, incorrect: -1
        length_z = [None] * len(completions)
        for indices in groups.values():
            correct_indices = [i for i in indices if correct[i] == 1.0]
            lengths = [len(completion_ids[i]) for i in correct_indices]
            mean = statistics.mean(lengths) if lengths else 0.0
            std = statistics.stdev(lengths) if len(lengths) > 1 else 0.0
            for i, length in zip(correct_indices, lengths, strict=True):
                length_z[i] = (length - mean) / std if std > 0 else 0.0
                rewards[i] = math.exp(-lead_args.alpha * length_z[i])

        if log_extra is not None:
            log_extra("length_z", length_z)
        return rewards

    ################
    # Training
    ################
    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        reward_funcs=[think_format_reward, length_scaled_accuracy_reward],
        train_dataset=train_dataset,
        quantization_config=get_quantization_config(model_args),
        peft_config=get_peft_config(model_args),
    )

    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)

    trainer.end()
