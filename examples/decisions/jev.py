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
#     "trl",
#     "transformers @ git+https://github.com/huggingface/transformers.git@refs/pull/51382/head",
# ]
# ///

"""Train JEV on typed requests with the shared decision collator.

python examples/decisions/jev.py --model_name_or_path autotrust/JEV-9B --dataset_name your/decision-requests \
    --output_dir output/jev --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
    --activation_checkpointing false
"""

from dataclasses import dataclass, field

from datasets import load_dataset
from swe_decision import SWE_DECISION_DATASET, format_swe_decision, load_swe_decision
from transformers import (
    AutoModel,
    AutoModelForDecision,
    AutoTokenizer,
    JevConfig,
    JevForDecision,
    JevProcessor,
    set_seed,
)

from trl import ModelConfig, ScriptArguments, TrlParser
from trl.experimental.decision import DataCollatorForDecision, DecisionConfig, DecisionTrainer


@dataclass
class JevScriptArguments(ScriptArguments):
    train_new_head: bool = field(
        default=False, metadata={"help": "Train a new JEV projection over a frozen text encoder."}
    )
    max_eval_samples: int = field(default=128, metadata={"help": "Number of SWE-Decision evaluation rows."})


def main(script_args, training_args, model_args):
    set_seed(training_args.seed)
    if training_args.per_device_train_batch_size != 1 or training_args.per_device_eval_batch_size != 1:
        raise ValueError("JEV requires per-device train and eval batch sizes of one")

    is_swe_decision = script_args.dataset_name == SWE_DECISION_DATASET
    streaming = script_args.dataset_streaming or is_swe_decision
    if streaming and training_args.max_steps <= 0:
        raise ValueError("Streaming training requires a positive --max_steps")

    model_kwargs = dict(training_args.model_init_kwargs or {})
    model_kwargs.setdefault("revision", model_args.model_revision)
    model_kwargs.setdefault("dtype", model_args.dtype)
    if model_args.attn_implementation is not None:
        model_kwargs["attn_implementation"] = model_args.attn_implementation
    if script_args.train_new_head:
        encoder = AutoModel.from_pretrained(model_args.model_name_or_path, **model_kwargs)
        model = JevForDecision(JevConfig(text_config=encoder.config, hidden_size=encoder.config.hidden_size))
        model.model = encoder.requires_grad_(False)
    else:
        model = AutoModelForDecision.from_pretrained(model_args.model_name_or_path, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    processor = JevProcessor(tokenizer, model.decision_config)
    collator = DataCollatorForDecision(processor)
    if is_swe_decision:
        dataset = load_swe_decision()
    else:
        dataset = load_dataset(script_args.dataset_name, name=script_args.dataset_config, streaming=streaming)
    train_dataset = dataset[script_args.dataset_train_split]
    eval_dataset = dataset[script_args.dataset_test_split] if script_args.dataset_test_split is not None else None
    if is_swe_decision:
        train_dataset = train_dataset.shuffle(seed=training_args.seed, buffer_size=128).map(
            format_swe_decision, remove_columns=train_dataset.column_names
        )
        if eval_dataset is not None:
            eval_dataset = eval_dataset.take(script_args.max_eval_samples).map(
                format_swe_decision, remove_columns=eval_dataset.column_names
            )

    trainer = DecisionTrainer(
        model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=collator,
    )

    result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)
    trainer.save_metrics("train", result.metrics)
    if training_args.eval_strategy != "no":
        trainer.save_metrics("eval", trainer.evaluate())
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)
    trainer.end()


if __name__ == "__main__":
    parser = TrlParser((JevScriptArguments, DecisionConfig, ModelConfig))
    main(*parser.parse_args_and_config())
