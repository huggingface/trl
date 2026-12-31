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
#     "transformers @ git+https://github.com/huggingface/transformers.git@refs/pull/50649/head",
#     "accelerate @ git+https://github.com/huggingface/accelerate.git",
# ]
# ///

"""
Train CLM projection heads on typed decisions with a frozen SmolLM2 encoder.

python examples/decisions/clm_typed_decisions.py --config examples/decisions/clm_typed_decisions.yaml

torchrun --nproc_per_node=2 \
    examples/decisions/clm_typed_decisions.py --config examples/decisions/clm_typed_decisions.yaml
"""

import json
import math
import random
from dataclasses import dataclass, field

import numpy as np
import torch
from datasets import Dataset, Features, Json, Value, load_dataset
from swe_decision import SWE_DECISION_DATASET, format_swe_decision, load_swe_decision
from transformers import AutoModel, AutoTokenizer, EarlyStoppingCallback, set_seed
from transformers.decision import parse_questions

from trl import ModelConfig, ScriptArguments, TrlParser
from trl.experimental.decision import DataCollatorForDecision, DecisionConfig, DecisionTrainer


@dataclass
class ClmScriptArguments(ScriptArguments):
    dataset_name: str = field(default="LocalLLaMA/typed-decisions", metadata={"help": "Typed decision dataset."})
    dataset_config: str = field(default="all", metadata={"help": "Dataset workflow."})
    validation_fraction: float = field(
        default=0.1, metadata={"help": "Fraction of source rows held out for validation."}
    )
    max_length: int = field(default=2047, metadata={"help": "Maximum state or candidate token length."})
    head_width: int = field(default=1536, metadata={"help": "Projection-head hidden width."})
    projection_dim: int = field(default=512, metadata={"help": "Normalized embedding width."})
    head_depth: int = field(default=3, metadata={"help": "Projection-head depth."})
    freeze_encoder: bool = field(default=True, metadata={"help": "Train only the projection heads and temperature."})
    max_train_samples: int | None = field(default=None, metadata={"help": "Limit training source rows."})
    max_eval_samples: int | None = field(default=None, metadata={"help": "Limit validation source rows."})


@dataclass
class ClmModelArguments(ModelConfig):
    model_name_or_path: str = field(
        default="HuggingFaceTB/SmolLM2-135M", metadata={"help": "Text encoder checkpoint."}
    )


def prepare_dataset(dataset, decision_config):
    requests, target_probs = [], []
    for row in dataset:
        state = json.loads(row["state"])
        questions = json.loads(row["questions"])
        gold = json.loads(row["gold"])
        for question in parse_questions(questions, decision_config):
            answer = gold.get(question.name)
            if answer is None or "label" not in answer:
                continue
            label = answer["label"]
            label = str(label).lower() if isinstance(label, bool) else str(label)
            probabilities = answer.get("probabilities") or {}
            targets = {option: float(probabilities[option]) for option in question.options if option in probabilities}
            total = sum(targets.values())
            targets = {option: value / total for option, value in targets.items()} if total else {label: 1.0}
            requests.append(json.dumps({"state": state, "questions": {question.name: questions[question.name]}}))
            target_probs.append(targets)
    return Dataset.from_dict(
        {"request": requests, "target_probs": target_probs},
        features=Features({"request": Value("string"), "target_probs": Json()}),
    )


def soft_cross_entropy(logits, labels, option_mask, **kwargs):
    # CLM pools candidates across the batch. Normalize over each question's own options.
    log_probs = logits.float().masked_fill(~option_mask, -torch.inf).log_softmax(-1)
    return -(labels * log_probs.masked_fill(~option_mask, 0.0)).sum(-1).mean()


def compute_metrics(prediction):
    return {"accuracy": float(np.mean(prediction.predictions.argmax(-1) == prediction.label_ids.argmax(-1)))}


def main(script_args, training_args, model_args):
    from transformers import ClmConfig, ClmForDecision, ClmProcessor

    set_seed(training_args.seed)
    is_swe_decision = script_args.dataset_name == SWE_DECISION_DATASET
    if is_swe_decision and training_args.max_steps <= 0:
        raise ValueError("Streaming training requires a positive --max_steps")
    training_args.accelerator_config.dispatch_batches = False
    training_args.accelerator_config.split_batches = False
    model_kwargs = dict(training_args.model_init_kwargs or {})
    model_kwargs.setdefault("revision", model_args.model_revision)
    model_kwargs.setdefault("dtype", model_args.dtype)
    if model_args.attn_implementation is not None:
        model_kwargs["attn_implementation"] = model_args.attn_implementation
    encoder = AutoModel.from_pretrained(model_args.model_name_or_path, **model_kwargs)
    model = ClmForDecision(
        ClmConfig(
            text_config=encoder.config,
            hidden_size=script_args.head_width,
            projection_dim=script_args.projection_dim,
            num_hidden_layers=script_args.head_depth,
        ),
        model=encoder,
    )
    model.base_model.requires_grad_(not script_args.freeze_encoder)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    if is_swe_decision:
        model.loss_function = soft_cross_entropy
        dataset = load_swe_decision()
        train_dataset = dataset[script_args.dataset_train_split].shuffle(seed=training_args.seed, buffer_size=128)
        if script_args.max_train_samples is not None:
            train_dataset = train_dataset.take(script_args.max_train_samples)
        eval_dataset = dataset[script_args.dataset_test_split].take(script_args.max_eval_samples or 128)
        train_dataset = train_dataset.map(format_swe_decision, remove_columns=train_dataset.column_names)
        eval_dataset = eval_dataset.map(format_swe_decision, remove_columns=eval_dataset.column_names)
    else:
        dataset = load_dataset(
            script_args.dataset_name, name=script_args.dataset_config, split=script_args.dataset_train_split
        )
        ids = sorted(dataset.unique("id"))
        random.Random(training_args.seed).shuffle(ids)
        validation_ids = set(ids[: max(1, round(script_args.validation_fraction * len(ids)))])
        train_dataset = dataset.filter(lambda row: row["id"] not in validation_ids)
        eval_dataset = dataset.filter(lambda row: row["id"] in validation_ids)
        if script_args.max_train_samples is not None:
            train_dataset = train_dataset.select(range(script_args.max_train_samples))
        if script_args.max_eval_samples is not None:
            eval_dataset = eval_dataset.select(range(script_args.max_eval_samples))

    max_length = encoder.config.max_position_embeddings if is_swe_decision else script_args.max_length
    processor = ClmProcessor(tokenizer, model.decision_config)
    collator = DataCollatorForDecision(
        processor,
        processor_kwargs={
            "max_state_length": max_length,
            "max_option_length": max_length,
            "truncation": "error" if is_swe_decision else tokenizer.truncation_side,
        },
    )

    if not is_swe_decision:
        with training_args.main_process_first(desc="Preparing typed decisions"):
            train_dataset = prepare_dataset(train_dataset, model.decision_config)
            eval_dataset = prepare_dataset(eval_dataset, model.decision_config)

    trainer = DecisionTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
    )
    steps = training_args.max_steps
    if steps < 0:
        updates_per_epoch = math.ceil(len(trainer.get_train_dataloader()) / training_args.gradient_accumulation_steps)
        steps = math.ceil(training_args.num_train_epochs * updates_per_epoch)
    trainer.lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
        trainer.create_optimizer(),
        max_lr=training_args.learning_rate,
        total_steps=steps,
        pct_start=0.1,
        anneal_strategy="cos",
    )
    if not training_args.resume_from_checkpoint:
        trainer.save_metrics("eval_before", trainer.evaluate())
    result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)
    model.decision_config.save_pretrained(training_args.output_dir)
    trainer.save_metrics("train", result.metrics)
    trainer.save_metrics("eval", trainer.evaluate())
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)
    trainer.end()


if __name__ == "__main__":
    parser = TrlParser((ClmScriptArguments, DecisionConfig, ClmModelArguments))
    main(*parser.parse_args_and_config())
