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
# requires-python = ">=3.12"
# dependencies = [
#     "trl @ git+https://github.com/huggingface/trl.git",
#     "peft",
#     "transformers>=5.15.0",
#     "datasets",
#     "flash-linear-attention",  # kernels for Qwen3.5's Gated DeltaNet layers
#     "torchvision",  # Qwen3.5 ships a vision processor, loaded and saved with the model
#     "pillow",
#     "huggingface_hub",
# ]
# ///

"""SFT the teacher on the same agent traces as the student, so it scores the student's tokens in the harness's style.

Same data and loss as [`sft_agent_traces/sft.py`](../sft_agent_traces/sft.py): assistant turns only, traces longer
than `--max-length` dropped, 3 epochs. The difference is LoRA (rank 64 on every linear layer), so a 9B teacher trains
on one H200, and a merge at the end: the full model is pushed, so vLLM serves it as a plain model with no adapter.

Nothing here runs untrusted code: the token only pushes the model. The files are still scanned for secrets before the
upload. On one H200, the 500 published traces train for 3 epochs in about 40 minutes:

```sh
hf jobs uv run --flavor h200 --timeout 2h --secrets HF_TOKEN \
    https://raw.githubusercontent.com/huggingface/trl/main/examples/async_distillation_harbor/sft_teacher.py \
    --push-to your-username/Qwen3.5-9B-SmolDataEnvs-SFT-500 --private
```

`--max-rows` trains on the first rows only, for a smaller run.
"""

import argparse
import pathlib
import re

from datasets import load_dataset
from huggingface_hub import HfApi
from peft import LoraConfig
from transformers import AutoTokenizer

from trl import SFTConfig, SFTTrainer
from trl.chat_template_utils import get_training_chat_template


SECRET = re.compile(rb"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|PRIVATE KEY")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--dataset", default="sergiopaniego/smoldataenvs-opencode-traces", help="the student's SFT traces")
    p.add_argument("--dataset-config", default="500", help="config of --dataset, the one the student was trained on")
    p.add_argument("--push-to", required=True, help="Hub model id for the merged teacher")
    p.add_argument("--private", action="store_true", help="push the teacher privately")
    p.add_argument("--max-rows", type=int, default=None, help="train on the first N rows only")
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--grad-accum", type=int, default=8)
    args = p.parse_args()

    dataset = load_dataset(args.dataset, args.dataset_config, split="train").select_columns(["messages", "tools"])
    if args.max_rows:
        dataset = dataset.select(range(min(args.max_rows, len(dataset))))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    template = get_training_chat_template(tokenizer, require_prefix_preservation=False)  # as SFTTrainer loads it

    def n_tokens(row):
        ids = tokenizer.apply_chat_template(
            row["messages"], tools=row["tools"], chat_template=template, tokenize=True, return_dict=False
        )
        return {"n_tokens": len(ids)}

    before = len(dataset)
    dataset = dataset.map(n_tokens).filter(lambda row: row["n_tokens"] <= args.max_length).remove_columns("n_tokens")
    print(f"{len(dataset)}/{before} traces fit in {args.max_length} tokens")

    output_dir = pathlib.Path(args.push_to.split("/")[-1])
    config = SFTConfig(
        output_dir=str(output_dir),
        assistant_only_loss=True,
        max_length=args.max_length,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # below 1, a fraction of the total steps
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )
    peft_config = LoraConfig(r=64, lora_alpha=128, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=args.model, args=config, train_dataset=dataset, peft_config=peft_config)
    trainer.train()

    merged_dir = output_dir / "merged"
    trainer.model.merge_and_unload().save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)  # the original chat template, not the training one
    hits = [
        f.name
        for f in merged_dir.iterdir()
        if f.is_file() and f.suffix != ".safetensors" and SECRET.search(f.read_bytes())
    ]
    if hits:
        raise SystemExit(f"secret-like strings in {hits}, not pushing")

    api = HfApi()
    api.create_repo(args.push_to, private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(merged_dir), repo_id=args.push_to, commit_message="Teacher SFT (LoRA merged)")
    print(f"pushed to https://huggingface.co/{args.push_to}")


if __name__ == "__main__":
    main()
