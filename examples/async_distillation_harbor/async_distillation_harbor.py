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
#     "trl[vllm,kernels] @ git+https://github.com/huggingface/trl.git",
#     "trackio",
#     "datasets",
#     "openenv==1.2.0",
# ]
# ///

"""On-policy distillation of a coding agent on Harbor tasks, served through OpenEnv.

An off-the-shelf agent (OpenCode by default) solves each Harbor task in a sandbox, sampling from the student's vLLM
through the OpenEnv server's capture proxy. A teacher served by its own vLLM scores every token the student wrote,
with the tool results as context, and the student is trained to match it:

    the agent solves a Harbor task in a sandbox
      -> every model call goes through the capture proxy to the student's vLLM
      -> the proxy records the exact token ids and loss mask of each call
      -> the teacher scores the whole episode in one call
      -> the student is trained on the divergence and its new weights are synced back into the same vLLM

Any harness the Harbor server installs works (`--harness opencode`, `claude-code`, `codex`, `mini-swe-agent`, ...).
Each domain is one Harbor server and dataset with its own teacher. Repeat `--domain`, `--server`, `--split` and
`--teacher-url` once per domain, in the same order: every row gets its domain as `environment`, which selects its
session factory, and as `teacher_id`, which selects its teacher (MOPD). With one domain, it is plain on-policy
distillation of the agent.

Requirements:
  - A running OpenEnv Harbor server, which owns the dataset and the sandbox templates:
        MAX_CONCURRENT_ENVS=17 openenv harbor serve --dataset <hf-dataset> --port 8200 --capture-port 8300 --expose gradio
  - The student's vLLM server (below) reachable at `--vllm-url`, and the teacher's at `--teacher-url`.
  - `harbor_env`, which the `openenv` wheel does not package. Check out OpenEnv at the installed version and put its
    `envs` folder on `PYTHONPATH`:
        git clone --depth 1 --branch v1.2.0 https://github.com/openenv/OpenEnv.git OpenEnv
        export PYTHONPATH="$PWD/OpenEnv/envs${PYTHONPATH:+:$PYTHONPATH}"

Run (2 GPUs: both vLLM servers on one, the trainer on the other):

```sh
# Terminal 1: the student, with token capture and weight updates.
CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3.5-2B --gpu-memory-utilization 0.42 \
    --host 0.0.0.0 --port 8000 --max-model-len 131072 \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --logprobs-mode processed_logprobs \
    --return-tokens-as-token-ids \
    --weight-transfer-config '{"backend":"nccl"}'

# Terminal 2: the teacher, static. It needs room for one token past the student's longest sequence.
CUDA_VISIBLE_DEVICES=0 vllm serve <teacher> --tokenizer Qwen/Qwen3.5-2B --gpu-memory-utilization 0.42 \
    --host 0.0.0.0 --port 8001 --max-model-len 132096 \
    --logprobs-mode processed_logprobs \
    --language-model-only

# Terminal 3: train.
CUDA_VISIBLE_DEVICES=1 python examples/async_distillation_harbor/async_distillation_harbor.py \
    --server http://localhost:8200 \
    --vllm-url http://localhost:8000 \
    --teacher-url http://localhost:8001 \
    --model Qwen/Qwen3.5-2B \
    --split <hf-dataset> \
    --max-steps 20

# Two domains, each with its own Harbor server and teacher:
#     --domain data --server http://localhost:8200 --split <data-dataset> --teacher-url http://localhost:8001 \
#     --domain cyber --server http://localhost:8201 --split <cyber-dataset> --teacher-url http://localhost:8002
```
"""

from __future__ import annotations

import argparse
import os
import pathlib
import uuid
from functools import partial

from datasets import Dataset
from harbor_env.harness import HarborSessionFactory
from transformers import AutoTokenizer

from trl.experimental.async_distillation import AsyncDistillationConfig
from trl.experimental.async_distillation.openenv_harness import HarnessAsyncDistillationTrainer


def task_indices(spec: str) -> list[int] | None:
    """Read comma-separated task indices, directly or from `@path`."""
    spec = (spec or "").strip()
    if not spec:
        return None
    if spec.startswith("@"):
        spec = pathlib.Path(spec[1:]).read_text(encoding="utf-8")
    return [int(x) for x in spec.replace("\n", ",").split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # One value per domain, in the same order
    p.add_argument("--domain", action="append", help="the domain's name, its `environment` and `teacher_id`")
    p.add_argument("--server", action="append", required=True, help="a running `openenv harbor serve`")
    p.add_argument("--split", action="append", required=True, help="the Harbor dataset the server was started with")
    p.add_argument("--teacher-url", action="append", required=True, help="the vLLM of the domain's teacher")
    p.add_argument("--vllm-url", required=True, help="the student's vLLM, which the agent samples from")
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--harness", default="opencode", help="any harness the server reports")
    p.add_argument("--sandbox", default="hf-sandbox")
    p.add_argument("--reward-key", default="", help="the verifier's reward key, logged only")
    p.add_argument("--n-tasks", type=int, default=None)
    p.add_argument(
        "--task-indices",
        default=os.environ.get("TASK_INDICES", ""),
        help="comma-separated indices, or @path to a file of them (or the TASK_INDICES env var, for long lists)",
    )
    p.add_argument("--max-concurrent-rollouts", type=int, default=16)
    # Sandbox setup has its own timeouts, this one bounds the agent run.
    p.add_argument("--agent-timeout", type=float, default=600.0)
    p.add_argument("--agent-step-limit", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--learning-rate", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=0, help="seed of the task order and of training")
    # A step packs rollouts into rows of up to `token_budget` tokens (the student's max_model_len by default), and agent
    # rollouts are long, so one row holds only a few of them. Accumulating several rows per step averages more rollouts.
    p.add_argument("--gradient-accumulation-steps", type=int, default=1)
    # 1.0 is the reverse KL, the default of `DistillationTrainer`. `AsyncDistillationConfig` defaults to 0.0 (forward KL),
    # which pulls the student toward every likely teacher token, e.g., another tool call where the student would stop.
    p.add_argument("--beta", type=float, default=1.0, help="0.0 forward KL, 1.0 reverse KL")
    p.add_argument("--push-to", default=None, help="a private Hub repo for the checkpoints")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--project", default="async-distillation-harbor")
    p.add_argument("--run-name", default=None)
    args = p.parse_args()
    args.domain = args.domain or ["default"]
    if not len(args.domain) == len(args.server) == len(args.split) == len(args.teacher_url):
        p.error("pass --domain, --server, --split and --teacher-url once per domain")
    return args


def main() -> None:
    args = parse_args()
    stamp = os.environ.get("HF_JOB_ID") or os.environ.get("JOB_ID") or "local"
    run_name = args.run_name or f"{args.model.split('/')[-1]}-{args.harness}-distill-{stamp}-{uuid.uuid4().hex[:8]}"
    output_dir = args.output_dir or f"runs/async_distillation_harbor/{run_name}"

    factories = {}
    rows = []
    for domain, server, split in zip(args.domain, args.server, args.split, strict=True):
        factories[domain] = partial(
            HarborSessionFactory,
            server,
            split=split,
            harness=args.harness,
            sandbox=args.sandbox,
            llm_url=args.vllm_url,
            model=args.model,
            agent_timeout_sec=args.agent_timeout,
            agent_step_limit=args.agent_step_limit,
            reward_key=args.reward_key,
            num_tasks=args.n_tasks,
            indices=task_indices(args.task_indices),
        )
        metadata_factory = factories[domain]()
        try:
            domain_rows = metadata_factory.prompt_rows()
        finally:
            # The pinned OpenEnv factory has no public close method.
            if metadata_factory._env is not None:
                metadata_factory._env.close()
        rows += [{**row, "environment": domain, "teacher_id": domain} for row in domain_rows]
        print(f"{len(domain_rows)} {domain} tasks from {split}", flush=True)
    dataset = Dataset.from_list(rows).shuffle(seed=args.seed)

    config = AsyncDistillationConfig(
        output_dir=output_dir,
        run_name=run_name,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        beta=args.beta,
        vllm_server_base_url=args.vllm_url,
        teacher_server_urls=dict(zip(args.domain, args.teacher_url, strict=True)),
        max_concurrent_rollouts=args.max_concurrent_rollouts,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_only_model=True,  # no optimizer states: they triple the size of every pushed checkpoint
        push_to_hub=args.push_to is not None,
        hub_model_id=args.push_to,
        hub_private_repo=True,
        hub_strategy="all_checkpoints",
        report_to="trackio",
        # The checkpoints go to a private repo, and the Trackio callback would then try to publish a private static
        # Space at every push, which Trackio refuses (static Spaces are public). The metrics stay in the run logs.
        trackio_static_space_id=False,
        project=args.project,
        logging_steps=1,
        seed=args.seed,
    )
    trainer = HarnessAsyncDistillationTrainer(
        model=args.model,
        harness_session_factory=factories,
        train_dataset=dataset,
        args=config,
        processing_class=AutoTokenizer.from_pretrained(args.model),
    )
    trainer.train()
    trainer.save_model()


if __name__ == "__main__":
    main()
