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


"""
Team RL with rollouts from a Rust engine: TRL's AsyncGRPOTrainer trains, and `rollout_engine.Engine` runs each team
(vLLM calls, sandboxes, the board, grading) inside the trainer's rollout loop.

    accelerate launch --config_file ../fsdp_configs/fsdp2.json --num_processes 4 rust_rollout.py --config config.yaml

The engine is TRL's rollout loop through public hooks only: `setup` builds the engine, `close` stops it, and
`generate_one` awaits one team and returns it as one `Rollout`: one `TurnRecord` per member (its first prompt, then
everything after it, tool results masked) and the team's grade as `Rollout.reward`. The rest is TRL's own
`AsyncRolloutLoop` (admission, KV cap, token allowance, grouping, rewards, advantages, buffer puts, heartbeat, metrics).
TRL turns the members into one training row each (each member after the first is a fork), and every row of the team
gets the team's advantage.

The dataset's prompts are task names (`[{"role": "user", "content": <task>}]`), each a directory
`<tasks_dir>/tasks/<task>`. See README.md for vLLM, the sandbox image and the Docker daemon.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq
from accelerate import PartialState
from datasets import Dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig
from rollout_engine import Engine
from transformers.utils import cached_file

from trl import AsyncGRPOConfig, AsyncGRPOTrainer, TrlParser
from trl.trainer.async_grpo_trainer import AsyncRolloutLoop, Rollout, TurnRecord


@dataclass
class RustTeamsConfig(AsyncGRPOConfig):
    """AsyncGRPOConfig plus the engine, the team program, the sandboxes, and the tasks."""

    # Policy
    model_name_or_path: str | None = field(default=None, metadata={"help": "Policy checkpoint the trainer loads."})
    model_revision: str = field(default="main", metadata={"help": "Revision of model_name_or_path."})

    # Data
    tasks_dir: str | None = field(
        default=None,
        metadata={"help": "Directory holding tasks/<name>/; train.py downloads dataset_name there when unset."},
    )
    dataset_name: str | None = field(
        default=None,
        metadata={"help": "Hub dataset repo laid out as tasks/<name>/, downloaded when tasks_dir is unset."},
    )
    dataset_revision: str | None = field(default=None, metadata={"help": "Revision of dataset_name."})
    task_manifest: str | None = field(
        default=None,
        metadata={
            "help": "JSON file in tasks_dir whose `tasks` lists task names; all of tasks_dir/tasks/ when unset."
        },
    )
    num_tasks: int | None = field(default=None, metadata={"help": "Use only the first N tasks."})

    # Engine
    engine_model: str | None = field(
        default=None, metadata={"help": "Model name vLLM serves; defaults to model_name_or_path."}
    )
    engine_tokenizer: str | None = field(
        default=None,
        metadata={"help": "tokenizer.json of the served model; defaults to engine_model's, local or from the Hub."},
    )
    engine_assets: str = field(
        default=str(Path(__file__).resolve().parent / "assets"),
        metadata={"help": "team.md and Legion's per-agent texts."},
    )
    engine_threads: int = field(default=4, metadata={"help": "Tokio worker threads of the engine."})
    pin_engines: int = field(default=0, metadata={"help": "vLLM data-parallel engines to pin members to (0: no pin)."})

    # Team program
    team_agents: int = field(default=4, metadata={"help": "Members per team."})
    team_rounds: int = field(
        default=4, metadata={"help": "Program rounds: the first run, rounds-1 share rounds, then the final round."}
    )
    team_max_turns: int = field(default=30, metadata={"help": "Model calls per member per round."})
    team_max_tokens: int = field(default=12288, metadata={"help": "max_tokens of one model call."})
    team_context: int = field(
        default=32768, metadata={"help": "Context of a member's session, in tokens; a full context ends its round."}
    )
    team_wall_s: float = field(
        default=3300.0, metadata={"help": "Wall time of one member's round, in seconds; running out ends that round."}
    )
    team_deadline_s: float = field(
        default=3600.0, metadata={"help": "Deadline over all of a team's rounds, in seconds."}
    )
    team_bash_timeout: int = field(
        default=30, metadata={"help": "Cap on a bash tool call's timeout, and its default, in seconds."}
    )
    team_thinking: bool = field(default=False, metadata={"help": "Qwen3.5 thinking mode."})

    # Sandboxes
    docker_host: str | None = field(
        default=None, metadata={"help": "Docker Engine socket (unix://...); defaults to $DOCKER_HOST."}
    )
    sandbox_image: str = field(
        default="rust-rollout-sandbox", metadata={"help": "Sandbox image, with rr-agent at /opt/rr/rr-agent."}
    )
    exec_agent_dir: str | None = field(
        default=None, metadata={"help": "Host dir for the per-sandbox rr-agent sockets (required)."}
    )

    # LoRA
    lora_r: int = field(
        default=0, metadata={"help": "LoRA rank on the language model's linear layers (0: full fine-tuning)."}
    )
    lora_alpha: int = field(default=0, metadata={"help": "LoRA alpha."})


class RustTeamLoop(AsyncRolloutLoop):
    async def setup(self):
        config = self.config
        model = config.engine_model or config.model_name_or_path
        self.engine = Engine(
            {
                "vllm_url": config.vllm_server_base_url,
                "model": model,
                "tokenizer": config.engine_tokenizer or cached_file(model, "tokenizer.json"),
                "assets": config.engine_assets,
                "tasks_root": config.tasks_dir,
                "agents": config.team_agents,
                "rounds": config.team_rounds,
                "max_turns": config.team_max_turns,
                "max_tokens": config.team_max_tokens,
                "context": config.team_context,
                "thinking": config.team_thinking,
                "pin_engines": config.pin_engines,
                "deadline_s": config.team_deadline_s,
                "wall_s": config.team_wall_s,
                "bash_timeout": config.team_bash_timeout,
                "docker_host": config.docker_host or os.environ["DOCKER_HOST"],
                "image": config.sandbox_image,
                "exec_agent_dir": config.exec_agent_dir,
                "threads": config.engine_threads,
                "num_sampler_logprobs": self.num_sampler_logprobs,  # 0 unless score centering
                "log_completions": config.log_completions,
            }
        )
        self.members_dir = os.path.join(self.config.output_dir, "completions", "members")
        os.makedirs(self.members_dir, exist_ok=True)

    async def close(self):
        self.engine.stop()

    async def generate_one(self, prompt, tools, group_id=0):
        task = prompt[-1]["content"]
        team = await self.engine.run_team(task, self.model_version)
        turns = [self._member_turn(m) for m in team["members"]]
        if self.config.log_completions:
            self._log_members(task, group_id, team)
        return Rollout(
            completion=[{"role": "assistant", "content": f"group {group_id}, {len(turns)} members"}],
            completion_ids=[
                token
                for turn in turns
                for token, sampled in zip(turn.output_ids, turn.output_mask, strict=False)
                if sampled
            ],
            turns=turns,
            tool_call_count=team["tool_calls"],
            tool_failure_count=team["tool_failures"],
            reward=team["reward"],
        )

    def _member_turn(self, member):
        prompt_len = member["prompt_len"]
        mask = member["completion_mask"][prompt_len:].tolist()
        sampler_logprobs = None
        if self.num_sampler_logprobs:
            sampler_logprobs = [
                {token: logprob for token, logprob in zip(top_ids, top_logprobs, strict=False) if token >= 0}
                if sampled
                else {}
                for top_ids, top_logprobs, sampled in zip(
                    member["sampler_ids"][prompt_len:].tolist(),
                    member["sampler_log_probs"][prompt_len:].tolist(),
                    mask,
                    strict=False,
                )
            ]
        ids = member["input_ids"]
        return TurnRecord(
            ids[:prompt_len].tolist(),
            ids[prompt_len:].tolist(),
            member["old_log_probs"][prompt_len:].tolist(),
            mask,
            output_sampler_logprobs=sampler_logprobs,
        )

    def _log_members(self, task, group_id, team):
        rows = [
            {
                "group_id": group_id,
                "task": task,
                "ok": team["ok"],
                "reward": team["reward"],
                "member": index,
                "messages": member["messages"],
            }
            for index, member in enumerate(team["members"])
        ]
        if rows:
            table = Dataset.from_list(rows, on_mixed_types="use_json").data.table
            pq.write_table(table, os.path.join(self.members_dir, f"{group_id:06d}-{id(team):x}.parquet"))


class RustTeamsTrainer(AsyncGRPOTrainer):
    """AsyncGRPOTrainer with teams from the Rust engine. `args`: a `RustTeamsConfig` with `tasks_dir` and `exec_agent_dir` set."""

    loop_cls = RustTeamLoop


def lora_config(config):
    if not config.lora_r:
        return None
    # Attention, gated-delta-net and MLP projections of the language model; not the vision tower, embeddings or head
    targets = (
        "q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj|gate_proj|up_proj|down_proj"
    )
    return LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=rf".*language_model\.layers\.\d+\..*\.({targets})",
    )


def main(config):
    # The engine's request body has these values built in (vllm.rs)
    assert (config.temperature, config.top_p, config.top_k) == (1.0, 1.0, 0), (
        "the engine samples at T=1, top_p=1, top_k=0"
    )
    config.model_init_kwargs = {**(config.model_init_kwargs or {}), "revision": config.model_revision}

    # Only the main process runs the rollout loop, but every process builds the dataset, so the main one downloads
    # first and the others then find the files.
    if config.tasks_dir is None:
        with PartialState().main_process_first():
            config.tasks_dir = snapshot_download(
                repo_id=config.dataset_name,
                revision=config.dataset_revision,
                repo_type="dataset",
                local_dir=os.path.join(config.output_dir, "tasks"),
                allow_patterns=["tasks/*"],
            )
    if config.task_manifest:
        names = json.loads(Path(config.tasks_dir, config.task_manifest).read_text())["tasks"]
    else:
        names = sorted(os.listdir(os.path.join(config.tasks_dir, "tasks")))
    names = names[: config.num_tasks]
    # One row per task: the prompt is the task's name, which `generate_one` hands to the engine
    dataset = Dataset.from_dict({"prompt": [[{"role": "user", "content": name}] for name in names]})

    trainer = RustTeamsTrainer(
        model=config.model_name_or_path,
        args=config,
        train_dataset=dataset,
        peft_config=lora_config(config),
    )
    trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)


if __name__ == "__main__":
    parser = TrlParser((RustTeamsConfig,))
    (config,) = parser.parse_args_and_config()
    main(config)
