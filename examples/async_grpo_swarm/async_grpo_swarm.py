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
Train teams of agents that share a message board on Harbor tasks, with OpenEnv's `openenv.harbor.swarm` and Legion's
board. See README.md for the setup. From this directory, start a vLLM server with a tool-call parser, then:

accelerate launch --config_file ../../trl/accelerate_configs/fsdp2.yaml async_grpo_swarm.py --config config.yaml
"""

import json
import os
import re
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import cache_salt  # noqa: F401
import pin_engines  # noqa: F401
import pyarrow.parquet as pq
import retry_transport  # noqa: F401
import token_turns  # noqa: F401
from datasets import Dataset
from huggingface_hub import hf_hub_download, snapshot_download
from openenv.harbor.swarm.session import TeamSessionFactory

from trl import AsyncGRPOConfig, TrlParser
from trl.experimental.async_grpo.openenv_harness import HarnessAsyncGRPOTrainer


@dataclass
class TeamScriptArguments:
    model_name_or_path: str = "Qwen/Qwen3-0.6B"
    model_revision: str = "main"
    dataset_name: str = field(
        default="HuggingFaceSwarms/aops-math-sft-tasks", metadata={"help": "Hub dataset of Harbor task directories."}
    )
    dataset_revision: str = "ff014373964be6987dad34c087bd741945767e57"
    task_manifest: str = field(
        default="tasks/manifest_numeric_1k.json",
        metadata={
            "help": "JSON file, local or in the dataset, whose `tasks` lists task directories in the dataset's `tasks/`."
        },
    )
    num_tasks: int | None = None
    task_names: list[str] = field(
        default_factory=list,
        metadata={"help": "Task directories in the dataset's `tasks/` to train on, instead of the manifest's tasks."},
    )
    tasks_dir: str | None = field(
        default=None, metadata={"help": "Local directory of Harbor tasks, used instead of the Hub dataset."}
    )
    team: str = field(
        default="copies",
        metadata={
            "help": "Team: an `openenv.harbor.swarm` preset, a YAML file (Legion's team.yaml too) or module:attr."
        },
    )
    team_overrides: list[str] = field(
        default_factory=list, metadata={"help": "Team overrides, as `key=value` (for example `roles.agent.count=2`)."}
    )
    sandbox: str = field(default="docker", metadata={"help": "Harbor environment type of the task sandboxes."})
    sandbox_compose: list[str] = field(
        default_factory=list,
        metadata={"help": "Docker Compose files merged into every task sandbox's (Harbor's `extra_docker_compose`)."},
    )
    task_image: str | None = field(
        default=None,
        metadata={
            "help": "Image the task sandboxes run instead of their own (hf-sandbox runs unprivileged and needs "
            "one with a writable /app and /tests)."
        },
    )
    sandbox_kwargs: list[str] = field(
        default_factory=list,
        metadata={
            "help": "Options of the sandboxes' Harbor environment, as `key=value` (`job_timeout=1h` for hf-sandbox)."
        },
    )


class LoggingTeamSessionFactory(TeamSessionFactory):
    """
    [`TeamSessionFactory`] that, given `members_dir`, also writes every member's whole sessions, one row per
    session, to `members_dir/<team_id>.parquet`. The trainer's completions hold only the team's last model call.
    """

    def __init__(self, *, members_dir=None, **kwargs):
        super().__init__(**kwargs)
        self.members_dir = members_dir

    def log(self, r):
        super().log(r)
        if self.members_dir is None:
            return
        # The capture keeps each turn's context as its own conversation: keep those no longer one extends
        sessions = [
            (m, c)
            for m in r.members
            for c in m.conversations
            if not any(
                len(o.messages) > len(c.messages) and o.messages[: len(c.messages)] == c.messages
                for o in m.conversations
            )
        ]
        rows = [
            {
                "team_id": r.team_id,
                "task": r.task_id,
                "ok": r.ok,
                "reward": r.reward,
                "member": m.name,
                "role": m.role,
                "credit": m.credit,
                "conversation": c.root_id,
                "conversation_role": c.role,
                "messages": c.messages,
            }
            for m, c in sessions
        ]
        if rows:
            pq.write_table(
                Dataset.from_list(rows, on_mixed_types="use_json").data.table,
                os.path.join(self.members_dir, f"{r.team_id}.parquet"),
            )


def task_dirs(script_args, output_dir):
    if script_args.tasks_dir is not None:
        return script_args.tasks_dir
    kwargs = dict(repo_id=script_args.dataset_name, revision=script_args.dataset_revision, repo_type="dataset")
    names = script_args.task_names
    if not names:
        manifest = Path(script_args.task_manifest)
        if not manifest.is_file():
            manifest = Path(hf_hub_download(filename=script_args.task_manifest, **kwargs))
        names = json.loads(manifest.read_text())["tasks"][: script_args.num_tasks]
    # Harbor copies the task files into the sandbox, where Hub cache symlinks would break.
    root = snapshot_download(
        local_dir=os.path.join(output_dir, "tasks"), allow_patterns=[f"tasks/{name}/*" for name in names], **kwargs
    )
    tasks = [Path(root) / "tasks" / name for name in names]
    for task in tasks:
        config = task / "task.toml"
        text = config.read_text()
        if script_args.task_image:
            text = re.sub(r"(?m)^docker_image = .*$", f'docker_image = "{script_args.task_image}"', text)
        if script_args.sandbox == "hf-sandbox":
            # An HF Sandbox cannot change its network policy after it starts, so every phase gets setup's (public)
            text = re.sub(r'(?m)^network_mode = "allowlist"$', 'network_mode = "public"', text)
        config.write_text(text)
    return tasks


def main(script_args, training_args):
    model_init_kwargs = training_args.model_init_kwargs or {}
    model_init_kwargs.setdefault("revision", script_args.model_revision)
    training_args.model_init_kwargs = model_init_kwargs
    tasks = task_dirs(script_args, training_args.output_dir)
    # With log_completions, every member's sessions go next to the completions, and to the same Hub dataset
    members_dir = None
    if training_args.log_completions:
        members_dir = os.path.join(training_args.output_dir, "completions", "members")
        os.makedirs(members_dir, exist_ok=True)
    environment_kwargs = dict(option.split("=", 1) for option in script_args.sandbox_kwargs)
    if script_args.sandbox_compose:
        environment_kwargs["extra_docker_compose"] = [str(Path(f).resolve()) for f in script_args.sandbox_compose]
    factory = partial(
        LoggingTeamSessionFactory,
        members_dir=members_dir,
        tasks=tasks,
        team=script_args.team,
        overrides=script_args.team_overrides,
        environment_kwargs=environment_kwargs or None,
        llm_url=f"{training_args.vllm_server_base_url}/v1",
        model=script_args.model_name_or_path,
        sandbox=script_args.sandbox,
        trials_dir=os.path.join(training_args.output_dir, "trials"),
        log_path=os.path.join(training_args.output_dir, "teams.jsonl"),
    )
    trainer = HarnessAsyncGRPOTrainer(
        model=script_args.model_name_or_path,
        harness_session_factory=factory,
        train_dataset=TeamSessionFactory.dataset(tasks),
        args=training_args,
    )
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)


if __name__ == "__main__":
    # Not `ModelConfig`: its `dtype` clashes with `AsyncGRPOConfig.dtype` in the parser.
    parser = TrlParser((TeamScriptArguments, AsyncGRPOConfig))
    script_args, training_args = parser.parse_args_and_config()
    main(script_args, training_args)
