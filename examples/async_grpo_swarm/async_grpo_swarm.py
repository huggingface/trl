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

import asyncio
import gc
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import token_turns
from huggingface_hub import hf_hub_download, snapshot_download
from openenv.harbor.swarm.session import TeamSession, TeamSessionFactory

from trl import AsyncGRPOConfig, TrlParser
from trl.experimental.async_grpo.openenv_harness import HarnessAsyncGRPOTrainer


@dataclass
class TeamScriptArguments:
    model_name_or_path: str = "Qwen/Qwen3.5-9B"
    model_revision: str = "main"
    dataset_name: str = field(
        default="HuggingFaceSwarms/aops-math-rl-tasks", metadata={"help": "Hub dataset of Harbor task directories."}
    )
    dataset_revision: str = "e85291774427451e99f35422c90efa9ef77662a9"
    task_manifest: str = field(
        default="tasks/manifest.json",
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
    sandbox_compose: list[str] = field(
        default_factory=list,
        metadata={"help": "Docker Compose files merged into every task sandbox's (Harbor's `extra_docker_compose`)."},
    )


TRAINER = None


def set_trainer(trainer):
    global TRAINER
    TRAINER = trainer


def run_team(session):
    f = session._f
    result = asyncio.run(
        token_turns.run_team(
            session._task_dir,
            trainer=TRAINER,
            team=f.team,
            overrides=f.overrides,
            sandbox=f.sandbox,
            llm_url=f.llm_url,
            model=f.model,
            api_key=f.api_key,
            capture=f.capture(),
            sampling=f.sampling,
            trials_dir=f.trials_dir,
            environment_kwargs=f.environment_kwargs,
            team_id=session._episode_id,
        )
    )
    f.log(result)
    return result


class ProcessTeamSession(TeamSession):
    def wait_for_completion(self, timeout_s=None):
        self.result = self._f.processes.submit(run_team, self).result()
        return 0 if self.result.ok else 1


class ProcessTeamSessionFactory(TeamSessionFactory):
    """Team sessions that each run in their own process, so teams don't share one process's Python."""

    processes = None

    def start(self, trainer, processes):
        """Start the team processes, each with what its agents sample with (see `token_turns.run_team`)."""
        self.processes = ProcessPoolExecutor(
            processes, mp_context=multiprocessing.get_context("spawn"), initializer=set_trainer, initargs=(trainer,)
        )

    def create(self, task, seed=None, episode_id=None):
        session = super().create(task, seed, episode_id)
        return ProcessTeamSession(self, session._task_dir, session._instruction, episode_id)

    def __getstate__(self):
        return {**super().__getstate__(), "processes": None}


class SwarmRolloutLoop(HarnessAsyncGRPOTrainer.loop_cls):
    """The harness's rollout loop, with its teams' processes started with what the trainer samples with."""

    async def setup(self):
        trainer = {
            "config": self.config,
            "tokenizer": self.tokenizer,
            "eos_token_ids": self.eos_token_ids,
            "model_version": self._model_version_value,
        }
        self._factory.start(trainer, self.config.max_concurrent_rollouts)
        gc.freeze()

    async def close(self):
        self._factory.processes.shutdown(wait=False)


class SwarmTrainer(HarnessAsyncGRPOTrainer):
    loop_cls = SwarmRolloutLoop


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
    return [Path(root) / "tasks" / name for name in names]


def main(script_args, training_args):
    model_init_kwargs = training_args.model_init_kwargs or {}
    model_init_kwargs.setdefault("revision", script_args.model_revision)
    training_args.model_init_kwargs = model_init_kwargs
    tasks = task_dirs(script_args, training_args.output_dir)
    factory = partial(
        ProcessTeamSessionFactory,
        tasks=tasks,
        team=script_args.team,
        overrides=script_args.team_overrides,
        environment_kwargs={"extra_docker_compose": [str(Path(f).resolve()) for f in script_args.sandbox_compose]}
        if script_args.sandbox_compose
        else None,
        llm_url=f"{training_args.vllm_server_base_url}/v1",
        model=script_args.model_name_or_path,
        trials_dir=os.path.join(training_args.output_dir, "trials"),
        log_path=os.path.join(training_args.output_dir, "teams.jsonl"),
    )
    trainer = SwarmTrainer(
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
