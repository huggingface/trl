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

"""Evaluate a served model on information aggregation with the harness in `harness/`; one JSON line per team episode.

    python examples/async_grpo_s3_aggregation/evaluate.py --url http://127.0.0.1:8000 --name base

Held-out problems are ids 1,000,000 + i (training draws ids 0..problems-1); the team seed is the episode index, so a
rerun scores the same teams. `--model` is the served model name (a checkpoint served under its own name works too).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

from harness import Chat, Problem, Settings, VLLMSampler, parse_answer, run_team
from harness.task import N_NUMBERS, after_thinking, number_words, valid_answer
from ladder import compare_checkpoints, decompose_pass_margin, estimate, ladder_rows
from transformers import AutoTokenizer


HELD_OUT = 1_000_000


def read_rows(path):
    with path.open() as f:
        rows = [json.loads(line) for line in f]
    indexed = {row["problem"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate problems in {path}")
    return indexed


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--tokenizer", help="defaults to --model")
    ap.add_argument("--name", required=True)
    ap.add_argument("--trainer-state", type=Path, help="trainer_state.json of the served checkpoint")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=192)
    ap.add_argument("--concurrency", type=int, default=64, help="teams in flight")
    ap.add_argument("--work-tokens", type=int, default=8192)
    ap.add_argument("--final-tokens", type=int, default=1024)
    ap.add_argument("--save-tokens", action="store_true", help="keep each agent's tokens and mask")
    ap.add_argument(
        "--independent-per-seat", type=int, default=0, help="independent samples per seat for the RCI ladder"
    )
    ap.add_argument(
        "--vote-draws", type=int, default=2000, help="stratified draws when plurality voting uses sampling"
    )
    ap.add_argument("--compare-to", type=Path, help="previous checkpoint's team evaluation JSONL")
    a = ap.parse_args()
    if not 1 <= a.n <= N_NUMBERS or min(a.episodes, a.concurrency, a.vote_draws, a.final_tokens) < 1:
        ap.error(f"Require 1 <= --n <= {N_NUMBERS} and positive episodes, concurrency, vote draws, and final tokens")
    if min(a.work_tokens, a.independent_per_seat) < 0:
        ap.error("Work tokens and independent samples per seat must be nonnegative")
    checkpoint = {"checkpoint_step": None}
    if a.trainer_state is not None:
        with a.trainer_state.open() as f:
            state = json.load(f)
        checkpoint = {"checkpoint_step": state["global_step"], "rl_train_flops": state["total_flos"]}

    out = Path(a.out or f"runs/{a.name}.jsonl")
    if a.compare_to is not None and a.compare_to.resolve() == out.resolve():
        ap.error("--compare-to must point to a different file from --out")
    previous = read_rows(a.compare_to) if a.compare_to is not None else {}
    out.parent.mkdir(parents=True, exist_ok=True)
    s = Settings(work_tokens=a.work_tokens, final_tokens=a.final_tokens)
    metadata = {"model": a.model, "settings": asdict(s), "independent_per_seat": a.independent_per_seat, **checkpoint}
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer or a.model)
    sampler = VLLMSampler(a.url, a.model, s.temperature)
    chat = Chat(tokenizer, enable_thinking=s.enable_thinking)
    sem = asyncio.Semaphore(a.concurrency)
    done, ok, t0 = 0, 0, time.monotonic()
    inference_tokens, communication_tokens, duration_s = 0, 0, 0.0
    teams, pool = {}, {}

    async def one(i: int, f) -> None:
        nonlocal done, ok, inference_tokens, communication_tokens, duration_s
        async with sem:
            ep = await run_team(sampler, chat, HELD_OUT + i, i, a.n, s)
        row = {**metadata, **ep.summary(with_tokens=a.save_tokens)}
        f.write(json.dumps(row) + "\n")
        f.flush()
        teams[ep.problem.problem] = {
            **metadata,
            **{key: row[key] for key in ("success", "target", "n", "seed", "inference_output_tokens")},
        }
        done, ok = done + 1, ok + ep.success
        inference_tokens += row["inference_tokens"]
        communication_tokens += row["communication_output_tokens"]
        duration_s += row["duration_s"]
        if done % 16 == 0 or done == a.episodes:
            print(f"{done}/{a.episodes} success {ok / done:.1%} ({time.monotonic() - t0:.0f} s)", flush=True)

    try:
        with out.open("w") as f:
            await asyncio.gather(*(one(i, f) for i in range(a.episodes)))
        if a.independent_per_seat:
            independent_chat = Chat(tokenizer, tools=[], enable_thinking=s.enable_thinking)

            async def independent(problem, seat, draw, prompt):
                seed = random.Random(f"{problem}/{seat}/{draw}").getrandbits(63)
                async with sem:
                    ids, _, finish, generated = await sampler.generate(prompt, s.allowance, seed=seed)
                answer = parse_answer(after_thinking(independent_chat.decode(ids)))
                return {
                    "seed": seed,
                    "answer": answer if valid_answer(answer, a.n) else None,
                    "parsed_answer": answer,
                    "completion_tokens": generated,
                    "finish_reason": finish,
                }

            async def collect_pool(problem, row, f):
                task = Problem.make(problem, row["seed"], a.n)
                prompts = [
                    independent_chat.prompt(
                        [
                            {
                                "role": "user",
                                "content": (
                                    f"Each of {a.n} agents was assigned one private number. You are {name} and have no "
                                    f"communication tools. Your private number is {number_words(number)}. Predict the full "
                                    f"list of {a.n} assigned numbers in ascending order, retaining duplicates. Reply with "
                                    f"#### followed by a JSON array of {a.n} integers."
                                ),
                            }
                        ]
                    )
                    for name, number in zip(task.names, task.numbers, strict=True)
                ]
                samples = await asyncio.gather(
                    *(
                        independent(problem, seat, draw, prompt)
                        for seat, prompt in enumerate(prompts)
                        for draw in range(a.independent_per_seat)
                    )
                )
                seats = [
                    samples[start : start + a.independent_per_seat]
                    for start in range(0, len(samples), a.independent_per_seat)
                ]
                pool[problem] = {
                    **metadata,
                    "problem": problem,
                    "seed": row["seed"],
                    "target": row["target"],
                    "seats": seats,
                }
                f.write(json.dumps(pool[problem]) + "\n")
                f.flush()

            print(f"Sampling {len(teams) * a.n * a.independent_per_seat:,} independent attempts", flush=True)
            with out.with_suffix(".independent.jsonl").open("w") as f:
                await asyncio.gather(*(collect_pool(problem, row, f) for problem, row in teams.items()))
    finally:
        await sampler.aclose()
    p = ok / a.episodes
    print(
        f"{a.name}: N={a.n} success {p:.1%} (SE {math.sqrt(p * (1 - p) / a.episodes):.1%}, {ok}/{a.episodes}) -> {out}"
    )
    print(
        f"{inference_tokens / done:,.0f} inference tokens/episode, "
        f"{communication_tokens * 3600 / duration_s:,.0f} communication output tokens/episode-hour"
    )
    if pool or previous:
        ladder, accounting = ladder_rows(teams, pool, a.vote_draws) if pool else ({}, {})
        summary = {**metadata, "team_success": p, "vote_draws": a.vote_draws, "ladder_accounting": accounting}
        if ladder:
            summary["ladder"] = {
                key: estimate(row[key] for row in ladder.values()) for key in next(iter(ladder.values()))
            }
        if previous:
            prior_pool = (
                read_rows(a.compare_to.with_suffix(".independent.jsonl"))
                if any(row.get("independent_per_seat") for row in previous.values())
                else {}
            )
            prior_ladder, prior_accounting = (
                ladder_rows(previous, prior_pool, a.vote_draws) if prior_pool else ({}, {})
            )
            summary["checkpoint_change"] = compare_checkpoints(teams, previous, ladder, prior_ladder)
            if prior_pool:
                summary["pass_margin_decomposition"] = decompose_pass_margin(
                    teams, previous, prior_pool, prior_accounting["independent_completion_tokens_per_attempt"]
                )
        summary_path = out.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"RCI evaluation summary -> {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())
