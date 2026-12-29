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
#     "trl[vllm,peft,kernels]",
#     "flash-linear-attention",
#     "trackio",
# ]
# ///

"""Self-play on two-player games with `AsyncGRPOTrainer`: one policy plays both seats and learns from both.

`generate_one` plays one game and returns one rollout per seat, each with the turns that seat sampled and its own
reward, so the two players of a zero-sum game are pushed in opposite directions by the same episode. Each seat keeps
its own chat (the rules, then one message per turn), appended token by token, so a seat's whole game is one training
row. A seat may reason before it moves: its move is the last `[...]` of its reply.

The dataset rows set what is fixed within a group: in Kuhn poker the deal, so the `num_generations` hands of a group
differ only in the players' decisions. `compute_advantages` standardizes each seat's rewards against the same seat in
the other games of the group, so a seat isn't credited for its card or for moving first.

Usage, on two GPUs (vLLM on one, the trainer on the other), from the repository root:

```sh
CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3.5-4B --port 8000 \
    --max-model-len 16384 --enable-prefix-caching --logprobs-mode processed_logprobs \
    --weight-transfer-config '{"backend": "nccl"}'

CUDA_VISIBLE_DEVICES=1 python examples/async_grpo_self_play/async_grpo_self_play.py --game kuhn_poker
```

To train a LoRA adapter (`--lora-r`), start the server so that each weight sync publishes only the adapter, and with
room for the adapter versions requests may still name (`--max-loras` at least `max_staleness` (4 by default) + 2):

```sh
CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 vllm serve Qwen/Qwen3.5-4B \
    --port 8000 --max-model-len 16384 --enable-prefix-caching --logprobs-mode processed_logprobs \
    --weight-transfer-config '{"backend": "nccl"}' --enable-lora --max-lora-rank 32 --max-loras 8

CUDA_VISIBLE_DEVICES=1 python examples/async_grpo_self_play/async_grpo_self_play.py --game kuhn_poker --lora-r 32 \
    --lr 1e-5
```
"""

import argparse
import asyncio
import os
import random
from dataclasses import dataclass, field

import numpy as np
from datasets import Dataset
from games import (
    GAMES,
    INFOSETS,
    KuhnPoker,
    best_response,
    best_response_action,
    infoset_messages,
    parse_move,
    play_game,
)
from peft import LoraConfig

from trl import AsyncGRPOConfig, AsyncGRPOTrainer
from trl.trainer.async_grpo_trainer import AsyncRolloutLoop, Rollout, TurnRecord


@dataclass
class SelfPlayConfig(AsyncGRPOConfig):
    game: str = field(default="kuhn_poker", metadata={"help": f"one of {sorted(GAMES)}"})
    exploiter_frac: float = field(
        default=0.0,
        metadata={
            "help": "Kuhn poker: share of groups played against an exploiter, the best response to the policy's "
            "current strategy, so the policy is pushed where it is exploitable"
        },
    )
    exploiter_steps: int = field(default=5, metadata={"help": "steps between two measures of the policy's strategy"})
    exploiter_samples: int = field(default=16, metadata={"help": "replies sampled per information set to measure it"})


class SelfPlayRolloutLoop(AsyncRolloutLoop):
    async def setup(self) -> None:
        self._calls: dict[int, int] = {}  # per group, how many `generate_one` calls have started
        self._games: dict[tuple[int, int], asyncio.Future] = {}  # (group, game) -> the game, shared by its two calls
        self._group_exploiters: dict[int, dict | None] = {}  # per group, its exploiter (None for self-play)
        self._exploiter: dict[int, dict] | None = None  # per seat, the best response to the policy's measured strategy
        self._exploiter_version = -1  # policy version the exploiter was computed against
        self._first_exploiter = asyncio.Event()  # set once the first exploiter is ready

    async def _update_exploiter(self) -> None:
        """Every `exploiter_steps` versions, measure the policy's strategy (its probability of betting or calling at
        each of Kuhn poker's 12 information sets, from `exploiter_samples` replies) and replace the exploiter by its
        best response. Games keep using the previous exploiter while this runs."""
        version = self.model_version
        if self._exploiter_version >= 0 and version - self._exploiter_version < self.config.exploiter_steps:
            return
        self._exploiter_version = version  # set first, so concurrent games don't start another measure
        prompts, actions = [], []
        for seat, card, history in INFOSETS:
            game = KuhnPoker()  # only for its legal actions at this point
            for action in history.split():
                game.step(f"[{action}]")
            actions.append(game.legal_actions())
            prompts.append(
                self.tokenizer.encode(self._render(infoset_messages(seat, card, history)), add_special_tokens=False)
            )
        n = self.config.exploiter_samples
        turns = await asyncio.gather(*(self.generate_one_turn(prompt_ids) for prompt_ids in prompts for _ in range(n)))
        strategy = {}
        for i, (infoset, (passive, aggressive)) in enumerate(zip(INFOSETS, actions, strict=True)):
            moves = [
                parse_move(self.tokenizer.decode(ids, skip_special_tokens=True))
                for ids in [turn.output_ids for turn in turns[i * n : (i + 1) * n]]
            ]
            legal = [move for move in moves if move in (passive, aggressive)]
            strategy[infoset] = sum(move == aggressive for move in legal) / max(len(legal), 1)  # as in evaluate.py
        self._exploiter = {seat: best_response(strategy, seat) for seat in (0, 1)}
        self._first_exploiter.set()

    def _render(self, messages, add_generation_prompt=True) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            chat_template=self.chat_template,
            **self.chat_template_kwargs,
        )

    def _next_user_turn(self, sampled: list[int], content: str) -> list[int]:
        """Tokens that follow a sampled reply: the close of the assistant turn, the user message and the generation
        prompt. Earlier turns are never rendered again, so a seat's turns chain into one training row."""
        mark = "\x00"
        messages = [{"role": "user", "content": "."}, {"role": "assistant", "content": mark}]
        text = self._render(messages + [{"role": "user", "content": content}]).split(mark, 1)[1]
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return ids[1:] if sampled[-1:] == ids[:1] else ids  # the reply already ends with the end-of-turn token

    async def generate_one(self, prompt, tools, group_id=0):
        """Two consecutive calls of a group share one game, one call per seat, so `num_generations` is twice the number
        of games in a group. The first of the two starts the game, and each returns its seat's rollout."""
        call = self._calls.get(group_id, 0)
        self._calls[group_id] = call + 1
        key = (group_id, call // 2)
        if key not in self._games:
            self._games[key] = asyncio.ensure_future(self._play(prompt, group_id, call // 2))
        game = self._games[key] if call % 2 == 0 else self._games.pop(key)
        return (await game)[call % 2]

    async def _play(self, prompt, group_id: int, game_index: int) -> list[Rollout]:
        """Play one game and return one rollout per seat."""
        game_cls = GAMES[self.config.game]
        game = game_cls(deal=tuple(prompt[-1]["content"].split()[1:]))  # "deal Q K", or "game 3" (ignored)
        turns: dict[int, list[TurnRecord]] = {0: [], 1: []}
        context: dict[int, list[int]] = {}  # each seat's chat so far, as token ids

        async def policy(seat: int, observation: str) -> str:
            if seat not in context:
                messages = [{"role": "system", "content": game_cls.rules}, {"role": "user", "content": observation}]
                prompt_ids = self.tokenizer.encode(self._render(messages), add_special_tokens=False)
            else:
                prompt_ids = context[seat] + self._next_user_turn(turns[seat][-1].output_ids, observation)
            turn = await self.generate_one_turn(prompt_ids)
            turns[seat].append(turn)
            context[seat] = prompt_ids + turn.output_ids
            return self.tokenizer.decode(turn.output_ids, skip_special_tokens=True)

        if self.config.exploiter_frac:
            await self._update_exploiter()
            await self._first_exploiter.wait()  # the first games wait for the first measure instead of skipping it
        # A share of the groups is played against the exploiter instead of self-play. The draw is made once per group,
        # so all its games face the same opponent, and the policy alternates seats in them. Only its seat is trained.
        if group_id not in self._group_exploiters:  # no await before the assignment: one draw per group
            draw = random.Random(f"{self.config.seed}-{group_id}").random()
            against = draw < self.config.exploiter_frac
            self._group_exploiters[group_id] = self._exploiter if against else None
        exploiter = self._group_exploiters[group_id]

        async def exploiter_player(seat: int, observation: str) -> str:
            return best_response_action(game, exploiter[seat])

        seats, players = (0, 1), {0: policy, 1: policy}
        if exploiter is not None:
            seats = (game_index % 2,)
            players[1 - seats[0]] = exploiter_player
        result = await play_game(game, players)

        metrics = {f"game/{outcome}": float(result.outcome == outcome) for outcome in game.OUTCOMES}
        if isinstance(game, KuhnPoker):
            metrics["game/bets_and_calls"] = float(
                sum(action in ("bet", "call") for seat, action in game.history if seat in seats)
            )
        metrics["game/moves"] = float(len(game.history))
        metrics["game/vs_exploiter"] = float(exploiter is not None)
        if exploiter is not None:
            metrics["game/reward_vs_exploiter"] = result.rewards[seats[0]]
        self._push_metrics(metrics)
        # A seat that isn't trained (the exploiter's) or never moved (the hand ended on the other seat's first move) gets
        # no reward: it gives no training row and stays out of its seat's baseline.
        return [
            Rollout(
                completion=[{"role": "assistant", "name": f"seat_{seat}", "content": "\n".join(result.moves[seat])}],
                completion_ids=[token for turn in turns[seat] for token in turn.output_ids],
                turns=turns[seat],
                reward=result.rewards[seat] if seat in seats and turns[seat] else None,
            )
            for seat in (0, 1)
        ]

    def compute_advantages(self, group):
        """Standardize each seat's rewards within the group: seat 0 against seat 0, seat 1 against seat 1. A group plays
        either self-play or the exploiter, never both."""
        del self._calls[group.group_id], self._group_exploiters[group.group_id]
        seats = np.array([completion[0]["name"] for completion in group.completions])
        scored = ~np.isnan(group.rewards)
        advantages = np.zeros_like(group.rewards)
        no_signal = True
        for seat in set(seats):
            mask = (seats == seat) & scored
            if not mask.any():
                continue
            rewards = group.rewards[mask]
            advantages[mask] = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
            no_signal = no_signal and bool(np.all(rewards == rewards[:1]))
        # Every game of a group has the same deal, so once the seats play pure strategies they all end the same way and
        # every advantage is 0, although the two seats' rewards differ and the trainer keeps the group.
        self._push_metrics({"game/no_signal_groups": float(no_signal)})
        return advantages


class SelfPlayTrainer(AsyncGRPOTrainer):
    loop_cls = SelfPlayRolloutLoop


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="kuhn_poker", choices=sorted(GAMES))
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--vllm-url", default=os.environ.get("VLLM_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--games-per-group", type=int, default=8, help="games of one dataset row")
    parser.add_argument("--groups", type=int, default=20000, help="dataset rows")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--micro-batches", type=int, default=4, help="micro-batches of `--token-budget` per step")
    parser.add_argument("--token-budget", type=int, default=32768)
    parser.add_argument("--max-move-tokens", type=int, default=768, help="tokens per reply: reasoning and move")
    # 0 trains every weight. With LoRA, start vLLM with `--enable-lora` so syncs publish only the adapter.
    parser.add_argument("--lora-r", type=int, default=0)
    parser.add_argument(
        "--exploiter-frac", type=float, default=0.0, help="Kuhn poker: share of groups vs the exploiter"
    )
    parser.add_argument("--exploiter-steps", type=int, default=5)
    parser.add_argument("--exploiter-samples", type=int, default=16)
    parser.add_argument(
        "--save-steps", type=int, default=0, help="save a checkpoint every N steps (0: only at the end)"
    )
    parser.add_argument("--report-to", default="trackio")
    parser.add_argument("--seed", type=int, default=42, help="seeds the deals and the trainer")
    args = parser.parse_args()

    if args.game == "kuhn_poker":  # each row fixes the deal of its group's hands
        rng = random.Random(args.seed)
        rows = [f"deal {' '.join(rng.choice(KuhnPoker.DEALS))}" for _ in range(args.groups)]
    else:
        rows = [f"game {i}" for i in range(args.groups)]
    dataset = Dataset.from_list([{"prompt": [{"role": "user", "content": row}]} for row in rows])
    output_dir = args.output_dir or f"{args.model.split('/')[-1]}-SelfPlay-{args.game}"
    config = SelfPlayConfig(
        output_dir=output_dir,
        game=args.game,
        exploiter_frac=args.exploiter_frac,
        exploiter_steps=args.exploiter_steps,
        exploiter_samples=args.exploiter_samples,
        num_generations=2 * args.games_per_group,  # one `generate_one` call per seat of each game
        max_completion_length=args.max_move_tokens,  # the reasoning and the move
        token_budget=args.token_budget,
        gradient_accumulation_steps=args.micro_batches,
        max_steps=args.steps,
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        warmup_steps=0,
        vllm_server_base_url=args.vllm_url,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="steps" if args.save_steps else "no",
        save_steps=args.save_steps or 500,
        save_only_model=True,
        report_to=args.report_to,
        log_completions=True,
        num_completions_to_print=1,
        seed=args.seed,
        # Qwen3.5 thinks by default: the replies reason in a few sentences instead, as the rules ask
        chat_template_kwargs={"enable_thinking": False},
    )
    if args.exploiter_frac and args.game != "kuhn_poker":
        raise ValueError("--exploiter-frac needs the exact best response of Kuhn poker")
    peft_config = (
        LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, target_modules="all-linear") if args.lora_r else None
    )
    trainer = SelfPlayTrainer(
        model=args.model, args=config, train_dataset=dataset, reward_funcs=[], peft_config=peft_config
    )
    trainer.train()
    trainer.save_model(output_dir)


if __name__ == "__main__":
    main()
