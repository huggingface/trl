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

"""Evaluate a served model on a game; one JSON line per opponent (and for Kuhn poker, one for exploitability).

    python examples/async_grpo_self_play/evaluate.py --game kuhn_poker --url http://127.0.0.1:8000 \
        --model Qwen/Qwen3.5-4B

Opponents: `random` for both games, `minimax` (never loses) for tic-tac-toe, `nash` (an equilibrium strategy) for Kuhn
poker, and `model`, another served model given by `--opponent-url` and `--opponent-model`. Half of the games are
played from each seat. For Kuhn poker, the model's strategy is also measured directly: its probability of betting or
calling at each of the game's 12 information sets, estimated from `--samples` replies, gives its exploitability, the
chips per hand a best response wins against it (0 at a Nash equilibrium). `--model` is the name the server serves the
model under.
"""

import argparse
import asyncio
import json
import os
import random
import sys
from collections import Counter

import aiohttp


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from games import (  # noqa: E402
    GAMES,
    INFOSETS,
    KuhnPoker,
    average_strategy,
    exploitability,
    infoset_messages,
    minimax_action,
    nash_action,
    parse_move,
    play_game,
    random_action,
)


async def chat(session, url, model, messages, temperature, max_tokens) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        # Sampled like in training: vLLM fills an omitted setting from the model's generation config, which would
        # measure another strategy than the one trained
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},  # as in training, see async_grpo_self_play.py
        "max_tokens": max_tokens,
    }
    for attempt in range(5):  # the server can drop a connection under load
        try:
            async with session.post(f"{url}/v1/chat/completions", json=payload) as response:
                response.raise_for_status()
                return (await response.json())["choices"][0]["message"]["content"] or ""
        except aiohttp.ClientConnectionError:
            if attempt == 4:
                raise
            await asyncio.sleep(2**attempt)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="kuhn_poker", choices=sorted(GAMES))
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--opponents", nargs="+", default=None, help="defaults to all but `model`")
    parser.add_argument("--opponent-url")
    parser.add_argument("--opponent-model")
    parser.add_argument("--games", type=int, default=256, help="games per opponent, half from each seat")
    parser.add_argument("--samples", type=int, default=64, help="Kuhn poker: replies per information set")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-move-tokens", type=int, default=768)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--name", default="eval", help="label of the JSON lines")
    parser.add_argument("--seed", type=int, default=0, help="seeds the deals and the fixed opponents")
    parser.add_argument(
        "--history",
        help="Kuhn poker: a JSONL file of earlier checkpoints' strategies; adds the exploitability of their average "
        "with this one, then appends this one",
    )
    args = parser.parse_args()
    random.seed(args.seed)
    game_cls = GAMES[args.game]
    fixed = {"random": random_action, "minimax": minimax_action, "nash": nash_action}
    opponents = args.opponents or (["minimax", "random"] if args.game == "tictactoe" else ["nash", "random"])
    semaphore = asyncio.Semaphore(args.concurrency)

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:

        def served(url, model, game):
            chats = {}

            async def player(seat, observation):
                if seat not in chats:
                    chats[seat] = [{"role": "system", "content": game_cls.rules}]
                chats[seat].append({"role": "user", "content": observation})
                reply = await chat(session, url, model, chats[seat], args.temperature, args.max_move_tokens)
                chats[seat].append({"role": "assistant", "content": reply})
                return reply

            return player

        async def one_game(opponent, seat):
            async with semaphore:
                game = game_cls()
                if opponent == "model":
                    other = served(args.opponent_url, args.opponent_model, game)
                else:

                    async def other(s, observation, game=game):
                        return fixed[opponent](game)

                result = await play_game(game, {seat: served(args.url, args.model, game), 1 - seat: other})
                return seat, result

        for opponent in opponents:
            results = await asyncio.gather(*(one_game(opponent, game % 2) for game in range(args.games)))
            counts = Counter()
            for seat, result in results:
                if result.outcome == "illegal":
                    counts["illegal" if result.winner == seat else "opponent_illegal"] += 1
                elif result.winner is None:
                    counts["draw"] += 1
                else:
                    counts["win" if result.winner == seat else "loss"] += 1
            line = {"name": args.name, "game": args.game, "opponent": opponent, "games": args.games, **counts}
            line["reward_per_game"] = round(sum(r.rewards[seat] for seat, r in results) / len(results), 4)
            print(json.dumps(line), flush=True)

        if args.game == "kuhn_poker":
            # The model's strategy: P(bet or call) at each information set, over its legal replies
            async def sample(messages):
                async with semaphore:
                    return await chat(session, args.url, args.model, messages, args.temperature, args.max_move_tokens)

            strategy, illegal = {}, 0
            for seat, card, history in INFOSETS:
                game = KuhnPoker()  # only for its legal actions at this point
                for action in history.split():
                    game.step(f"[{action}]")
                passive, aggressive = game.legal_actions()
                replies = await asyncio.gather(
                    *(sample(infoset_messages(seat, card, history)) for _ in range(args.samples))
                )
                moves = [parse_move(reply) for reply in replies]
                legal = [move for move in moves if move in (passive, aggressive)]
                illegal += len(moves) - len(legal)
                strategy[(seat, card, history)] = sum(move == aggressive for move in legal) / max(len(legal), 1)
            line = {
                "name": args.name,
                "game": args.game,
                "exploitability": round(exploitability(strategy), 4),
                "illegal_reply_frac": round(illegal / (len(INFOSETS) * args.samples), 4),
                "strategy": {
                    f"{seat}|{card}|{history or '-'}": round(p, 3) for (seat, card, history), p in strategy.items()
                },
            }
            if args.history:  # the average over this checkpoint and the earlier ones written to the same file
                history = [json.loads(row) for row in open(args.history)] if os.path.exists(args.history) else []
                strategies = [_from_keys(row["strategy"]) for row in history] + [strategy]
                line["average_exploitability"] = round(exploitability(average_strategy(strategies)), 4)
                with open(args.history, "a") as f:
                    f.write(json.dumps({"name": args.name, "strategy": line["strategy"]}) + "\n")
            print(json.dumps(line), flush=True)


def _from_keys(strategy: dict[str, float]) -> dict[tuple, float]:
    """The strategy as written in the JSON lines (`"0|K|-"`) back to `(seat, card, history)` keys."""
    keys = (key.split("|") for key in strategy)
    return {
        (int(seat), card, "" if history == "-" else history): p
        for (seat, card, history), p in zip(keys, strategy.values(), strict=True)
    }


if __name__ == "__main__":
    asyncio.run(main())
