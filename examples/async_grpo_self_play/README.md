# Self-play on two-player games with AsyncGRPO

One policy plays both seats of a two-player game and learns from both. The main game is [Kuhn
poker](https://en.wikipedia.org/wiki/Kuhn_poker), a poker game with three cards (jack, queen, king), one per player,
and one round of betting. It's a game of imperfect information whose equilibrium mixes its actions (bluffing
included), so it can't be learned by settling on one line of play, and whose strategies can be measured exactly.
Tic-tac-toe, a game of perfect information, is there as a check, since a minimax player shows how far the policy is
from perfect play.

In a two-player game both seats play the same episode, and each seat gets its own reward. So two consecutive
`generate_one` calls of a group share **one game**: the first one starts it, and each returns the rollout of its own
seat, with the turns that seat sampled and its own reward. Each rollout is its own entry of the group, with its own
advantage. For a cooperative team with a shared
reward, see [`async_grpo_s3_aggregation`](../async_grpo_s3_aggregation). The same two games and a per-seat baseline
are used in [SPIRAL](https://huggingface.co/papers/2506.24119), which trains on self-play in zero-sum games with
role-conditioned advantage estimation.

## What is in this folder

| File | What it does |
| --- | --- |
| [`games.py`](games.py) | The games (a small `Game` class each), fixed opponents (random, minimax for tic-tac-toe, Nash for Kuhn poker), and Kuhn poker's exploitability and average strategy. |
| [`async_grpo_self_play.py`](async_grpo_self_play.py) | Training: a custom `AsyncRolloutLoop` whose `generate_one` calls share a game two by two, each returning one seat's rollout. |
| [`evaluate.py`](evaluate.py) | Plays a served model against fixed opponents or another served model and, for Kuhn poker, measures its exploitability, and that of the average of the checkpoints so far. |

## How it maps onto AsyncGRPO

```mermaid
flowchart LR
    D["dataset row<br/>(the deal, in Kuhn poker)"] --> G["group: num_generations / 2 games"]
    G --> C["two generate_one calls<br/>= one game"]
    subgraph C2 [one game, one policy on both seats]
        S0["seat 0 chat"] -- "moves" --> E[(game)]
        S1["seat 1 chat"] -- "moves" --> E
        E -- "what the other seat did" --> S0
        E -- "what the other seat did" --> S1
    end
    C --> C2
    C2 --> R0["rollout of seat 0<br/>its turns, its reward"]
    C2 --> R1["rollout of seat 1<br/>its turns, its reward"]
    R0 --> A["compute_advantages:<br/>each seat against the same seat<br/>in the group's other games"]
    R1 --> A
    A --> T["two training rows per game"]
```

- **Two `generate_one` calls = one game = two rollouts.** `num_generations` is twice the number of games of a group
  (`--games-per-group`). Each seat has its own chat: the rules as the system message,
  then one user message per turn with what happened since its last move and its legal moves. A seat may reason before
  it moves, and its reply must end with its move in brackets (`[4]`, `[bet]`). A reply that doesn't end with a legal
  move is an illegal move, including one cut off by `--max-move-tokens` before its move. The chat
  grows token by token (later turns append to the sampled tokens, earlier ones are never rendered again), so a seat's
  whole game is one training row.
- **Rewards.** Zero-sum: in tic-tac-toe 1 for a win and -1 for a loss, in Kuhn poker the chips won or lost in the hand
  (1 or 2). A move that isn't legal ends the game with -2 for the player who made it and 0 for the other one, so an
  illegal game is not zero-sum.
- **Groups and advantages.** A group is `--games-per-group` games of one dataset row. In Kuhn poker the row fixes the
  deal, so the games of a group differ only in the players' decisions, and `compute_advantages` standardizes each
  seat's reward against the same seat in the group's other games. A seat that holds the king or moves first is
  compared with seats in the same position, so the card it was dealt doesn't change its advantage. Its own decisions
  and the other seat's do.

## Measuring Kuhn poker

Kuhn poker is small enough to measure a strategy exactly. At each of its 12 information sets (a seat, its card and the
actions so far), `evaluate.py` samples the model's reply `--samples` times to estimate its probability of betting or
calling, with the sampling settings of training. The **exploitability** of that strategy, a game theory measure of how
easy it is to beat, is what an opponent who knows it exactly wins against it, in chips per hand, averaged over both
seats: 0 for a Nash equilibrium, 0.46 for a player that picks its actions at random, 0.25 for one that bets and calls
only with the king. The evaluation also plays the model against a Nash player, against which the first seat loses 1/18
chip per hand at best.

With `--history FILE`, `evaluate.py` also reports the exploitability of the **average strategy** of every checkpoint
written to that file so far: the strategy that picks one of the checkpoints at random at the start of each hand and
plays it for the whole hand. Fictitious play, the classic way to learn an equilibrium, converges in that average, not
in its last strategy.

The three information sets where the first seat faces a bet after checking are measured with its earlier move written
as `[check]`, while in a game it is its whole reply. The same holds for every checkpoint.

## Setup

```sh
pip install -e ".[vllm,kernels,peft]" flash-linear-attention trackio
```

`flash-linear-attention` gives Qwen3.5's linear attention layers fast kernels in training, without it they fall back to
a slow PyTorch implementation.

## Training

On two GPUs, run vLLM on one and the trainer on the other, from the repository root. The results below train a LoRA
adapter, so the server is started with `--enable-lora` and each weight sync publishes only the adapter:

```sh
CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 vllm serve Qwen/Qwen3.5-4B \
    --port 8000 --max-model-len 16384 --enable-prefix-caching --logprobs-mode processed_logprobs \
    --weight-transfer-config '{"backend": "nccl"}' --enable-lora --max-lora-rank 32 --max-loras 8

# Kuhn poker (seeds 42, 1 and 2 in the results)
CUDA_VISIBLE_DEVICES=1 python examples/async_grpo_self_play/async_grpo_self_play.py --game kuhn_poker \
    --lora-r 32 --lr 1e-5 --micro-batches 8 --save-steps 10 --seed 42

# Kuhn poker with 30% of the groups against the exploiter
CUDA_VISIBLE_DEVICES=1 python examples/async_grpo_self_play/async_grpo_self_play.py --game kuhn_poker \
    --lora-r 32 --lr 1e-5 --micro-batches 8 --save-steps 10 --seed 42 --exploiter-frac 0.3

# Tic-tac-toe
CUDA_VISIBLE_DEVICES=1 python examples/async_grpo_self_play/async_grpo_self_play.py --game tictactoe \
    --lora-r 32 --lr 1e-5 --micro-batches 8 --save-steps 10 --max-move-tokens 1536
```

Without `--lora-r`, every weight is trained (drop `--enable-lora` and the LoRA flags from the server then). The loop
logs how games end (`game/showdown`, `game/fold`, `game/illegal` for Kuhn poker, and `game/win`, `game/draw`,
`game/illegal` for tic-tac-toe), `game/moves`, and `game/bets_and_calls` for Kuhn poker. `game/no_signal_groups` is the share of groups in which
every seat's rewards are equal, so every advantage is 0 and the group trains nothing. `--seed` seeds the deals and
the trainer, but games run concurrently, so two runs with the same seed are not identical.

`--exploiter-frac` (Kuhn poker only) plays a share of the groups against an exploiter: every `--exploiter-steps`
steps, the loop measures the policy's strategy from `--exploiter-samples` replies at each information set and
computes its exact best response. The opponent is drawn once per group, so a group is either all self-play or all
against the exploiter, with the policy alternating seats, and only the policy's seat is trained in those games (the exploiter's seat gets no
reward, so it has no training row).
`game/vs_exploiter` and `game/reward_vs_exploiter` log how often and how well it plays against it.

## Evaluation

Serve the base model with the checkpoint's adapter loaded under a name, then point `evaluate.py` at it:

```sh
vllm serve Qwen/Qwen3.5-4B --port 8000 --max-model-len 16384 --enable-lora --max-lora-rank 32 \
    --lora-modules checkpoint-10=Qwen3.5-4B-SelfPlay-kuhn_poker/checkpoint-10

python examples/async_grpo_self_play/evaluate.py --game kuhn_poker --model checkpoint-10 --games 256 --samples 64 \
    --history strategies.jsonl
```

For tic-tac-toe, pass `--game tictactoe --max-move-tokens 1536`, as in training. Evaluate the checkpoints in order
with the same `--history` file (the base model first) to get the exploitability of their average. `--opponent-url` and
`--opponent-model` add another served model, such as the base model, as an opponent.

## Results

Qwen3.5-4B with a rank-32 LoRA adapter on two H200 (one for vLLM, one for the trainer), 80 steps at a constant
learning rate of 1e-5, `--micro-batches 8` and 8 games per group, with the commands above. A run trains in 85 to 95
minutes. Each checkpoint plays 256 games against each opponent, half from each seat, at temperature 1.

The adapters, evaluations and Trackio logs of the six Kuhn poker runs below are on the Hub, one branch per run, in
[trl-lib/Qwen3.5-4B-SelfPlay-Kuhn](https://huggingface.co/trl-lib/Qwen3.5-4B-SelfPlay-Kuhn) (`main` is
`exploiter-seed1`), and their training curves in
[trl-lib/self-play-kuhn-trackio](https://huggingface.co/spaces/trl-lib/self-play-kuhn-trackio).

### Kuhn poker

768 tokens per reply. Exploitability is measured from 64 replies at each information set, over the legal ones. "vs
Nash" is the average chips per hand against a Nash player over 256 hands (standard error about 0.08), whose best
possible average for any player is 0.

Plain self-play (every run measures the same base model, so the spread of the base rows, 0.24 to 0.28, is the noise
of the measurement):

| Checkpoint | Exploitability ↓ (seeds 42 / 1 / 2) | Average strategy so far ↓ | Illegal replies ↓ | vs Nash ↑ |
| --- | --- | --- | --- | --- |
| base | 0.278 / 0.278 / 0.271 | same | 56% | -1.29 |
| step 10 | 0.234 / 0.259 / 0.255 | 0.256 / 0.269 / 0.263 | 4% | -0.13 |
| step 20 | 0.297 / 0.315 / 0.325 | 0.173 / 0.201 / 0.202 | 1% | 0.00 |
| step 40 | 0.620 / 0.417 / 0.401 | 0.284 / 0.288 / 0.288 | 0% | -0.01 |
| step 60 | 0.415 / 0.417 / 0.417 | 0.295 / 0.325 / 0.325 | 0% | 0.03 |
| step 80 | 0.329 / 0.417 / 0.417 | 0.299 / 0.345 / 0.345 | 0% | -0.07 |

The policy learns the game first. The base model often reasons until it runs out of tokens, and more than half of
its replies don't end with a legal move. By step 20 almost none do, and it stops losing to the Nash player.

Its strategy then gets worse. After step 20, exploitability goes up in every seed (up to 0.62 at step 40) and the
seeds jump between pure strategies. Seeds 1 and 2 end on the same one, betting with every card in both seats and
calling a bet only with the king (0.42, close to a random player's 0.46). Seed 42 ends at 0.33, with the first player
betting with the jack and the queen but checking the king. Over six runs (these three and an earlier batch with the
same setup) five ended worse than the base model. The base model mixes, but not in the right amounts (it bluffs with
the jack about three times out of four and calls with the queen about 45% of the time, where the equilibrium does both
a third of the time), and training pushes each decision to always or never. Exact numbers move from run to run, since
a pure strategy's exploitability only takes a few values.

![How often player 2 bluffs with the jack after a check and calls a bet with the queen, for the base model, each run after 80 steps of plain self-play, and the equilibrium. Two of the 12 decisions, exploitability counts all of them.](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/async_grpo_self_play/kuhn_strategy_by_run.png)
Each seat learns to beat the other seat as it currently plays, which in a game whose equilibrium mixes makes the pair
chase each other between pure strategies. Once the policy is pure, every game of a group, which shares one deal, ends
the same way, so every advantage is 0 and the strategy stops changing. `game/no_signal_groups` goes from under 15% of
the groups at steps 11 to 20 to 85 to 90% at steps 31 to 50, and to all of them from about step 50 in four of the six
runs. The two runs that still had a few groups with different outcomes after step 50 (plain seed 42 and exploiter
seed 42) are the two whose exploitability still changed after it.

With `--exploiter-frac 0.3`, 30% of the groups play against the exact best response to the policy's strategy,
measured every 5 steps:

| Checkpoint | Exploitability ↓ (seeds 42 / 1 / 2) | Average strategy so far ↓ | Illegal replies ↓ | vs Nash ↑ |
| --- | --- | --- | --- | --- |
| base | 0.246 / 0.278 / 0.238 | same | 58% | -1.33 |
| step 10 | 0.259 / 0.229 / 0.260 | 0.253 / 0.254 / 0.249 | 4% | -0.12 |
| step 20 | 0.284 / 0.267 / 0.260 | 0.163 / 0.176 / 0.159 | 1% | -0.01 |
| step 40 | 0.252 / 0.167 / 0.251 | 0.172 / 0.148 / 0.161 | 0% | -0.07 |
| step 60 | 0.415 / 0.167 / 0.251 | 0.219 / 0.154 / 0.187 | 0% | -0.02 |
| step 80 | 0.380 / 0.167 / 0.168 | 0.257 / 0.157 / 0.185 | 0% | -0.17 |

Seeds 1 and 2 end at 0.167 by never betting and calling only with the king. Seed 42 stays around 0.25 until step 40
and then drifts up, to 0.42 at step 60 and 0.38 at step 80, with the second player betting every card after a check. These strategies are pure, so
none is an equilibrium. The exploiter doesn't find a better strategy than plain self-play can reach by chance, but it
keeps the strategy from getting worse most of the time: over six runs (these three and an earlier batch), five ended
at or below the base model with it, against one without it.

![Exploitability during training, plain self-play and with the exploiter, three seeds each (mean and range). Left, each checkpoint on its own. Right, a checkpoint drawn at random among those so far at the start of each hand, the average strategy that `--history` measures.](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/async_grpo_self_play/kuhn_exploitability.png)

The average of the checkpoints reaches its lowest point between steps 20 and 40 in every run, lower than the
checkpoints around it: 0.17 to 0.20 in plain self-play and 0.14 to 0.16 with the exploiter. It goes up again later,
as the later checkpoints weigh in.

### Tic-tac-toe

1,536 tokens per reply (`--max-move-tokens 1536`), one seed. The run trains in about 95 minutes, longer than Kuhn
poker: once both seats play well, most games of a group end in a draw, every game gets the same reward, and the group
carries no signal and is dropped. "Reward" is the average reward per game, with -2 for an illegal move.

| Checkpoint | vs minimax: draws / losses / illegal | Reward vs minimax ↑ | vs random: wins / draws / losses / illegal | Reward vs random ↑ |
| --- | --- | --- | --- | --- |
| base | 21 / 86 / 149 | -1.50 | 102 / 16 / 11 / 127 | -0.64 |
| step 20 | 39 / 200 / 17 | -0.91 | 141 / 40 / 59 / 16 | 0.20 |
| step 40 | 94 / 74 / 88 | -0.98 | 197 / 24 / 15 / 20 | 0.55 |
| step 60 | 135 / 110 / 11 | -0.52 | 204 / 40 / 10 / 2 | 0.74 |
| step 80 | 190 / 45 / 21 | -0.34 | 220 / 32 / 2 / 2 | 0.84 |

The base model runs out of tokens before its move in most games (58% of its games against minimax end with an
illegal move). The policy learns to answer within the limit, and then to play: against minimax, which never loses, it
draws 74% of its games at step 80, up from 8%, and against a random player its reward goes from -0.64 to 0.84
(minimax gets 0.87 against the same player).
