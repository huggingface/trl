# Async distillation with Harbor

An installed agent runs each task through OpenEnv, sampling from the student's vLLM. A teacher served by its own vLLM
scores the student's captured tokens, and `HarnessAsyncDistillationTrainer` trains the student to match it, then
syncs the new weights into the same vLLM. It is the distillation counterpart of
[`async_grpo_harbor`](../async_grpo_harbor): no reward is trained on, the teacher's per-token distribution is the signal.

The scripts install TRL from its main branch, since `HarnessAsyncDistillationTrainer` is not in a PyPI release yet.

## How an episode becomes training data

- The capture proxy records each model call of the agent: exact token ids and a loss mask that covers the student's
  completions, not the tool results or the prompt.
- An agent that keeps its whole history sends each call as an extension of the previous one, so the teacher scores
  the whole episode in one request. A call that rewrites the history starts a new sequence, trained as a separate
  sample (`rollout/samples_per_rollout` above 1, `rollout/fork_frac` above 0).
- Each row's `teacher_id` selects the teacher that scores it. With one expert per domain (for example one Harbor
  dataset per domain and its RL expert as teacher), the same run fuses the experts into one student (MOPD). To mix
  domains served by different Harbor servers, pass `harness_session_factory` as a dictionary and give each row an
  `environment` field. The script does both for you: repeat `--domain`, `--server`, `--split` and `--teacher-url` once
  per domain.
- Any harness the Harbor server installs can be distilled the same way: pick it with `--harness` (`opencode`,
  `claude-code`, `codex`, `mini-swe-agent`, ...).
- The verifier reward is logged as `rollout/correctness_mean` (and `teacher/<teacher_id>/correctness_mean` with several
  teachers), a free measure of how well the student solves the tasks as training goes. It is not trained on.
  `rollout/turns_mean` and `rollout/timed_out_frac` show how long the episodes get and how many run out of time.
- Set `--max-steps`: an agent episode can fill most of a training row, so the step count derived from an epoch is
  not reliable here. It also sets the length of the learning rate decay.

## Local setup

Use Python 3.12 and this TRL checkout. The `openenv` wheel does not package `harbor_env.harness`, so check out OpenEnv
at the installed version and put its `envs` folder on `PYTHONPATH`:

```sh
git clone --depth 1 --branch v1.2.0 https://github.com/openenv/OpenEnv.git OpenEnv
pip install -e ".[vllm,kernels]" trackio datasets "openenv==1.2.0"
export PYTHONPATH="$PWD/OpenEnv/envs${PYTHONPATH:+:$PYTHONPATH}"
```

Keep the checkout on the same tag as the installed package. The Harbor server goes in its own environment (see
[Notes](#notes)).

Start the Harbor server, the student's and the teacher's vLLM servers, then the trainer, with the commands in
[async_distillation_harbor.py](async_distillation_harbor.py). Every teacher must share the student's tokenizer, and
serve with a `--max-model-len` larger than the student's longest episode. The agent samples the full vocabulary
(`top_p=1.0`, `top_k=0`), the only policy OpenEnv captures for training.

Set the server's `MAX_CONCURRENT_ENVS` to at least `--max-concurrent-rollouts + 1`, since the factory keeps one connection
for task metadata.

## Recipe on Hugging Face Jobs

The recipe has two stages: SFT the teacher on the same traces as the student, then distill with that teacher. Here
the student is Qwen3.5-2B SFT'd on 500 OpenCode traces of
[`sft_agent_traces`](../sft_agent_traces) (`sergiopaniego/smoldataenvs-opencode-traces`, config `500`), and the
teacher is Qwen3.5-9B.

### 1. SFT the teacher on the student's traces

A base teacher has never seen the harness, so it scores the student's tokens by its own habits, not the harness's.
[sft_teacher.py](sft_teacher.py) trains it on the student's traces with the same loss as the student (LoRA rank 64,
3 epochs, learning rate 1e-4), merges the adapter and pushes the full model:

```sh
hf jobs uv run --flavor h200 --timeout 2h --secrets HF_TOKEN \
    https://raw.githubusercontent.com/huggingface/trl/main/examples/async_distillation_harbor/sft_teacher.py \
    --push-to your-username/Qwen3.5-9B-SmolDataEnvs-SFT-500 --private
```

### 2. Distill with the adapted teacher

[launcher.py](launcher.py) starts the server, the student's and the teacher's vLLM, and the trainer on one two-GPU
job, for one domain. It is the [`async_grpo_harbor` launcher](../async_grpo_harbor/launcher.py) with a teacher server
next to the student on GPU 0: pass the teacher with `--teacher` and split GPU 0 between them with
`--gpu-memory-utilization` (default 0.42 each). Its defaults are the recipe's dataset, harness and sandbox
(`--split FineEnvs/SmolDataEnvs-harbor-train --harness opencode --sandbox hf-sandbox`). Pass `HF_TOKEN` as a job
secret, which is also the credential of HF Sandboxes. With `--sandbox e2b`, add `--secrets E2B_API_KEY`. To preserve
checkpoints and logs, add `-v hf://buckets/your-username/your-bucket:/training-outputs` to the Jobs options and
`--data-root /training-outputs` to the launcher arguments.

A private teacher is mounted read-only into the job with `-v hf://your-username/<teacher>:/teacher:ro` and passed as
`--teacher /teacher`, so its vLLM server loads it from disk. A private student is mounted the same way.

The runs below trained on the 1,772 training tasks in [clean_train_indices.txt](clean_train_indices.txt), the ones
whose verifier accepts the task's reference answer. The list is too long for a flag, so it goes in the `TASK_INDICES`
environment variable, which the training script reads as `--task-indices` (locally, pass
`--task-indices @examples/async_distillation_harbor/clean_train_indices.txt`):

```sh
hf jobs uv run --flavor h200x2 --image huggingface/trl --secrets HF_TOKEN --timeout 3h \
    -v hf://buckets/your-username/your-bucket:/training-outputs \
    -v hf://your-username/Qwen3.5-9B-SmolDataEnvs-SFT-500:/teacher:ro \
    -e TASK_INDICES="$(curl -sL https://raw.githubusercontent.com/huggingface/trl/main/examples/async_distillation_harbor/clean_train_indices.txt)" \
    https://raw.githubusercontent.com/huggingface/trl/main/examples/async_distillation_harbor/launcher.py \
    --model sergiopaniego/Qwen3.5-2B-SmolDataEnvs-SFT-500 --teacher /teacher --data-root /training-outputs \
    --reward-key correctness --max-concurrent-rollouts 48 \
    --gradient-accumulation-steps 8 --beta 1.0 --max-steps 30
```

The launcher forwards the arguments it doesn't know, such as `--gradient-accumulation-steps`, to the training script.
`--gradient-accumulation-steps 8` gives about 20 samples per optimizer step instead of 2 or 3, the setting behind the
results below. `--seed` sets the task order and the training seed.

### Results

Training runs of 30 steps on SmolDataEnvs, each checkpoint evaluated 3 times on the 250 tasks of the
[test split](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-harbor-test) and on the 144 tasks of the
[eval split](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-harbor-eval). The adapted teacher was run twice,
with `--seed 0` and `--seed 1`, and once for 100 steps with `--max-steps 100 --seed 2`. Differences are in accuracy
points, paired against the starting student. The test column has 95% bootstrap confidence intervals, the eval column
has none. The runs used the training tasks in [clean_train_indices.txt](clean_train_indices.txt) and
`--reward-key correctness`. Their test scripts had small fixes that are not in the dataset's public revision, so a run
on it may give slightly different numbers.

| Teacher | Test accuracy | Test vs start | Eval vs start | Median test turns |
|---|---|---|---|---|
| None (SFT-500 start) | 0.351 | | | 11 |
| Qwen3.5-9B, base | 0.320 | -3.1 [-6.3, +0.1] | +4.4 | 34 |
| Qwen3.5-9B, SFT on the student's traces (run 1) | 0.447 | +9.6 [+6.4, +13.1] | +13.4 | 13 |
| Qwen3.5-9B, SFT on the student's traces (run 2) | 0.465 | +11.5 [+8.3, +14.9] | +11.3 | 12 |
| Qwen3.5-9B, SFT on the student's traces, 100 steps (`--seed 2`) | 0.503 | +15.2 [+11.5, +19.1] | +26.2 | 10 |

The eval column of the 100-step run is one evaluation. For reference, the adapted teacher itself, run as the agent,
scores 0.716 on the test split (0.694 on eval) with a median of 6 turns.

The base teacher makes the student drift to long episodes with no test gain. Scored on held-out OpenCode traces, it
gives the token that starts the final answer an advantage of -0.95 nats against the student, so reverse KL teaches
the student to keep calling tools instead of answering. The adapted teacher gives that token +0.07, and the student
keeps its short episodes while getting better answers. This matches the
[MOPD paper](https://huggingface.co/papers/2606.30406) (§4.4.2), where a teacher of a different origin than the
student also degrades it.

To evaluate a checkpoint, run the rollout script of [`sft_agent_traces`](../sft_agent_traces#5-evaluate) with
`--serve`, which serves the model with vLLM on the Job's GPU:

```sh
hf jobs uv run --flavor a10g-large --timeout 3h --secrets HF_TOKEN \
    https://raw.githubusercontent.com/huggingface/trl/main/examples/sft_agent_traces/rollouts.py \
    --model <your-checkpoint> --serve --reward-key correctness,reward \
    --dataset FineEnvs/SmolDataEnvs-harbor-test --num-tasks 250 --workers 8 \
    --push-to your-username/smoldataenvs-rollouts --private --run-name test-distilled
```

Use `--dataset FineEnvs/SmolDataEnvs-harbor-eval --num-tasks 144` for the eval split.

## Secrets

The agent runs model-written commands in its sandbox. The launcher gives each process only the secrets it uses:

- The Harbor server gets `HF_TOKEN`, and `E2B_API_KEY` if set. It creates HF Sandboxes with `HF_TOKEN`, or E2B sandboxes
  with `E2B_API_KEY`.
- The trainer gets `HF_TOKEN`, and `E2B_API_KEY` if set, and uses `HF_TOKEN` to push checkpoints.
- The warm-up rollout, which runs one task before training on backends other than HF Sandboxes, gets only that
  backend's credential (`E2B_API_KEY` for `--sandbox e2b`).
- Both vLLM servers start without secrets, so a private teacher or student is mounted read-only into the job.

With HF Sandboxes, Harbor does not forward `HF_TOKEN` into the sandbox: its `forward_hf_token` option stays at its
default, `False`. The trainer runs every session with `llm_url` set to the student's vLLM, and in that case the
OpenEnv server refuses a task whose `task.toml` or environment files would pass the server's environment variables
or files into the sandbox, such as `${HF_TOKEN}`.

In the training runs with the adapted teacher, a check inside the HF Sandbox, at the first agent run and at the first
verifier run, found no `HF_TOKEN` variable and no `hf_` token value.

## Notes

On HF Sandboxes, every Harbor task needs a prebuilt `[environment].docker_image` in its `task.toml`.

Harbor and vLLM need incompatible FastAPI versions, so the launcher installs the Harbor server in its own venv
(`openenv==1.2.0` and `harbor[e2b,hf-sandbox]>=0.32.0`). The trainer only needs `openenv`, without the `harbor` extra.
Do the same when running `openenv harbor serve` yourself.
