# AsyncGRPO with a Rust rollout engine

Teams of agents solve a task together, and [`AsyncGRPOTrainer`] trains on what they sampled. Each team is 4 members, each working on its own sandbox copy of the task, talking to each other on a shared message board. The team's reward is the mean grade of the members' copies.

The rollout side is a Rust engine, `rollout_engine.Engine`. It runs a whole team: the vLLM calls, the sandboxes, the tool calls, the board and the grading. Training stays in TRL: the engine plugs into the trainer's own rollout loop through `loop_cls`, so admission, grouping, rewards, advantages, staleness and resume are TRL's code paths.

## How it plugs into TRL

[rust_rollout.py](rust_rollout.py) is the whole Python side, top to bottom: the config, the loop, the trainer, then `main()`.

- `RustTeamsConfig(AsyncGRPOConfig)` adds the engine, team, sandbox, task and LoRA fields.
- `RustTeamLoop(AsyncRolloutLoop)` overrides the three public hooks:
  - `setup` builds the `Engine` from the config;
  - `close` calls `engine.stop()`, which removes every sandbox the engine made;
  - `generate_one` takes the task name from the prompt, awaits `engine.run_team(task, model_version)` and returns one `Rollout`: one `TurnRecord` per member (its first prompt, then everything after it, with tool results masked out), and the team's reward as `Rollout.reward`.
- `RustTeamsTrainer(AsyncGRPOTrainer)` sets `loop_cls = RustTeamLoop`.

TRL turns the 4 members into 4 training rows, and all 4 get the team's advantage. The dataset is one row per task, and the prompt is the task's name.

## Layout

```
 rollout child process (spawned by TRL's rollout worker)                            node
 ┌───────────────────────────────────────────────────────────────┐
 │ Python asyncio loop: TRL's AsyncRolloutLoop                   │
 │   admission, grouping, rewards, advantages, buffer puts       │
 │        │ generate_one(prompt) = RustTeamLoop                  │
 │        │   team = await engine.run_team(task, model_version)  │
 │ ───────┼──────────────── pyo3: rollout_engine.Engine ──────── │
 │        ▼                                                      │
 │   tokio runtime (engine_threads worker threads)               │
 │   └ one task per team ─ its members joined in that task       │
 │        ├─ board: one unix socket per member ◄─────────────────┼──unix── legion-tool in each sandbox
 │        ├─ model calls: token ids, one keep-alive conn each ───┼──TCP───► vLLM /v1/completions
 │        └─ tools: one HTTP request per command ────────────────┼──unix──► rr-agent in each sandbox
 └───────────────────────────────────────────────────────────────┘
```

- **Process:** the engine lives in TRL's rollout child process. Its tokio runtime runs one task per team, and `run_team` is a real Python awaitable on that runtime. A Rust crash takes down only the child, which the trainer's health check reports.
- **Model calls:** `/v1/completions` with prompt token ids. Prompts are append-only: each call sends the previous prompt, the reply, and the newly rendered tool results. The engine renders the Qwen3.5 chat template itself (`crates/engine/src/tok.rs`) and tokenizes with the `tokenizers` crate, so it needs a Qwen3.5 tokenizer.
- **Sandboxes:** one container per member, created over the Docker Engine API on a unix socket, with no network, 2 GiB and one CPU. The container's command is `rr-agent`, a small static exec server (`crates/agent`). The engine sends each `bash`, `read_file` and `write_file` call to it over a unix socket in a host directory under `exec_agent_dir`. Grading goes through `docker exec`, so it works even if the policy kills `rr-agent`.
- **Board:** the engine serves each team's board itself, one unix socket per member, bind-mounted read-only into that member's sandbox only. The board speaks the HTTP API that [Legion](https://github.com/huggingface/legion)'s `legion-tool message_board.post|read|wait` calls, and the agents run that CLI from bash. The board allows 4,000 characters per post, one post per second and 40 posts per member.
- **Grading:** `tests/` is uploaded to `/tests`, then `bash /tests/test.sh` runs in the member's sandbox and writes `/logs/verifier/reward.txt`.

## Tasks

`tasks_dir` holds one directory per task:

```
<tasks_dir>/tasks/<name>/
  instruction.md     the task, the start of each member's first user message
  tests/test.sh      run as `bash /tests/test.sh` after the team ends; writes a number to /logs/verifier/reward.txt
  tests/...          any other files test.sh needs (top level of tests/ only, uploaded to /tests)
```

The members' working directory is `/app`. The prompts in [assets/](assets) ask each member to write its final answer to `/app/answer.txt`.

Set `tasks_dir`, or leave it unset and set `dataset_name` to a Hub dataset laid out the same way. The script then downloads it into `<output_dir>/tasks`. The task list is every directory under `tasks/`, or the `tasks` list of the JSON file at `task_manifest` (a path inside `tasks_dir`). [config.yaml](config.yaml) uses `HuggingFaceSwarms/aops-math-rl-tasks`, which is private for now.

## Requirements

- A Rust toolchain (stable, 1.88 or newer), plus the `x86_64-unknown-linux-musl` target for `rr-agent`: `rustup target add x86_64-unknown-linux-musl`.
- [uv](https://docs.astral.sh/uv/), for `maturin` and the wheel install.
- Docker, rootful or rootless, with `DOCKER_HOST` pointing at its socket (`unix://...`). The engine bind-mounts host directories, so the daemon must run on the same machine as the trainer. With many sandboxes, start the daemon with [docker/daemon.json](docker/daemon.json): it turns off the per-container session keyring, since the kernel's default limit of 200 keys per user runs out at a few hundred containers.
- A vLLM server for the policy, started as for any [`AsyncGRPOTrainer`] run. The engine sends prompt token ids to `/v1/completions` and reads the sampled ids back from the log-probs, so no tool parser or chat template is needed on the server:

  ```sh
  CUDA_VISIBLE_DEVICES=4,5,6,7 VLLM_SERVER_DEV_MODE=1 VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1 vllm serve Qwen/Qwen3.5-9B \
      --weight-transfer-config '{"backend": "nccl"}' \
      --logprobs-mode processed_logprobs \
      --language-model-only \
      --data-parallel-size 4 \
      --api-server-count 8 \
      --enable-prefix-caching \
      --max-model-len 32768
  ```

  `--max-model-len` should be at least `team_context`. Prefix caching matters here: every call resends the member's whole session. With `--data-parallel-size N`, set `pin_engines: N` so each member sticks to one engine and keeps its prefix cache there.

## Build

From this directory:

```sh
make wheel PYTHON=$(which python)  # builds the `rollout_engine` module with maturin and installs it into that env
make image                         # builds rr-agent (musl) and the sandbox image `rust-rollout-sandbox`
```

The sandbox image ([docker/Dockerfile](docker/Dockerfile)) is Python 3.12 with numpy, scipy and sympy, Legion's board tools and `rr-agent`. The board tools come from [huggingface/legion](https://github.com/huggingface/legion) at commit `c842fc6c`, built into a bundle with Legion's `build_tool_bundle` and installed at `/opt/legion-tools` with `legion-tool` on the `PATH`.

## Run

```sh
export DOCKER_HOST=unix:///run/user/$UID/docker.sock
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --config_file ../fsdp_configs/fsdp2.json --num_processes 4 \
    rust_rollout.py --config config.yaml
```

The script asserts `temperature: 1.0`, `top_p: 1.0` and `top_k: 0`, since the engine's request has them built in. With `log_completions`, each member's messages are written to `<output_dir>/completions/members/`.

## Config

All of [`AsyncGRPOConfig`] applies. The fields `RustTeamsConfig` adds:

| field | default | what |
| --- | --- | --- |
| `model_name_or_path`, `model_revision` | | the policy the trainer loads |
| `tasks_dir` | | directory holding `tasks/<name>/` |
| `dataset_name`, `dataset_revision` | | Hub dataset downloaded when `tasks_dir` is unset |
| `task_manifest`, `num_tasks` | | JSON file in `tasks_dir` whose `tasks` lists the task names; use only the first N |
| `engine_model` | `model_name_or_path` | the model name vLLM serves |
| `engine_tokenizer` | that model's `tokenizer.json` | local path or Hub file |
| `engine_assets` | `assets/` | `team.md` (appended to the system prompt) and `legion_agent{i}.txt` (appended to member i's task) |
| `engine_threads` | `4` | tokio worker threads |
| `pin_engines` | `0` | vLLM data-parallel engines to pin members to |
| `team_agents` | `4` | members per team |
| `team_rounds` | `4` | rounds: a first run, `rounds - 1` share rounds, then a final round |
| `team_max_turns` | `30` | model calls per member per round |
| `team_max_tokens` | `12288` | `max_tokens` of one call |
| `team_context` | `32768` | context of a member's session, in tokens |
| `team_wall_s`, `team_deadline_s` | `3300`, `3600` | wall time of one member's round, and of the whole team |
| `team_bash_timeout` | `30` | cap on a `bash` call's timeout, in seconds |
| `team_thinking` | `false` | Qwen3.5 thinking mode; off pre-closes the generation prompt with `<think>\n\n</think>\n\n` |
| `docker_host` | `$DOCKER_HOST` | Docker Engine socket |
| `sandbox_image` | `rust-rollout-sandbox` | the image from `make image` |
| `exec_agent_dir` | required | host directory for the per-sandbox `rr-agent` sockets |
| `lora_r`, `lora_alpha` | `0` | LoRA on the language model's linear layers (0: full fine-tuning) |

The boards' sockets go under `/tmp/rr-boards-$USER`. Sandboxes carry the label `rust-rollout=<pid>-<start time>`: `stop()` removes the engine's own, and a new engine removes those of engines whose process is gone.

## Limits

- The chat template and tool-call parser are Qwen3.5's, written by hand in `tok.rs`. Another model family needs its own.
- The engine samples at `temperature=1`, `top_p=1`, `top_k=0`, so there is no sampling-mask replay.
- LoRA adapters served by name (vLLM LoRA) aren't supported: vLLM serves the merged weights TRL syncs.
- Per-team stats (`calls`, `tool_s`, `board_s`, `sandbox_start_s`, ...) are in the dict `run_team` returns, but aren't logged as metrics.

[`AsyncGRPOTrainer`]: https://huggingface.co/docs/trl/main/en/async_grpo_trainer
[`AsyncGRPOConfig`]: https://huggingface.co/docs/trl/main/en/async_grpo_trainer
