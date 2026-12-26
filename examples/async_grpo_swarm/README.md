# AsyncGRPO with agent teams

Trains a model as a team of agents. Each rollout is a team of 4 agents working on the same math problem, each in its
own Docker sandbox with `bash`, `read_file` and `write_file`, and sharing a [Legion](https://github.com/huggingface/legion)
message board that they use from `bash`. Each agent writes its answer to `/app/answer.txt`; the team reward is the mean
of the 4 agents' grades, and every agent's whole session is a training sample. Teams run through OpenEnv's
`openenv.harbor.swarm` and TRL's [`HarnessAsyncGRPOTrainer`](../../trl/experimental/async_grpo/openenv_harness.py).

## Files

| file                                  | what it is                                                                                                                                |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `async_grpo_swarm.py`                 | training script: tasks, the team factory (one process per team), the rollout loop and the trainer                                         |
| `config.yaml`                         | the run: team, rollouts, training (2 nodes, 6 trainer GPUs + 10 vLLM engines)                                                             |
| `team/`                               | Legion's team (`team.yaml`) and the agents' instructions (`team.md`)                                                                      |
| `legion_world.py`                     | OpenEnv sandbox world with Legion's tools and per-team board                                                                              |
| `token_turns.py`                      | the agents' runtime: calls vLLM's `/v1/completions` with token ids and append-only prompts, each agent pinned to one data-parallel engine |
| `math_image/`, `sandbox_compose.yaml` | the sandbox image (Python with numpy, scipy, sympy) and the compose file that runs it and mounts the boards                               |
| `docker-daemon.json`                  | Docker runtime without session keyrings (the kernel's 200 keys per user run out at ~500 sandboxes)                                        |

## Setup

Python 3.12, vLLM 0.35, and these pins (the versions the recipe was run with). OpenEnv's `openenv.harbor.swarm` is
openenv/OpenEnv#1829, not yet merged:

```sh
pip install -e ".[vllm]" trackio kernels
pip install "openenv @ git+https://github.com/openenv/OpenEnv.git@refs/pull/1829/head" \
    "legion @ git+https://github.com/huggingface/legion.git@c842fc6cc908abd0b9aeb83d5e7528a89a4fcf39" \
    harbor==0.25.0
```

Sandboxes run in Docker on the trainer's node (rootless Docker works). Start the daemon with `docker-daemon.json`
and build the sandbox image once per node:

```sh
docker build -t swarm-math-py312:1 math_image
```

## Run

The config is sized for 2 nodes of 8 GPUs. Node A runs the trainer on GPUs 0-5, vLLM's API server and 2 engines on
GPUs 6-7, and all sandboxes; node B runs 8 more engines. From this directory on node A:

```sh
MODEL=Qwen/Qwen3.5-9B
VLLM_ARGS=(--max-model-len 32768 --data-parallel-size 10 --data-parallel-address $NODE_A_IP --data-parallel-rpc-port 13345
  --language-model-only --enable-auto-tool-choice --tool-call-parser qwen3_coder --logprobs-mode processed_logprobs
  --weight-transfer-config '{"backend":"nccl"}' --gpu-memory-utilization 0.8 --enable-prefix-caching)

# node A: API server + data-parallel ranks 0-1
CUDA_VISIBLE_DEVICES=6,7 VLLM_SERVER_DEV_MODE=1 VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1 vllm serve $MODEL --port 8000 \
    --data-parallel-size-local 2 --api-server-count 8 "${VLLM_ARGS[@]}" &
# node B: data-parallel ranks 2-9
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_SERVER_DEV_MODE=1 VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1 vllm serve $MODEL \
    --headless --data-parallel-size-local 8 --data-parallel-start-rank 2 "${VLLM_ARGS[@]}" &

# node A, once vLLM is up: the trainer
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 accelerate launch --config_file ../../trl/accelerate_configs/fsdp2.yaml --num_processes 6 \
    async_grpo_swarm.py --config config.yaml
```

- `roles.agent.params.engines` in `config.yaml` is the number of vLLM data-parallel engines.
- `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1` keeps vLLM's API servers accepting connections while they return top-k log-probs.

On one node, run vLLM with `--data-parallel-size 4` on GPUs 4-7, the trainer on GPUs 0-3 with `--num_processes 4`
and `roles.agent.params.engines=4`, and lower `max_concurrent_rollouts`.

## Throughput notes

- One Python process running every team tops out at ~17-18 model calls/s (prompt rendering, trace building, Docker
  CLI calls), whatever the number of teams, so the team factory runs each team in its own process
  (`ProcessTeamSessionFactory`), up to `max_concurrent_rollouts` processes.
- The next limit is the trainer node's CPU (sandboxes and their sidecars). 176 teams on one 88-core node made every
  episode ~2x slower than 128.
- A step at GA 32 on 6 GPUs trains ~400 agent sessions (~13 problems of 8 teams).
