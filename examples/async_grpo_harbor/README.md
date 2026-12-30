# AsyncGRPO with Harbor

An installed agent runs each task through OpenEnv. TRL trains on the engine's captured token IDs,
logprobs, and loss masks, then updates the same vLLM instance.

## Local setup

Use Python 3.12 and this TRL checkout. The typed capture API was merged in
[OpenEnv #1280](https://github.com/openenv/OpenEnv/pull/1280) and released in OpenEnv 0.7.0. Install OpenEnv 0.15.0,
the first release that can be installed with vLLM 0.30.0 or newer:

```sh
git clone --depth 1 --branch v0.15.0 https://github.com/openenv/OpenEnv.git OpenEnv
pip install -e ".[peft,vllm]" trackio datasets "openenv[harbor]==0.15.0" kernels
export PYTHONPATH="$PWD/OpenEnv/envs${PYTHONPATH:+:$PYTHONPATH}"
```

The source path is required because the OpenEnv wheel does not package `harbor_env.harness`.
Keep the checkout on the same tag as the installed package.

Run the OpenEnv server with its sandbox credentials, then start vLLM and the trainer using the commands
in [async_grpo_harbor.py](async_grpo_harbor.py). The server additionally needs `pip install "openenv[harbor]==0.15.0"`;
the trainer can use an existing server. Use the same model and vLLM endpoint for rollouts and weight updates.
Set the server's `MAX_CONCURRENT_ENVS` to at least `--max-concurrent-rollouts + 1` (9 for the defaults); the factory
keeps one connection for task metadata. The Jobs launcher sets this capacity automatically.

Training saves a checkpoint every 50 steps, keeps the latest three, and saves the final model and
tokenizer in the output directory on successful completion, including runs shorter than 50 steps.

## Hugging Face Jobs

[launcher.py](launcher.py) starts the server, vLLM, and trainer on one two-GPU job. It installs the pinned
OpenEnv runtime and checks out the matching harness source. Pass `HF_TOKEN` and the sandbox credential
as job secrets. The launcher passes them to the Harbor server and the trainer, the sandbox credential
alone to the warm-up rollout, and none to vLLM, so a private model is mounted read-only with
`-v hf://ORG/MODEL:/model:ro` and passed as `--model /model`. To preserve checkpoints and logs, add
`-v hf://buckets/ORG/BUCKET:/training-outputs` to the Jobs options and `--data-root /training-outputs` to
the launcher arguments. When running a local script, `hf jobs uv run` reserves `/data` for staged script
files. The Harbor server keeps `HF_TOKEN`, so use datasets whose `task.toml` does not pass the job's
environment variables into the sandbox.

Use `--train-script-url` with the raw URL of the TRL revision being tested before the example is merged.
Use `--tunnel-check-s 0` to disable tunnel supervision. A server restart interrupts existing sessions;
subsequent sessions receive the new proxy URL.

For HF Sandbox, pass `--sandbox hf-sandbox --split harness-hub/scale800-harbor --harness pi`
to the launcher and supply a Jobs-capable `HF_TOKEN` as a secret. Custom datasets need a prebuilt
`[environment].docker_image` in each selected task's `task.toml`. Before training, the first
selected task must produce a finite verifier reward (zero is valid) and a trainable trace.

HF sandboxes refuse the ownership changes Harbor's upload untar makes, so every verifier upload fails and all rewards are `None` (loss 0). The launcher patches Harbor for this; when running `openenv harbor serve` yourself, apply the same patch to the server's environment first:

```sh
python -c "import pathlib, harbor.environments.tar_transfer as t; p = pathlib.Path(t.__file__); p.write_text(p.read_text().replace('tar -xzf ', 'tar --no-same-owner -xzf '))"
```

For models and LoRA targets vLLM can serve, pass `--vllm-lora --lora-r 32` to sync only
the adapter. The launcher sizes the serving cache from `--lora-r` and `--max-staleness`.
By default, the trainer syncs merged weights.

## Capture contract

- OpenEnv supplies a validated `TrainingTrace` with required masks. Prompt and completion IDs come
  from the inference engine; TRL does not re-tokenize captured prompts or select agent turns.
- `loss_mask` covers prompt plus completion. Prompt positions are zero; completion positions may mix
  zeros and ones. TRL maps the completion span to its generic `TurnRecord.output_mask`.
- For example, prompt `[10, 11]`, completion `[12, 13, 14]`, and mask `[0, 0, 1, 0, 1]` train on tokens
  `12` and `14`, while retaining `13` as context.
- The trainer constructs the session factory with its sampling policy. Pass a callable such as
  `partial(HarborSessionFactory, server_url, ...)`; do not configure sampling separately on the factory.
  OpenEnv applies the policy to captured requests.
- Invalid captures stop training. Transport failures remain unscorable; an agent timeout retains
  valid captured turns and the verifier's score.

Execution status and structured tool outcomes are follow-up OpenEnv API work. Today, TRL recognizes
timeouts through `TimeoutError` and reconstructs conversation and tool diagnostics from captures.
Set agent turn and time budgets on the session factory; the trainer only forwards sampling.

Rewritten histories can produce multiple training rows. Token retention does not guarantee equal
rollout weighting or a suitable memory budget for every harness.

Run the packaged contract and reconciliation tests with this checkout on `PYTHONPATH`:

```sh
python -m pytest tests/experimental/test_openenv_tito.py \
    tests/test_async_grpo_trainer.py::TestReconciler -q
```
