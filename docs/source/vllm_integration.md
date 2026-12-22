# vLLM Integration

This document will guide you through the process of using vLLM with TRL for faster generation in online methods like GRPO and Online DPO. We first summarize a tl;dr on how to use vLLM with TRL, and then we will go into the details of how it works under the hood.

> [!WARNING]
> TRL currently only supports vLLM versions from `0.23.0` to `0.35.x`. Please ensure you have a version in this range installed to avoid compatibility issues.

> [!TIP]
> The following trainers currently support generation with vLLM:
>
> - [`GRPOTrainer`]
> - [`RLOOTrainer`]
> - [`experimental.online_dpo.OnlineDPOTrainer`]

## 🚀 How can I use vLLM with TRL to speed up training?

💡 **Note**: Resources required for this specific example: a single node with 8 GPUs.

> [!WARNING]
> When using vLLM with TRL, the **vLLM server** and the **trainer** must run on **separate CUDA devices** to prevent conflicts.
> For guidance on configuring this properly, see [Modes of using vLLM during training](#modes-of-using-vllm-during-training).

First, install vLLM using the following command:

```bash
pip install "trl[vllm]"
```

Then run the server on specific GPUs (e.g., GPUs 0-3):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-7B --gpu-memory-utilization 0.9 --tensor-parallel-size 4 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs
```

Once the server is running, you can use it to generate completions for training. In the example below, we are using the different supported trainers using the vLLM server for generation. The `--tensor-parallel-size` and `--data-parallel-size` arguments control how the model and data are sharded across GPUs.

In this example, we shard one model across 4 GPUs with tensor parallelism. Then, run the training script on different GPUs (e.g., GPUs 4-7) by passing `use_vllm=True` in the training arguments as follows:

Sample of a simple `train.py` script:

<hfoptions id="vllm examples">
<hfoption id="GRPO">

```python
from datasets import load_dataset
from trl import GRPOTrainer, GRPOConfig
from trl.rewards import accuracy_reward

dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-7B",
    args=GRPOConfig(use_vllm=True, vllm_mode="server"),
    reward_funcs=accuracy_reward,
    train_dataset=dataset,
)

trainer.train()
```

</hfoption>
<hfoption id="OnlineDPO">

```python
from datasets import load_dataset
from trl.experimental.online_dpo import OnlineDPOConfig, OnlineDPOTrainer
from trl.rewards import accuracy_reward

dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

trainer = OnlineDPOTrainer(
    model="Qwen/Qwen2.5-7B",
    args=OnlineDPOConfig(use_vllm=True, vllm_mode="server"),
    reward_funcs=accuracy_reward,
    train_dataset=dataset,
)

trainer.train()
```

</hfoption>
<hfoption id="RLOO">

```python
from datasets import load_dataset
from trl import RLOOTrainer, RLOOConfig
from trl.rewards import accuracy_reward

dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

trainer = RLOOTrainer(
    model="Qwen/Qwen2.5-7B",
    args=RLOOConfig(use_vllm=True, vllm_mode="server"),
    reward_funcs=accuracy_reward,
    train_dataset=dataset,
)

trainer.train()
```

</hfoption>
</hfoptions>

And the train command on separate GPUs from the server:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node 4 train.py
```

## Why using vLLM?

Online methods generate completions during training, and generating them with the model's own `generate` is the bottleneck. vLLM serves those completions far faster, thanks to techniques like [PagedAttention](https://blog.vllm.ai/2023/06/20/vllm.html).

## How TRL uses the server 🔍

The trainer asks for completions on the OpenAI-compatible `/v1/completions` endpoint, sending the prompt token IDs. Multimodal prompts take a different route: the server processes the images on their own, and the resulting features are paired with the same token IDs on `/inference/v1/generate`, since no OpenAI-compatible endpoint takes token IDs and images at once.

The server only generates. After each optimizer step the trainer streams the updated weights into it over NCCL, announcing them with `/start_weight_update` and `/update_weights` and committing them with `/finish_weight_update`.

## Advanced usage

### 🍷 More customization options with vLLM?

You can customize the server configuration by passing any `vllm serve` argument, for instance `--tensor-parallel-size`, `--data-parallel-size`, `--max-model-len`, `--enable-prefix-caching`, `--enforce-eager`, `--kv-cache-dtype` or `--trust-remote-code`. Run `vllm serve --help` for the full list.

Only the following are required by TRL:

| Setting | Why |
| --- | --- |
| `VLLM_SERVER_DEV_MODE=1` | Exposes the weight-transfer and prefix-cache endpoints used to push the training weights into the server. It also exposes vLLM's other development endpoints, so keep the server on a trusted network. |
| `--weight-transfer-config '{"backend": "nccl"}'` | Enables the NCCL weight-transfer engine. Use `"ipc"` instead when the trainer and the server share a GPU. |
| `--logprobs-mode processed_logprobs` | Returns logprobs after temperature scaling and logit processing, which is what the importance sampling correction expects. |
| `--enable-scale-out` | vLLM 0.30.0 and later, for multimodal prompts and `--return-sampling-mask` only: registers `/v1/chat/completions/render` and `/inference/v1/generate`, which the trainer uses to process images and to get the candidate set of each sampled token. Earlier versions reject the flag. |

Keep vLLM's default `--max-logprobs 20` for generation, or pass the required top-k for teacher scoring (`100` by default). Avoid `-1`: on vLLM 0.34 and later, it makes the extensible KV cache reserve memory for full-vocabulary prompt logprobs.

> [!WARNING]
> `trl vllm-serve` is deprecated: it now only builds this command and runs vLLM's server. It prints the exact `vllm serve` command it runs, so you can copy it and drop the wrapper.

### 💆🏻‍♀️ What's the best distributed setup?

Scale generation with `--tensor-parallel-size`. Data parallelism no longer helps dense models: since [vLLM PR #30739](https://github.com/vllm-project/vllm/pull/30739) (released in `0.14.0`), offline data parallel scaling for non-MoE models is not supported.

### vLLM with Transformers backend

vLLM can use the **Transformers backend** for model implementations, which works for both LLMs and VLMs.
To enable this, set `vllm_model_impl="transformers"` in your configuration or pass it via the command-line argument.

For more details, check out [vLLM Transformers Backend](https://blog.vllm.ai/2025/04/11/transformers-backend.html).

Example:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-VL-3B-Instruct --gpu-memory-utilization 0.9 \
    --tensor-parallel-size 1 --port 8000 --enforce-eager --model-impl transformers \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs \
    --enable-scale-out  # vLLM 0.30.0 and later, drop on earlier versions
```

### Modes of using vLLM during training

TRL supports **two modes** for integrating vLLM during training: **colocate mode** (default) and **server mode**.

#### Colocate mode

In **colocate mode**, vLLM runs inside the trainer process and shares GPU memory with the training model.
This avoids launching a separate server and can improve GPU utilization, but may lead to memory contention on the training GPUs. This is the default mode.

Example configuration:

<hfoptions id="vllm examples">
<hfoption id="GRPO">

```python
from trl import GRPOConfig

training_args = GRPOConfig(
    ...,
    use_vllm=True,  # vllm_mode="colocate" by default
)
```

</hfoption>
<hfoption id="OnlineDPO">

```python
from trl.experimental.online_dpo import OnlineDPOConfig

training_args = OnlineDPOConfig(
    ...,
    use_vllm=True,  # vllm_mode="colocate" by default
)
```

</hfoption>
<hfoption id="RLOO">

```python
from trl import RLOOConfig

training_args = RLOOConfig(
    ...,
    use_vllm=True,  # vllm_mode="colocate" by default
)
```

</hfoption>
</hfoptions>

#### Server mode

In **server mode**, vLLM runs as a separate process on dedicated GPUs and communicates with the trainer via HTTP.
This setup is ideal if you have GPUs dedicated to inference.

Example configuration:

<hfoptions id="vllm examples">
<hfoption id="GRPO">

```python
from trl import GRPOConfig

training_args = GRPOConfig(
    ...,
    use_vllm=True,
    vllm_mode="server",
)
```

</hfoption>
<hfoption id="OnlineDPO">

```python
from trl.experimental.online_dpo import OnlineDPOConfig

training_args = OnlineDPOConfig(
    ...,
    use_vllm=True,
    vllm_mode="server",
)
```

</hfoption>
<hfoption id="RLOO">

```python
from trl import RLOOConfig

training_args = RLOOConfig(
    ...,
    use_vllm=True,
    vllm_mode="server",
)
```

</hfoption>
</hfoptions>

> [!WARNING]
> Check the documentation of the trainer you are using for specific details on vLLM usage and parameters.

> [!WARNING]
> To reduce GPU memory usage when running vLLM, consider [enabling vLLM sleep mode](reducing_memory_usage#vllm-sleep-mode).

### Syncing only the LoRA adapter in server mode

When you train a LoRA adapter in server mode, the trainer merges it into the base model and sends the full merged weights at every sync. Start the vLLM server with `--enable-lora` and it loads only the adapter instead, which keeps the merged copy of the weights off the trainer's GPUs:

```sh
VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 vllm serve Qwen/Qwen2.5-7B \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs \
    --max-logprobs -1 \
    --enable-lora \
    --max-lora-rank 16 \
    --max-loras 2
```

`--max-lora-rank` must be one of `1, 8, 16, 32, 64, 128, 256, 320, 512`, and at least the adapter's rank. `--max-loras` must be at least `2`, since each sync loads the new adapter before it unloads the previous one. The trainer checks both when it starts. vLLM loads adapters from disk, so the trainer writes each one under `<output_dir>/.vllm_lora/`, which the server must be able to read.

The trainer syncs the merged weights instead, with a warning, when the server runs without `--enable-lora` or with `--data-parallel-size` above 1, or when vLLM can't serve the adapter as is (for example with `modules_to_save` or DoRA).

> [!TIP]
> Adapter sync saves trainer memory, not time: vLLM generates more slowly when it serves a LoRA adapter, and the merged sync is already fast.
