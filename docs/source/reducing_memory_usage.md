# Reducing Memory Usage

Training workflows can often be optimized to **reduce memory consumption**, and TRL provides several built-in features to help achieve this.

Below, we outline these techniques and recommend experimenting with different combinations to figure out which configuration works best for your specific setup.

Each method includes examples for the supported trainers. If you're unsure whether a technique is compatible with your trainer, please take a look at the corresponding trainer documentation.

For additional strategies, such as **activation checkpointing**, which is supported across all trainers, see the [`transformers` optimization guide](https://huggingface.co/docs/transformers/optimization_overview).

## Truncation

Sequence lengths in the dataset can vary widely. When data is batched, sequences are padded to match the longest one in the batch, which can cause high memory usage, even if most sequences are relatively short.

![Truncation prompt-completion](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/why_you_should_truncate.png)

To reduce memory usage, it's important to truncate sequences to a reasonable length. While TRL trainers truncate sequences by default, you may want to adjust the default truncation length to better align with your specific use case.

<hfoptions id="truncation">
<hfoption id="DPO">

DPO truncation is controlled via `max_length`, which truncates the combined prompt+completion sequence.

![DPO truncation](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/truncation_prompt_completion.png)

To set the truncation parameter, use the following code snippet:

```python
from trl import DPOConfig

training_args = DPOConfig(..., max_length=...)
```

> [!WARNING]
> The legacy `max_prompt_length` and `max_completion_length` parameters are now removed; instead, filter or pre-truncate overlong prompts/completions in your dataset before training.

</hfoption>
<hfoption id="SFT">

SFT truncation is applied to the input sequence via the `max_length` parameter.

![Truncation input ids](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/truncation_input_ids.png)

To set the truncation parameter, use the following code snippet:

```python
from trl import SFTConfig

training_args = SFTConfig(..., max_length=...)
```

</hfoption>
</hfoptions>

### How to choose the `max_length` value?

If `max_length` is too small, a significant portion of your tokens will be discarded and won't contribute to training. If it's too large, memory usage can spike, potentially leading to out-of-memory (OOM) errors. Without packing or padding-free, a large `max_length` may also result in inefficient training, as many tokens will be padding.

To help you choose an appropriate value, we provide a utility to visualize the sequence length distribution in your dataset.

<iframe src="https://trl-lib-dataset-length-profiler.hf.space" frameborder="0" width="100%" height="1000"></iframe>

## Packing

> [!TIP]
> This technique is available only for **SFT** training and setups that use **FlashAttention** (or its variants).

[Truncation](#truncation) has several drawbacks:

1. **Loss of information**: Important tokens at the end of sequences may be discarded.
2. **Choosing truncation length**: Too short loses data; too long reduces efficiency.

Packing mitigates these issues by grouping multiple sequences into the same training row, filling each row up to `max_length`.

![Packing](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/packing_3.png)

TRL implements packing using **Best-Fit Decreasing (BFD)** bin packing, which groups sequences efficiently while minimizing padding. When a sequence exceeds `max_length`, different strategies determine how the overflow tokens are handled.

TRL supports three strategies:

- `"bfd"` (default): Uses **Best-Fit Decreasing packing**. If a sequence exceeds `max_length`, the overflow tokens are discarded.

- `"bfd_split"`: Uses **Best-Fit Decreasing packing**, but long sequences are split into chunks ≤ `max_length` before packing. This preserves all tokens and follows the approach proposed in [Fewer Truncations Improve Language Modeling](https://huggingface.co/papers/2404.10830).

- `"wrapped"`: All tokens are concatenated into a stream and split into fixed-length blocks. This minimizes padding but may mix unrelated examples. This strategy corresponds to the *concatenate-then-split* preprocessing described in the literature (e.g., [Fewer Truncations Improve Language Modeling](https://huggingface.co/papers/2404.10830)). It has the downside of breaking sequence continuity for a large fraction of the dataset, which hurts performance, as discussed in the [Qwen3-Coder-Next Technical Report](https://huggingface.co/papers/2603.00729).

> [!NOTE]
> If all sequences are shorter than `max_length`, **`bfd` and `bfd_split` behave identically**, since no truncation or splitting is required.

```python
from trl import SFTConfig

training_args = SFTConfig(
    ...,
    packing=True,
    packing_strategy="bfd",
    max_length=512,
)
```

## PEFT for parameter-efficient fine-tuning

Parameter-Efficient Fine-Tuning (PEFT) methods like LoRA are among the most effective techniques for reducing memory usage during training. Instead of training all model parameters, PEFT methods train only a small number of adapter parameters, significantly reducing memory requirements and enabling fine-tuning of larger models on limited hardware.

For comprehensive details on using PEFT with TRL, including various adapter methods, quantization options, and advanced configurations, see [PEFT Integration](peft_integration).

To use PEFT for reducing memory usage:

```python
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTTrainer

dataset = load_dataset("trl-lib/Capybara", split="train")

peft_config = LoraConfig()

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-0.5B",
    train_dataset=dataset,
    peft_config=peft_config,
)
```

PEFT can be combined with other memory reduction techniques such as quantization (4-bit or 8-bit) for even greater memory savings. See [PEFT Integration](peft_integration) for quantization examples.

## Padding-free

Padding-free batching is an alternative approach for reducing memory usage. In this method, a batch is first sampled and then flattened into a single sequence, avoiding padding. Unlike packing, which can result in incomplete sequences by combining parts of different samples, padding-free batching ensures that all sequences remain complete and intact.

![Padding-free](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/padding-free.png)

<hfoptions id="padding-free">
<hfoption id="DPO">

> [!WARNING]
> Padding-free is temporarily unavailable in [`DPOTrainer`]: since the DPO refactor, setting `padding_free=True` warns and falls back to standard padding. It is planned to return in a future update.

```python
from trl import DPOConfig

training_args = DPOConfig(..., padding_free=True, model_init_kwargs={"attn_implementation": "kernels-community/flash-attn2"})
```

</hfoption>
<hfoption id="SFT">

```python
from trl import SFTConfig

training_args = SFTConfig(..., padding_free=True, model_init_kwargs={"attn_implementation": "kernels-community/flash-attn2"})
```

</hfoption>
</hfoptions>

## Activation offloading

Activation offloading is a memory efficiency technique that reduces GPU VRAM usage by temporarily moving activation tensors to CPU RAM during the forward pass and bringing them back only when needed for the backward pass. This significantly reduces peak memory usage at the cost of slightly increased training time.

To enable activation offloading in your SFT training configuration:

```python
from trl import SFTConfig

training_args = SFTConfig(..., activation_offloading=True)
```

Under the hood, activation offloading implements PyTorch's [`saved_tensors_hooks`](https://pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html#hooks-for-autograd-saved-tensors) to intercept activations during the forward pass. It intelligently manages which tensors to offload based on size and context, avoiding offloading output tensors that would be inefficient. For performance optimization, it can, via a flag (which is true by default), use CUDA streams to overlap computation with CPU-GPU transfers.

## Teacher CPU offloading

In [`DistillationTrainer`], the frozen teacher often takes more GPU memory than the student. Set `teacher_cpu_offload=True` to keep its weights in CPU memory and move each transformer block to the GPU only for its forward:

```python
from trl import DistillationConfig

training_args = DistillationConfig(
    ...,
    teacher_cpu_offload=True,
    teacher_model_init_kwargs={"dtype": "bfloat16"},
)
```

It works on a single GPU, with DDP, and with DeepSpeed ZeRO. With DeepSpeed, ZeRO only applies to the student: the teacher stays whole in CPU memory.

With several GPUs, the processes of a node share a single CPU copy of the teacher.

Offloading saves GPU memory, but its effect on speed depends on the setup:

- Single GPU, DDP, ZeRO-1 and ZeRO-2: each step is slower, because the weights are copied to the GPU on every teacher forward. But the copy takes the same time whatever the batch size and sequence length, so its relative cost is lower with large batches and long sequences.
- ZeRO-3: the step time is about the same, likely because the teacher weights have to be fetched on every forward in both cases: from the other GPUs without offloading, and from the CPU with it.

Limitations:

- An instantiated teacher can only be used once, because Accelerate's `cpu_offload` replaces its weights with empty `meta` tensors. Use the model ID to pass the same teacher to several trainers:

  ```python
  # Recommended: each trainer loads the teacher again
  DistillationTrainer(..., teacher_model="Qwen/Qwen3-8B")
  DistillationTrainer(..., teacher_model="Qwen/Qwen3-8B")

  # An instantiated teacher works once, then raises an error
  teacher = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B")
  DistillationTrainer(..., teacher_model=teacher)
  DistillationTrainer(..., teacher_model=teacher)  # ValueError
  ```

- FSDP is not supported yet, and is left for future work.
- Two kinds of teachers are not supported, because Accelerate's `cpu_offload` leaves the weights on the `meta` device (no data) between forwards:
  - Idefics3: its forward moves the inputs to `self.device`, which is then `meta`, so their values are lost.
  - 4-bit bitsandbytes: the quantization state is moved to `meta` along with the weights, and Accelerate does not restore it.
- Offloading does not reduce the CPU memory peak while loading, because each process loads its own copy of the teacher before moving it to the shared one. The teacher takes up to (GPUs per node) x (teacher size) at the peak, and only one copy afterwards. With Qwen3-4B (8GB) on 2 GPUs (ZeRO-2), the total peak was about 22GB with and without offloading.

## Padding sequences to a multiple

> [!TIP]
> This technique is supported for **SFT**, **DPO**, **KTO**, **Reward**, **GRPO**, **RLOO** and **Distillation** trainers.

When enabled, this option ensures that all sequences are **padded to a multiple** of the specified value.  
This can improve computational efficiency on some hardware by aligning sequence lengths to memory-friendly boundaries.
The default, `"auto"`, pads to a multiple of 128 on Neuron (AWS Trainium) and with SDPA attention on H100 and B200 GPUs, and does not pad elsewhere.

<hfoptions id="pad_to_multiple_of">
<hfoption id="SFT">

```python
from trl import SFTConfig

training_args = SFTConfig(..., pad_to_multiple_of=2048)
```

</hfoption>
<hfoption id="Reward">

```python
from trl import RewardConfig

training_args = RewardConfig(..., pad_to_multiple_of=2048)
```

</hfoption>
</hfoptions>

## PyTorch caching allocator

On long runs, especially online RL (GRPO, RLOO), GPU memory can fragment. Setting [`expandable_segments:True`](https://docs.pytorch.org/docs/stable/notes/cuda.html) lets PyTorch's caching allocator grow existing segments instead, which reduces the gap between allocated and reserved memory:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTORCH_ALLOC_CONF=expandable_segments:True  # canonical name since PyTorch 2.10
```

> [!WARNING]
> With vLLM sleep mode (`vllm_enable_sleep_mode=True`), vLLM only reads `PYTORCH_CUDA_ALLOC_CONF` to work around this setting, so don't set only `PYTORCH_ALLOC_CONF`.

## cuDNN attention on H100 and B200 GPUs

On GPUs with compute capability 9.x or 10.x (H100, H200, B200, B300), PyTorch runs `attn_implementation="sdpa"` with cuDNN by default. cuDNN keeps a few megabytes of host memory for every new sequence length and never frees them ([pytorch/pytorch#202607](https://github.com/pytorch/pytorch/issues/202607)), so host memory keeps growing when sequence lengths vary. In training, the default [`pad_to_multiple_of="auto"`](#padding-sequences-to-a-multiple) pads to a multiple of 128 on these GPUs, which bounds the number of lengths. Generation with transformers still sees a new length at every step: make PyTorch prefer another attention backend:

```bash
export TORCH_CUDNN_SDPA_DEPRIORITIZED=1
```

## Disabling model gathering for generation in online methods

When using DeepSpeed ZeRO-3, model weights are sharded across multiple GPUs. Online methods involve generating completions from the model as part of the training process. During this step, the model weights are temporarily gathered on a single GPU for generation. For very large models, this gathering can lead to OOM errors, as described in this issue: [#2250](https://github.com/huggingface/trl/issues/2250#issue-2598304204).

If you encounter this issue, you can disable the gathering of model weights for generation by setting the following parameter:

<hfoptions id="ds3_gather_for_generation">
<hfoption id="GRPO">

```python
from trl import GRPOConfig

training_args = GRPOConfig(..., ds3_gather_for_generation=False)
```

</hfoption>
<hfoption id="RLOO">

```python
from trl import RLOOConfig

training_args = RLOOConfig(..., ds3_gather_for_generation=False)
```

</hfoption>
</hfoptions>

This adjustment prevents model weights from being gathered, avoiding OOM errors, but it may result in slower generation speeds.

## vLLM sleep mode

When using **vLLM** as the generation backend for online training methods, you can enable _sleep mode_ to offload vLLM parameters and cache to CPU RAM during the optimization step and reload them back to GPU VRAM when needed for weight synchronization and generation.

<hfoptions id="vllm_sleep">
<hfoption id="GRPO">

```python
from trl import GRPOConfig

training_args = GRPOConfig(..., vllm_enable_sleep_mode=True)
```

</hfoption>
<hfoption id="RLOO">

```python
from trl import RLOOConfig

training_args = RLOOConfig(..., vllm_enable_sleep_mode=True)
```

</hfoption>
</hfoptions>

Offloading the vLLM weights and cache helps keep GPU memory usage low, which can be particularly beneficial when training large models or using limited GPU resources. However, waking the vLLM engine from sleep mode introduces some host–device transfer latency, which may slightly impact training speed.

## Activation checkpointing

Activation checkpointing trades compute for memory by not storing all intermediate activations during the forward pass, recomputing them during the backward pass instead.

```python
from trl import SFTConfig

training_args = SFTConfig(..., activation_checkpointing=True)
```

> [!NOTE]
> Activation checkpointing is enabled by default in all trainers to optimize memory usage. You can disable it by setting `activation_checkpointing=False` if needed.

### Selective activation checkpointing

With [`SFTTrainer`], you can save the attention output during the forward pass instead of recomputing it in the backward pass. This recovers most of the checkpointing slowdown at long context, for one extra hidden-state-sized tensor per layer. It forces non-reentrant checkpointing.

```python
from trl import SFTConfig

training_args = SFTConfig(
    ...,
    activation_checkpointing=True,
    activation_checkpointing_kwargs={"selective": True},
)
```

For more memory optimization techniques, see the [Transformers Performance Guide](https://huggingface.co/docs/transformers/perf_train_gpu_one#gradient-checkpointing).
