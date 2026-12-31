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

"""vLLM-based generation backend for TRL trainers."""

import atexit
import logging
import math
import os
import shutil
from contextlib import nullcontext
from fnmatch import fnmatchcase
from functools import cached_property
from typing import TYPE_CHECKING

import torch
import transformers
from accelerate.utils import broadcast_object_list, gather_object, is_peft_model
from packaging.version import Version
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor
from transformers import (
    AutoConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    is_bitsandbytes_available,
)
from transformers.utils import (
    is_peft_available,
    is_torch_mlu_available,
    is_torch_mps_available,
    is_torch_npu_available,
    is_torch_xpu_available,
)

from ..distributed import DistributedBackend
from ..extras.profiling import ProfilingContext
from ..import_utils import is_vllm_available
from ..trainer.utils import ensure_master_addr_port
from .vllm_client import VLLMClient


if is_peft_available():
    from peft import LoraConfig
    from peft.tuners.lora import LoraLayer, ParamWrapper
    from peft.tuners.tuners_utils import BaseTunerLayer
    from peft.utils import ModulesToSaveWrapper

if is_vllm_available():
    from vllm import LLM, RequestOutput, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from vllm.utils.network_utils import get_ip

if is_vllm_available(min_version="0.33.0"):
    from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource
    from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient
    from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo, NCCLTrainerWeightTransferEngine

    class _TrainerWeightSource(WeightSource):
        """The weights of the trainer, as vLLM's trainer-side engines read them."""

        def __init__(self, iter_named_params, preserved):
            self._iter_named_params = iter_named_params
            self._preserved = preserved  # patterns of the weights that the server keeps, left out of each update

        def _iter_sent_params(self):
            for name, param in self._iter_named_params():
                if not any(fnmatchcase(name, pattern) for pattern in self._preserved):
                    yield name, param

        @cached_property
        def metadata(self):
            return [ParamMeta(name, param.dtype, tuple(param.shape)) for name, param in self._iter_sent_params()]

        def iter_full(self):
            # A tensor's dtype can change after its metadata is collected (bitsandbytes casts the biases of a 4-bit
            # layer to the compute dtype in the first forward pass)
            for meta, (name, param) in zip(self.metadata, self._iter_sent_params(), strict=True):
                yield name, param.to(meta.dtype)


if is_vllm_available(min_version="0.36.0"):
    from vllm.distributed.weight_transfer.clients import LLMWeightSyncClient
    from vllm.distributed.weight_transfer.inproc_engine import InprocTrainerInitInfo, InprocTrainerWeightTransferEngine


logger = logging.getLogger(__name__)


def empty_cache() -> None:
    """Empties the cache of the available torch device.

    This function checks for the availability of different torch devices (CUDA, MLU, MPS, NPU, XPU) and empties the
    cache of the first available device it finds.

    If none of the specific devices are available, it defaults to emptying the CUDA cache.
    """
    if is_torch_mlu_available():
        torch.mlu.empty_cache()
    elif is_torch_mps_available():
        torch.mps.empty_cache()
    elif is_torch_npu_available():
        torch.npu.empty_cache()
    elif is_torch_xpu_available():
        torch.xpu.empty_cache()
    else:
        torch.cuda.empty_cache()


def extract_logprobs(all_outputs: list["RequestOutput"]):
    """
    Extract logprobs and token IDs from vLLM generation outputs.

    Returns logprobs and token IDs sorted by rank (most probable first). Each returned list has shape (num_sequences,
    seq_len, num_logprobs), where num_logprobs is determined by the `logprobs` parameter passed to vLLM (1 when
    `logprobs=0`, up to N+1 when `logprobs=N`). NaN logprob values are replaced with `None`.

    Args:
        all_outputs (list of `RequestOutput`):
            List of vLLM `RequestOutput` objects from generation.

    Returns:
        Tuple of (logprobs, logprob_token_ids), each of shape (num_sequences, seq_len, num_logprobs).
    """
    all_logprobs = []
    all_token_ids = []
    for outputs in all_outputs:
        for output in outputs.outputs:
            if output.logprobs is None:
                return None, None
            seq_logprobs = []
            seq_token_ids = []
            for lp in output.logprobs:
                sorted_items = sorted(lp.items(), key=lambda x: x[1].rank)
                seq_token_ids.append([token_id for token_id, _ in sorted_items])
                seq_logprobs.append([None if math.isnan(item.logprob) else item.logprob for _, item in sorted_items])
            all_logprobs.append(seq_logprobs)
            all_token_ids.append(seq_token_ids)
    return all_logprobs, all_token_ids


@torch.no_grad()
def _merge_lora(module: "LoraLayer", weight: torch.Tensor) -> torch.Tensor:
    """
    Merge the active adapters of a LoRA layer into the weight it adapts, out of place.

    The training model is left untouched: merging into it and unmerging after the sync leaves rounding errors in the
    frozen weight (#7423), and the unmerge can land before vLLM has read the merged weight (#8003).

    Args:
        module ([`~peft.tuners.lora.LoraLayer`]):
            LoRA layer whose active adapters are merged.
        weight (`torch.Tensor`):
            Weight adapted by `module`, dequantized if it is quantized.

    Returns:
        `torch.Tensor`:
            Merged weight, in the dtype of `weight`.
    """
    merged = weight
    for adapter in module.active_adapters:
        if adapter in module.lora_variant:  # e.g., DoRA
            merged = module.lora_variant[adapter].merge_safe(module, adapter, merged)
        elif adapter in module.lora_A or adapter in module.lora_embedding_A:
            merged = merged + module.get_delta_weight(adapter)
    return merged.to(weight.dtype)


if TYPE_CHECKING:
    from accelerate import Accelerator
    from peft import PeftModel


if is_bitsandbytes_available():
    import bitsandbytes as bnb


VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)


def round_lora_rank(adapter_rank: int) -> int:
    """
    Round a LoRA rank up to the smallest `max_lora_rank` vLLM accepts.

    `max_lora_rank` is a capacity bound rather than the served rank, so an `r=4` adapter is served correctly under `8`.

    Args:
        adapter_rank (`int`):
            Rank of the adapter to serve.

    Returns:
        `int`:
            Smallest value in `VLLM_LORA_RANKS` greater than or equal to `adapter_rank`.

    Examples:

    ```python
    >>> round_lora_rank(4)
    8
    ```
    """
    for rank in VLLM_LORA_RANKS:
        if rank >= adapter_rank:
            return rank
    raise ValueError(
        f"LoRA rank {adapter_rank} is larger than the largest rank vLLM can serve ({VLLM_LORA_RANKS[-1]}). Lower `r` "
        f"(and `rank_pattern`) to sync the adapter to vLLM, or sync merged weights instead."
    )


def validate_lora_for_vllm_sync(model: "PeftModel") -> "LoraConfig":
    """
    Return the active adapter's config, checking it can be served as a plain vLLM LoRA adapter.

    vLLM's LoRA manager only knows about `lora_A` / `lora_B` deltas on a fixed set of linear layers. Anything else a
    PEFT config can express — fully-trained modules, DoRA magnitudes, trained biases, fused-MoE parameter LoRA — has no
    home in the adapter checkpoint vLLM loads, and is silently ignored (or worse, misread) at serving time. Every such
    config is rejected here so the caller can fall back to syncing merged weights, which handles all of them.

    Args:
        model ([`~peft.PeftModel`]):
            PEFT model whose active adapter is checked.

    Returns:
        [`~peft.LoraConfig`]:
            Config of the single active adapter.
    """
    if len(model.active_adapters) != 1:
        raise ValueError(
            f"Adapter-only vLLM sync serves a single adapter, but {len(model.active_adapters)} are active "
            f"({model.active_adapters}). Activate one adapter, or sync merged weights instead."
        )
    peft_config = model.peft_config[model.active_adapters[0]]
    if not isinstance(peft_config, LoraConfig):
        raise ValueError(
            f"Adapter-only vLLM sync supports LoRA adapters only, got `{type(peft_config).__name__}`. Sync merged "
            f"weights instead."
        )
    if peft_config.modules_to_save:
        raise ValueError(
            f"`modules_to_save={peft_config.modules_to_save}` cannot ride in a LoRA adapter: those modules are "
            f"fully trained, not a low-rank delta, so vLLM would keep serving the base checkpoint's copy. Sync "
            f"merged weights instead."
        )
    if peft_config.use_dora:
        raise ValueError(
            "DoRA adapters are not servable by vLLM: the magnitude vector has no slot in the adapter format. Sync "
            "merged weights instead."
        )
    if peft_config.bias != "none":
        raise ValueError(
            f"`bias='{peft_config.bias}'` trains bias terms, which are not part of a LoRA adapter and would be "
            f"dropped on the way to vLLM. Use `bias='none'`, or sync merged weights instead."
        )
    if peft_config.target_parameters:
        raise ValueError(
            f"`target_parameters={peft_config.target_parameters}` (fused-MoE parameter LoRA) needs the adapter to be "
            f"declared with `is_3d_lora_weight=True` against a server started with "
            f"`--enable-mixed-moe-lora-format`. vLLM does not inspect the checkpoint, so a wrong declaration loads "
            f"the weights into the wrong stacked buffers and silently produces garbage. Sync merged weights instead."
        )
    embeddings = [model.get_input_embeddings(), model.get_output_embeddings()]
    if any(isinstance(m, BaseTunerLayer) for m in embeddings):
        raise ValueError(
            f"`target_modules={peft_config.target_modules}` targets the head or the embeddings. vLLM restricts LoRA "
            f"on those layers and drops the head delta from `prompt_logprobs` entirely "
            f"(https://github.com/vllm-project/vllm/issues/51594), so the trainer and the server would disagree on "
            f"every logprob. Sync merged weights instead."
        )
    base_model = model.get_base_model()
    text_config = base_model.config.get_text_config()
    if text_config is not base_model.config:
        # The text model is located through the text config, since module names differ across architectures
        # (`model.language_model` for Qwen-VL and Gemma 3, `model.text_model` for SmolVLM).
        text_model = next(
            module
            for module in base_model.modules()
            if isinstance(module, PreTrainedModel) and module is not base_model and module.config is text_config
        )
        text_params = {id(param) for param in text_model.parameters()}
        if any(param.requires_grad and id(param) not in text_params for param in base_model.parameters()):
            raise ValueError(
                f"`target_modules={peft_config.target_modules}` trains LoRA layers outside the text model. vLLM "
                f"applies an adapter to the text model only by default and silently drops the other deltas, so the "
                f"trainer and the server would disagree on the logprobs of prompts with images. Sync merged weights "
                f"instead."
            )
    return peft_config


def save_lora_adapter(model: "PeftModel", accelerator: "Accelerator", adapter_name: str, dest_dir: str) -> None:
    """
    Save one PEFT adapter to `dest_dir`, gathering sharded parameters as needed.

    This is a collective: every process must call it, not only the main one, because materializing a sharded parameter
    all-gathers across ranks.

    `dest_dir` is named after the adapter and holds `adapter_config.json` at its root, the layout vLLM's filesystem
    LoRA resolver expects when it serves `<cache_dir>/<adapter_name>`. It is published with an atomic rename, so a
    server reading it over a shared filesystem never observes a half-flushed adapter.

    Args:
        model ([`~peft.PeftModel`]):
            PEFT model holding the adapter.
        accelerator ([`~accelerate.Accelerator`]):
            Accelerator whose device sharded parameters are gathered on.
        adapter_name (`str`):
            Name of the adapter to save.
        dest_dir (`str`):
            Directory the adapter is published to. Replaced if it already exists.
    """
    state_dict = {
        name: param for name, param in model.state_dict().items() if "lora_" in name and f".{adapter_name}." in name
    }
    materialized = {}
    for name, param in state_dict.items():
        # With `fsdp_offload_params`, the local shard lives on CPU; the all-gather needs it on device.
        if param.is_cpu:
            param = param.to(accelerator.device)
        if isinstance(param, DTensor):  # FSDP2
            param = param.full_tensor()
        materialized[name] = param.detach().cpu()

    if not accelerator.is_main_process:
        return
    # Staged under a dot-prefixed name: `dest_dir`'s parent is an adapter namespace, so a plain `<name>.tmp` sibling
    # would be a half-written adapter sitting in it, and a crash mid-save would leak one there permanently.
    tmp_dir = os.path.join(os.path.dirname(dest_dir), f".{os.path.basename(dest_dir)}.tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    # `materialized` holds only adapter weights, so `save_embedding_layers="auto"` has nothing to add, but it resolves
    # itself by asking the Hub whether the base model's vocabulary was resized, on every sync.
    model.save_pretrained(
        tmp_dir,
        selected_adapters=[adapter_name],
        state_dict=materialized,
        safe_serialization=True,
        save_embedding_layers=False,
    )
    # PEFT nests every adapter but `"default"` in a subdirectory, while vLLM expects `adapter_config.json` at the root
    # of the path it is handed.
    saved_dir = tmp_dir if adapter_name == "default" else os.path.join(tmp_dir, adapter_name)
    shutil.rmtree(dest_dir, ignore_errors=True)
    os.rename(saved_dir, dest_dir)  # atomic within one filesystem
    shutil.rmtree(tmp_dir, ignore_errors=True)


def select_adapter_sync(server_info: dict, model: "PeftModel", max_staleness: int) -> bool:
    """
    Decide whether weight syncs push the adapter alone instead of merged base weights.

    A pure function of what the server reported and what is about to be trained, so it can be tested with the dict
    `/server_info` returns rather than with a server. Anything vLLM's adapter format cannot express falls back to the
    merged path with a warning. A server that is merely misconfigured — too low a rank, too few adapter slots — raises
    instead, rather than silently syncing 100x the bytes its launch line asked for.

    Args:
        server_info (`dict`):
            The server's resolved `vllm_config`, as returned by [`VLLMClient.get_server_info`]. Only `lora_config` and
            `parallel_config.data_parallel_size` are read.
        model ([`~peft.PeftModel`]):
            The PEFT-wrapped model about to be trained.
        max_staleness (`int`):
            How many policy versions back a request may still name, which sets how many adapters the server must hold
            at once.

    Returns:
        `bool`:
            Whether syncs should push only the adapter.
    """
    # `lora_config` is `None` unless the server was started with `--enable-lora`, making it the capability probe.
    server_lora_config = server_info["lora_config"]
    if server_lora_config is None:
        logger.warning(
            "Training a PEFT model against a vLLM server started without `--enable-lora`: every weight sync has "
            "to merge the adapter into the base model and push the full weights. Restart the server with "
            "`--enable-lora --max-lora-rank <r>` and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` in its environment to "
            "push only the adapter instead (~1% of the bytes)."
        )
        return False

    # `/v1/load_lora_adapter` reaches only the data-parallel replica that answered it, leaving the others on
    # the base model. The merged path has no such problem, so hand data-parallel servers to it.
    if server_info["parallel_config"]["data_parallel_size"] > 1:
        logger.warning(
            "Falling back to merged-weight vLLM sync: the server runs with `--data-parallel-size > 1`, where a "
            "loaded adapter reaches only the replica that received the request."
        )
        return False

    try:
        peft_config = validate_lora_for_vllm_sync(model)
    except ValueError as error:
        logger.warning(f"Falling back to merged-weight vLLM sync. {error}")
        return False

    # `rank_pattern` can lift individual modules above the base `r`.
    adapter_rank = max([peft_config.r, *peft_config.rank_pattern.values()])
    if server_lora_config["max_lora_rank"] < adapter_rank:
        raise ValueError(
            f"The adapter has rank {adapter_rank}, but the vLLM server was started with `--max-lora-rank "
            f"{server_lora_config['max_lora_rank']}`. Restart it with `--max-lora-rank "
            f"{round_lora_rank(adapter_rank)}`."
        )
    # `max_staleness` bounds how many policies back a sample may still be consumed from, so `max_staleness + 1`
    # adapters can be named by in-flight requests at once. Each sync loads the new version before unloading the one
    # that just fell out of that window, so the server briefly holds one more — and vLLM does not reject the extra
    # load, it silently evicts the oldest still-servable adapter.
    min_loras = max_staleness + 2
    if server_lora_config["max_loras"] < min_loras:
        raise ValueError(
            f"The vLLM server was started with `--max-loras {server_lora_config['max_loras']}`, but "
            f"`max_staleness={max_staleness}` lets requests still name {min_loras - 1} distinct policy "
            f"versions, and each sync loads the next one before unloading the oldest. Restart the server with "
            f"`--max-loras {min_loras}`, or lower `max_staleness`."
        )
    return True


class VLLMGeneration:
    """Handles vLLM-based generation for trainers.

    Extracts all vLLM-specific logic (initialization, generation, weight sync) from trainers into a separate, testable
    class.

    Args:
        model ([`~transformers.PreTrainedModel`] or [`~peft.PeftModel`]):
            Model to use for generation.
        accelerator ([`~accelerate.Accelerator`]):
            Accelerator for distributed training.
        processing_class ([`~transformers.PreTrainedTokenizerBase`] or [`~transformers.ProcessorMixin`]):
            Tokenizer or processor for the model.

        > Parameters for vLLM:

        mode (`str`, *optional*, defaults to `"colocate"`):
            vLLM mode. Must be one of `"colocate"` or `"server"`.

            - `"colocate"`: vLLM will run in the same process and share the training GPUs. This avoids the need for a
              separate server but may cause resource contention with training.
            - `"server"`: The trainer will send generation requests to a separate vLLM server. Make sure a vLLM server
              is running (start with `vllm serve`).

        structured_outputs_regex (`str`, *optional*):
            Regex for vLLM structured outputs. If `None` (default), structured outputs is disabled.

        > Parameters for "server" vLLM mode:

        server_base_url (`str`, *optional*):
            Base URL for the vLLM server (e.g., `"http://localhost:8000"`). If provided, `server_host` and
            `server_port` are ignored.
        server_host (`str`, *optional*, defaults to `"0.0.0.0"`):
            Host of the vLLM server to connect to. Ignored if `server_base_url` is provided.
        server_port (`int`, *optional*, defaults to `8000`):
            Port of the vLLM server to connect to. Ignored if `server_base_url` is provided.
        server_timeout (`float`, *optional*, defaults to `240.0`):
            Total timeout duration in seconds to wait for the vLLM server to be up. If the server is not up after the
            timeout, a `ConnectionError` is raised.
        group_port (`int`, *optional*, defaults to `51216`):
            Port number for the weight update group. This is used to communicate with the vLLM server. Unless the port
            is occupied, there is no need to change it.
        lora_sync_output_dir (`str`, *optional*, defaults to `"."`):
            Directory under which the LoRA adapter is saved for the vLLM server to load, when the server was started
            with `--enable-lora` and only the adapter is synced. The server must be able to read it.

        > Parameters for "colocate" vLLM mode:

        tensor_parallel_size (`int`, *optional*, defaults to `1`):
            The number of GPUs to use for distributed execution with tensor parallelism. This setting only applies when
            `mode` is set to `"colocate"`. If you are using `mode="server"`, this parameter must be passed separately
            when launching the vLLM server via the `--vllm_tensor_parallel_size` flag.
        gpu_memory_utilization (`float`, *optional*, defaults to `0.9`):
            Ratio (between 0 and 1) of GPU memory to reserve for the model weights, activations, and KV cache. Higher
            values will increase the KV cache size and thus improve the model's throughput. However, if the value is
            too high, it may cause out-of- memory (OOM) errors. This setting only applies when `mode` is set to
            `"colocate"`. If you are using `mode="server"`, this parameter must be passed separately when launching the
            vLLM server via the `--vllm_gpu_memory_utilization` flag.
        max_model_length (`int`, *optional*):
            Model context length (prompt and completion). Set it to at least the maximum prompt length in the dataset
            plus `max_completion_length`; if omitted, it is inferred from the model config.
        max_num_seqs (`int`, *optional*):
            Maximum number of sequences to process in parallel, effectively capping the batch size.
        enable_sleep_mode (`bool`, *optional*, defaults to `False`):
            Whether to enable sleep mode for the engine to offload weights/cache during the optimizer step. Keeps GPU
            memory usage low, but waking the engine adds host–device transfer latency.
        model_impl (`str`, *optional*, defaults to `"auto"`):
            Model implementation to use for vLLM.
            - "auto" will try to use the vLLM implementation, if it exists, and fall back to the Transformers
              implementation if no vLLM implementation is available.
            - "vllm" will use the vLLM model implementation.
            - "transformers" will use the Transformers model implementation.
            - "terratorch" will use the TerraTorch model implementation.
        trust_remote_code (`bool`, *optional*, defaults to `False`):
            Trust remote code (e.g., from Hugging Face) when downloading the model and tokenizer.

        > Parameters for generation:

        repetition_penalty (`float`, *optional*, defaults to `1.0`):
            Parameter for repetition penalty. It penalizes new tokens based on whether they appear in the prompt and
            the generated text so far. Values > 1 encourage the model to use new tokens, while values < 1 encourage the
            model to repeat tokens. Default `1.0` means no penalty.
        temperature (`float`, *optional*, defaults to `1.0`):
            Sampling temperature. It controls the randomness of the sampling. Lower values make the model more
            deterministic, while higher values make the model more random and increase diversity.
        top_p (`float`, *optional*, defaults to `1.0`):
            Top-p sampling parameter. It controls the cumulative probability of the top tokens to consider. Defaults to
            `1.0` to consider all tokens.
        top_k (`int`, *optional*, defaults to `0`):
            Top-k sampling parameter. It controls the number of top tokens to consider. Defaults to `0` to consider all
            tokens.
        min_p (`float` or `None`, *optional*, defaults to `0.0`):
            Min-p sampling parameter. It represents the minimum probability for a token to be considered, relative to
            the probability of the most likely token. Default `0.0` means min-p is disabled.
        max_completion_length (`int`, *optional*, defaults to `16`):
            Maximum number of tokens to generate for each prompt.
        logprobs (`int` or `None`, *optional*, defaults to `0`):
            Number of top logprobs to return per token. When 0 (default), only the sampled token's logprob is returned
            (inner dimension = 1). When N>0, returns up to N+1 logprobs sorted by descending probability, because vLLM
            always includes the sampled token's logprob alongside the top-N (the sampled token may or may not already
            be in the top-N).
        generation_kwargs (`dict`, *optional*):
            Additional generation parameters to pass to the vLLM `SamplingParams`. This can include parameters like
            `seed`, `frequency_penalty`, etc. If it contains keys that conflict with the other parameters, they will
            override them.
        return_sampling_mask (`bool`, *optional*, defaults to `False`):
            Whether to also return, for every sampled token, the set of tokens it was sampled from after top-k, top-p
            and min-p filtering. Requires vLLM >= 0.28 and `top_k > 0`, and in server mode a server started with
            `--return-sampling-mask` (and `--enable-scale-out` from vLLM 0.30).

    """

    def __init__(
        self,
        model: "PreTrainedModel | PeftModel",
        accelerator: "Accelerator",
        processing_class: PreTrainedTokenizerBase | ProcessorMixin,
        # vLLM configuration
        mode: str = "colocate",
        structured_outputs_regex: str | None = None,
        # Server mode configuration
        server_base_url: str | None = None,
        server_host: str = "0.0.0.0",
        server_port: int = 8000,
        server_timeout: float = 240.0,
        group_port: int = 51216,
        lora_sync_output_dir: str = ".",
        # Colocate mode configuration
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_model_length: int | None = None,
        max_num_seqs: int | None = None,
        enable_sleep_mode: bool = False,
        model_impl: str = "auto",
        trust_remote_code: bool = False,
        # Generation configuration
        repetition_penalty: float = 1.0,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float | None = 0.0,
        max_completion_length: int = 16,
        logprobs: int | None = 0,
        generation_kwargs: dict | None = None,
        return_sampling_mask: bool = False,
    ):
        self.model = model
        self.accelerator = accelerator
        self._dist = DistributedBackend(accelerator)
        self.processing_class = processing_class

        # vLLM configuration
        self.mode = mode
        self.structured_outputs_regex = structured_outputs_regex

        # Server mode configuration
        self.server_base_url = server_base_url
        self.server_host = server_host
        self.server_port = server_port
        self.group_port = group_port
        self.server_timeout = server_timeout
        # Adapter-only vLLM sync is derived from a PEFT model plus a server started with `--enable-lora`, rather
        # than configured. Rank 0 probes and broadcasts the answer in `_init_vllm`.
        self.lora_sync = False
        # Absolute: the path is resolved by the *server's* process, which has its own working directory and may not
        # be on this machine. vLLM reads a path it cannot resolve as a Hub repo id, failing deep inside the engine.
        self._lora_dir = os.path.abspath(os.path.join(lora_sync_output_dir, ".vllm_lora"))
        # Captured once, so a trainer that later activates another adapter does not ship that one as the policy.
        self._adapter_name = model.active_adapters[0] if is_peft_model(model) else None
        # Each sync loads the adapter under a new name, `trl-policy-v{N}`. `lora_name` is the one last loaded, which
        # generation requests name as their model.
        self.lora_name = None
        self._lora_version = 0

        # Colocate mode configuration
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_length = max_model_length
        self.max_num_seqs = max_num_seqs
        self.enable_sleep_mode = enable_sleep_mode
        self.model_impl = model_impl
        self.trust_remote_code = trust_remote_code

        # Generation configuration
        self.repetition_penalty = repetition_penalty
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.max_completion_length = max_completion_length
        self.logprobs = logprobs
        self.generation_kwargs = {}
        if isinstance(processing_class, ProcessorMixin):
            # A sampled image token would mismatch the image features; -100 is the lowest bias vLLM accepts
            self.generation_kwargs["logit_bias"] = {model.config.image_token_id: -100}
            # transformers<5.3.0 crashes when a completion ends with <|vision_start|> (see #8163)
            if Version(transformers.__version__) < Version("5.3.0") and model.config.model_type in (
                "qwen2_vl",
                "qwen2_5_vl",
                "qwen3_vl",
                "qwen3_vl_moe",
                "qwen3_5",
                "qwen3_5_moe",
                "paddleocr_vl",
            ):
                self.generation_kwargs["logit_bias"][model.config.vision_start_token_id] = -100
        self.generation_kwargs.update(generation_kwargs or {})
        self.return_sampling_mask = return_sampling_mask

        # Tensor names, dtypes and shapes streamed to the server on each weight sync. Collected on the first sync, as
        # it requires gathering the parameters, and constant afterwards.
        self._weight_metadata = None
        # vLLM's trainer-side engine, which streams the weights (server: vLLM >= 0.33, colocate: vLLM >= 0.36). Created
        # on the first sync, for the same reason.
        self._weight_transfer_engine = None

        if is_peft_model(model):
            # The weight sync sends vLLM the base weights with the LoRA deltas merged in, which other PEFT methods and
            # LoRA biases don't fit
            if any(not isinstance(config, LoraConfig) or config.lora_bias for config in model.peft_config.values()):
                raise ValueError(
                    "vLLM generation with a PEFT model supports LoRA adapters without `lora_bias` only: the weight "
                    "sync sends vLLM the base weights with the LoRA deltas merged in."
                )
            # vLLM holds tied word embeddings as one tensor, so PEFT must not train separate copies of them: #7955
            base_model = model.get_base_model()
            embeddings = [base_model.get_input_embeddings(), base_model.get_output_embeddings()]
            originals = [m.original_module if isinstance(m, ModulesToSaveWrapper) else m for m in embeddings]
            if originals[0].weight is originals[1].weight and embeddings[0].weight is not embeddings[1].weight:
                names = {module: name.rsplit(".", 1)[-1] for name, module in base_model.named_modules()}
                copies = " and ".join(f"`{names[m]}`" for m in embeddings if isinstance(m, ModulesToSaveWrapper))
                raise ValueError(
                    "The model ties its input embeddings and output layer, but PEFT's `modules_to_save` trains them "
                    "as separate copies, which vLLM cannot hold. Set `ensure_weight_tying=True` in the PEFT config "
                    f"(PEFT >= 0.18) to train a single copy, or remove {copies} from `modules_to_save`."
                )
            # Nor can a LoRA adapter target them, since its delta applies to only one of the two
            if embeddings[0].weight is embeddings[1].weight and any(isinstance(m, LoraLayer) for m in embeddings):
                raise ValueError(
                    "The model ties its input embeddings and output layer, which vLLM holds as one tensor, so a LoRA "
                    "adapter can't target either of them. Remove them from `target_modules`."
                )

        self._init_vllm()

    def _init_vllm(self):
        """Initialize vLLM in server or colocate mode."""
        model = self.model
        accelerator = self.accelerator

        if not is_vllm_available():
            raise ImportError(
                "vLLM is not available and `use_vllm` is set to `True`. Please install vLLM with "
                "`pip install trl[vllm]` to use it."
            )

        if self.mode == "server":
            if accelerator.is_main_process:
                if self.server_base_url is not None:
                    base_url = self.server_base_url
                else:
                    base_url = f"http://{self.server_host}:{self.server_port}"
                self.vllm_client = VLLMClient(
                    base_url=base_url, group_port=self.group_port, connection_timeout=self.server_timeout
                )
            # Rank 0 probes the server for the sync mode, which every rank must agree on: one arm runs a collective
            # adapter save, the other a collective parameter gather, and a split decision hangs both. A failed probe is
            # broadcast in its place and raised on every rank before rank 0 builds anything else, since raising on
            # rank 0 alone would leave the others waiting in this collective.
            if is_peft_model(model):
                lora_sync = None
                if accelerator.is_main_process:
                    try:
                        # Generation and syncs alternate, so no request names an older adapter: `max_staleness=0`
                        lora_sync = select_adapter_sync(self.vllm_client.get_server_info(), model, max_staleness=0)
                    except Exception as error:
                        lora_sync = error
                lora_sync = broadcast_object_list([lora_sync], from_process=0)[0]
                if isinstance(lora_sync, Exception):
                    raise lora_sync
                self.lora_sync = lora_sync
                if lora_sync:
                    logger.info(
                        f"Adapter-only vLLM sync enabled: syncs publish the '{self._adapter_name}' adapter as "
                        f"'trl-policy-v{{N}}' from {self._lora_dir}, which the vLLM server must be able to read."
                    )
            if accelerator.is_main_process and not self.lora_sync:
                if is_vllm_available(min_version="0.33.0"):
                    self.vllm_client._check_weight_transfer(accelerator.device)
                else:
                    self.vllm_client.init_communicator(device=accelerator.device)

        elif self.mode == "colocate":
            # Make sure tensor_parallel_size group size evenly divides the world size - each group should have
            # the same number of ranks
            if not accelerator.num_processes % self.tensor_parallel_size == 0:
                raise ValueError(
                    f"`tensor_parallel_size` ({self.tensor_parallel_size}) must divide world size "
                    f"({accelerator.num_processes}) evenly."
                )

            if self.tensor_parallel_size > 1:
                # Create subgroups of ranks for TP, each group with `tensor_parallel_size` ranks.
                # For example, if world_size=8 and tensor_parallel_size=2 → groups: [0,1], [2,3], [4,5], [6,7]
                self.tp_group, _ = torch.distributed.new_subgroups_by_enumeration(
                    [
                        list(range(i * self.tensor_parallel_size, (i + 1) * self.tensor_parallel_size))
                        for i in range(accelerator.num_processes // self.tensor_parallel_size)
                    ]
                )

            # vLLM requires the environment variables to be set for distributed training.
            os.environ["RANK"] = str(accelerator.process_index)
            os.environ["LOCAL_RANK"] = str(accelerator.local_process_index)
            os.environ["WORLD_SIZE"] = str(accelerator.num_processes)
            # Ensure distributed rendezvous variables are set without colliding across concurrent runs
            ensure_master_addr_port()

            if is_bitsandbytes_available():
                for _, module in model.named_modules():
                    if isinstance(module, bnb.nn.Linear8bitLt):
                        raise ValueError("vLLM does not support in-flight 8-bit quantization.")

            # vLLM builds the engine from the checkpoint, quantized if the checkpoint is, but the weight sync sends
            # unquantized weights, which a quantized engine can't load
            config = AutoConfig.from_pretrained(model.name_or_path, trust_remote_code=self.trust_remote_code)
            quant_method = config.to_dict().get("quantization_config", {}).get("quant_method")
            if quant_method is not None:
                raise ValueError(
                    f"`{model.name_or_path}` is quantized ({quant_method}), so vLLM would build a quantized engine "
                    "from it, but the weight sync sends unquantized weights, which a quantized engine can't load. "
                    "Train from an unquantized checkpoint of the model."
                )

            # Build LLM initialization kwargs
            self.llm = LLM(
                model=model.name_or_path,
                tensor_parallel_size=self.tensor_parallel_size,
                gpu_memory_utilization=self.gpu_memory_utilization,
                max_model_len=self.max_model_length,
                max_num_seqs=self.max_num_seqs,
                enable_sleep_mode=self.enable_sleep_mode,
                model_impl=self.model_impl,
                distributed_executor_backend="external_launcher",
                # Feed identical seed for tp groups to ensure sampling results are the same across workers
                seed=accelerator.process_index // self.tensor_parallel_size,
                # Latest vLLM v1 memory profiler is misled by the high default value (i.e., 32768) - thinking there's not enough memory
                # vLLM < 0.35 crashes at warmup if this exceeds max_num_seqs * max_model_len (#8601)
                max_num_batched_tokens=min(4096, self.max_num_seqs * self.max_model_length)
                if self.max_model_length is not None
                else 4096,
                # Important so temperature scaling/logit tweaking affects the TIS log probs
                logprobs_mode="processed_logprobs",
                trust_remote_code=self.trust_remote_code,
                # Not passed otherwise: vLLM < 0.28 doesn't accept it
                **({"return_sampling_mask": True} if self.return_sampling_mask else {}),
                # The extensible KV cache (vLLM >= 0.34) caps torch's allocator for the whole process and keeps the cap
                # while asleep, so the colocated trainer could not use the memory that sleep frees.
                **({"enable_extensible_kv_cache": False} if is_vllm_available(min_version="0.34.0") else {}),
                # Weights are passed by reference to the engine in this process (vLLM >= 0.36)
                **(
                    {"weight_transfer_config": {"backend": "inproc"}}
                    if is_vllm_available(min_version="0.36.0")
                    else {}
                ),
            )
            if self.enable_sleep_mode:
                self.llm.sleep(level=2)
            # Sleep level 2 discards the weights and the KV cache; track them so that generate() knows it must re-push
            # the weights and wake the KV cache up
            self._llm_weights_sleeping = self.enable_sleep_mode
            self._llm_kv_cache_sleeping = self.enable_sleep_mode
        else:
            raise ValueError(f"`vllm_mode` must be either `'server'` or `'colocate'`, got `'{self.mode}'`.")

        # When using vLLM, the main process is responsible for loading the model weights. This can cause process
        # desynchronization and seems to lead to DeepSpeed hanging during initialization. To prevent this, we
        # synchronize all processes after vLLM has been fully initialized.
        accelerator.wait_for_everyone()

    def _fix_param_name_to_vllm(self, name: str, extra_prefixes: list[str] | None = None) -> str:
        """Fix parameter name for vLLM compatibility."""
        extra_prefixes = extra_prefixes or []
        prefixes = ["_checkpoint_wrapped_module."] + extra_prefixes
        for prefix in prefixes:
            name = name.replace(prefix, "")
        return name

    def _iter_fsdp1_params(self, module: nn.Module, prefix: str = "", visited: set[str] | None = None):
        """Memory-efficient post-order traversal of FSDP modules to extract full parameters."""
        # For FSDP1, we need to recurse into children and also use summon_full_params
        if visited is None:
            visited = set()
        for child_name, child_module in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            yield from self._iter_fsdp1_params(
                child_module, prefix=child_prefix, visited=visited
            )  # recurse into the child

        if isinstance(module, FSDP):
            with FSDP.summon_full_params(module, recurse=False, writeback=False):
                for param_name, param in module.named_parameters():
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    full_name = self._fix_param_name_to_vllm(full_name, extra_prefixes=["_fsdp_wrapped_module."])

                    if full_name in visited:
                        continue  # skip FSDP subtrees already traversed
                    visited.add(full_name)

                    yield full_name, param.data

    def _iter_fsdp2_params(self, module: nn.Module, lora_layers: dict):
        """FSDP2-specific parameter iteration."""
        # For FSDP2, module.named_parameters() covers all parameters and yields tied weights once, as vLLM requires
        for name, param in module.named_parameters():
            # When using PEFT, we need to recover the original parameter name
            name = name.removeprefix("base_model.model.").replace(".base_layer", "")
            # Skip PEFT layers: they don't exist in vLLM, and they are merged into the weights they adapt.
            if is_peft_model(module) and module.prefix in name:
                continue
            # When module to save, remove its prefix and discard the original module
            # and the other adapters' copies (e.g., a "ref" adapter)
            if "original_module" in name or ("modules_to_save." in name and "modules_to_save.default." not in name):
                continue
            name = self._fix_param_name_to_vllm(name, extra_prefixes=["modules_to_save.default."])

            if param in lora_layers:
                param = _merge_lora(lora_layers[param], param)
            if param.is_cpu:
                param = param.to(self.accelerator.device)
            param = param.full_tensor()

            yield name, param

    def _iter_fsdp_params(self, model: nn.Module, lora_layers: dict):
        """Dispatch FSDP parameter iteration to the version-appropriate method."""
        if self._dist.fsdp_version == 1:
            yield from self._iter_fsdp1_params(model)
        elif self._dist.fsdp_version == 2:
            yield from self._iter_fsdp2_params(model, lora_layers)

    def _iter_named_params(self):
        """Iterate over the model parameters, materialized one at a time under the name and layout vLLM expects.

        Handles FSDP, DeepSpeed and PEFT. Gathering a parameter is a collective operation, so every process must
        iterate, even the ones that don't push the weights anywhere.
        """
        # vLLM takes the checkpoint names and layout, which transformers converts on load from 5.0 (#8877, #9129)
        if Version(transformers.__version__) >= Version("5.0.0"):
            from transformers.core_model_loading import revert_weight_conversion

            base_model = self.model.get_base_model() if is_peft_model(self.model) else self.model
            for name, param in self._iter_model_params():
                yield from revert_weight_conversion(base_model, {name: param}).items()
        else:
            yield from self._iter_model_params()

    def _iter_model_params(self):
        """Iterate over the model parameters, materialized one at a time under their transformers name."""
        model = self.model

        if is_peft_model(model):
            # The weight each LoRA layer adapts, which vLLM receives with the adapters merged in
            lora_layers = {
                module.get_param() if isinstance(module, ParamWrapper) else module.get_base_layer().weight: module
                for module in model.modules()
                if isinstance(module, LoraLayer)
            }
            if self._dist.is_fsdp:  # note if using FSDP, gather_params is a no-op
                # For PEFT with FSDP we need to use the memory efficient post-order traversal
                yield from self._iter_fsdp_params(model, lora_layers)
            else:
                for name, param in model.named_parameters():
                    # When using PEFT, we need to recover the original parameter name
                    name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                    # Skip PEFT layers: they don't exist in vLLM, and they are merged into the weights they adapt.
                    if model.prefix in name:
                        continue
                    # When module to save, remove its prefix and discard the original module
                    # and the other adapters' copies (e.g., a "ref" adapter)
                    if "original_module" in name or (
                        "modules_to_save." in name and "modules_to_save.default." not in name
                    ):
                        continue
                    name = self._fix_param_name_to_vllm(name, extra_prefixes=["modules_to_save.default."])

                    # Under DeepSpeed ZeRO Stage 3, the weight and the adapters merged into it are gathered together
                    gather_params = [param]
                    if param in lora_layers:
                        gather_params += [p for p in lora_layers[param].parameters() if p is not param]
                    with self._dist.gather_params(gather_params):
                        weight = param.data
                        # vLLM holds the model unquantized, so bitsandbytes 4-bit weights are sent dequantized
                        if is_bitsandbytes_available() and isinstance(param, bnb.nn.Params4bit):
                            weight = bnb.functional.dequantize_4bit(param.data, param.quant_state)
                        # Models sharded at load time can have DTensor base weights and plain LoRA adapters.
                        if isinstance(weight, DTensor):
                            weight = weight.full_tensor()
                        if param in lora_layers:
                            weight = _merge_lora(lora_layers[param], weight)
                        yield name, weight
        else:
            # For non-PEFT models, simply gather (if needed) and read each parameter individually.
            if self._dist.is_fsdp:
                yield from self._iter_fsdp_params(model, {})
            else:
                for name, param in model.named_parameters():
                    name = self._fix_param_name_to_vllm(name)
                    with self._dist.gather_params([param]):
                        weight = param.data
                        yield name, weight.full_tensor() if isinstance(weight, DTensor) else weight

        # Persistent buffers are checkpoint weights too, and vLLM 0.35 rejects an update that skips them (#8786)
        persistent_buffers = (
            (f"{module_name}.{name}" if module_name else name, buffer)
            for module_name, module in model.named_modules()
            for name, buffer in module.named_buffers(recurse=False)
            if name not in module._non_persistent_buffers_set
        )
        for name, buffer in persistent_buffers:
            # When using PEFT, we need to recover the original parameter name
            name = name.removeprefix("base_model.model.").replace(".base_layer", "")
            # Skip PEFT layers: they don't exist in vLLM, and they are merged into the weights they adapt.
            if is_peft_model(model) and model.prefix in name:
                continue
            # When module to save, remove its prefix and discard the original module
            # and the other adapters' copies (e.g. a "ref" adapter)
            if "original_module" in name or ("modules_to_save." in name and "modules_to_save.default." not in name):
                continue
            name = self._fix_param_name_to_vllm(
                name, extra_prefixes=["_fsdp_wrapped_module.", "modules_to_save.default."]
            )
            yield name, buffer

    def _init_weight_transfer_engine(self):
        """Create vLLM's trainer-side weight transfer engine. Every process must call it."""
        accelerator = self.accelerator
        if self.mode == "colocate":
            return InprocTrainerWeightTransferEngine.trainer_init(
                InprocTrainerInitInfo(rank=accelerator.process_index),
                client=LLMWeightSyncClient(self.llm),
                source=_TrainerWeightSource(self._iter_named_params, preserved=[]),
            )

        # Only the main process talks to the server
        is_main_process = accelerator.is_main_process
        server_info = [
            (self.vllm_client.base_url, self.vllm_client.get_world_size(), self.vllm_client._preserved)
            if is_main_process
            else None
        ]
        base_url, world_size, preserved = broadcast_object_list(server_info, from_process=0)[0]
        engine = NCCLTrainerWeightTransferEngine.trainer_init(
            NCCLTrainerInitInfo(
                rank=accelerator.process_index,
                master_address=get_ip(),
                master_port=self.group_port,
                world_size=world_size + 1,  # the main process joins the vLLM workers
            ),
            client=HTTPVLLMWeightSyncClient(base_url, timeout=None),  # an update can take long on a large model
            source=_TrainerWeightSource(self._iter_named_params, preserved),
        )
        if is_main_process:
            # `close_communicator` closes the weight update group
            self.vllm_client.communicator = engine.model_update_group
            atexit.register(self.vllm_client.close_communicator)
        return engine

    def sync_weights(self):
        """Synchronize model weights to vLLM.

        Handles FSDP, DeepSpeed, PEFT weight synchronization.
        """
        # Wake up vLLM weights before loading to ensure device memory is mapped. Without this, load_weights() writes to
        # freed/unmapped memory when sleep mode is active, which crashes on backends with strict physical memory
        # management (e.g., Ascend NPU). See https://github.com/huggingface/trl/issues/5142
        if self.mode == "colocate" and self.enable_sleep_mode:
            empty_cache()  # required to avoid OOM in some cases
            self.llm.wake_up(tags=["weights"])
            self._llm_weights_sleeping = False

        accelerator = self.accelerator

        if self.lora_sync:
            version = self._lora_version + 1
            lora_name = f"trl-policy-v{version}"
            adapter_dir = os.path.join(self._lora_dir, lora_name)
            # Every rank calls this, not just rank 0: materializing a sharded adapter parameter is a collective, even
            # though only the main process writes the files. ZeRO-3 shards are gathered here, FSDP2 ones inside.
            with self._dist.gather_params([param for param in self.model.parameters() if param.requires_grad]):
                save_lora_adapter(self.model, accelerator, self._adapter_name, adapter_dir)
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                # A previous run against this server may have left an adapter loaded under this name, and loading
                # over it fails. Missing names are not an error.
                self.vllm_client.unload_lora_adapter(lora_name)
                self.vllm_client.load_lora_adapter(lora_name, adapter_dir)
                # In vLLM's API an adapter is a model name: requests that name it are served with it
                self.vllm_client.model = lora_name
                stale_version = version - 1
                if stale_version > 0:
                    self.vllm_client.unload_lora_adapter(f"trl-policy-v{stale_version}")
                # The files outlive the unload by one sync: vLLM resolves `lora_path` lazily inside the engine, where
                # a missing directory is not a 404 but a fatal `HFValidationError`.
                if stale_version > 1:
                    stale_dir = f"trl-policy-v{stale_version - 1}"
                    shutil.rmtree(os.path.join(self._lora_dir, stale_dir), ignore_errors=True)
            self._lora_version = version
            self.lora_name = lora_name
            # A new adapter name is a new prefix cache namespace, so the cache needs no reset
            return

        if is_vllm_available(min_version="0.36.0" if self.mode == "colocate" else "0.33.0"):
            if self._weight_transfer_engine is None:
                self._weight_transfer_engine = self._init_weight_transfer_engine()
            self._weight_transfer_engine.send_weights()
        elif self.mode == "server":
            # The server must know every tensor it is about to receive before the first one is broadcast, so the
            # parameters are walked once to collect their metadata, and streamed on subsequent passes.
            if self._weight_metadata is None:
                self._weight_metadata = [
                    (name, str(param.dtype).removeprefix("torch."), list(param.shape))
                    for name, param in self._iter_named_params()
                ]
            if accelerator.is_main_process:
                self.vllm_client.update_named_params(self._weight_metadata, self._iter_named_params())
            else:
                for _ in self._iter_named_params():  # take part in the gather collectives
                    pass
        elif self.mode == "colocate":
            # `reload_weights` runs `start_reload` / `finish_reload` around `model.load_weights`, and the finishing hook
            # re-applies the kernel-format conversion that some layers do once at load. Calling `load_weights` directly
            # skips it, which overwrites rearranged expert weights (Blackwell FlashInfer MoE) with their checkpoint
            # layout. See https://github.com/vllm-project/vllm/pull/57011
            model_runner = self.llm.llm_engine.model_executor.driver_worker.model_runner
            model_runner.reload_weights(weights_iterator=self._iter_named_params(), is_checkpoint_format=True)

        # Reset cache on vLLM
        if self.mode == "server" and accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()
            self.vllm_client.reset_encoder_cache()
        elif self.mode == "colocate":
            self.llm.reset_prefix_cache()
            self.llm.llm_engine.reset_encoder_cache()

    def _place_features(self, features: dict | None, prompt_ids: list[int]) -> dict | None:
        """Point the image features at the image tokens of `prompt_ids`.

        The server reports where the images sit in the throwaway conversation it processed them in, which says nothing
        about the prompt being trained on, so their positions are recomputed from the runs of image tokens in the
        trainer's own token IDs.
        """
        if features is None:
            return None

        image_token_id = self.model.config.image_token_id
        placeholders = []
        offset = 0
        while offset < len(prompt_ids):
            if prompt_ids[offset] == image_token_id:
                length = 0
                while offset + length < len(prompt_ids) and prompt_ids[offset + length] == image_token_id:
                    length += 1
                placeholders.append({"offset": offset, "length": length})
                offset += length
            else:
                offset += 1

        expected = len(features["mm_placeholders"]["image"])
        if len(placeholders) != expected:
            raise ValueError(
                f"Found {len(placeholders)} runs of image tokens in the prompt but {expected} images were processed. "
                "The prompt must contain one run of image tokens per image."
            )
        return {**features, "mm_placeholders": {**features["mm_placeholders"], "image": placeholders}}

    def generate(
        self,
        prompts: list[list[int]],
        images: list[list | None] | None,
        num_generations: int,
        profiler: ProfilingContext | None = None,
    ) -> tuple:
        """Generate completions using vLLM.

        Args:
            prompts: List of token ID lists, one per prompt (already tokenized).
            images: Optional list of image lists for VLM support. Each element is a list of PIL images for the
                corresponding prompt, empty or `None` if no images for that prompt. `None` if no images at all.
            num_generations: Number of generations per prompt.
            profiler: Optional profiler for performance tracking.

        Returns:
            Tuple of (prompt_ids, completion_ids, logprobs, logprob_token_ids, sampling_mask).

            - `prompt_ids`: `list[list[int]]` of shape `(batch_size, prompt_len)`.
            - `completion_ids`: `list[list[int]]` of shape `(batch_size, completion_len)`.
            - `logprobs`: `list[list[list[float | None]]]` of shape `(batch_size, completion_len, num_logprobs)`.
            - `logprob_token_ids`: `list[list[list[int]]]` of shape `(batch_size, completion_len, num_logprobs)`.
            - `sampling_mask`: `list[list[list[int]]]` of shape `(batch_size, completion_len, set_size)`, the tokens
              each completion token was sampled from, or `None` unless `return_sampling_mask=True`.

            `num_logprobs` is 1 when `logprobs=0`, or up to N+1 when `logprobs=N` (the sampled token is always included
            and may fall outside the top-N).
        """
        profiler = profiler or nullcontext()
        accelerator = self.accelerator
        temperature = self.temperature
        top_p = self.top_p
        top_k = self.top_k
        min_p = self.min_p
        repetition_penalty = self.repetition_penalty
        max_completion_length = self.max_completion_length

        # Sleep level 2 discards the weights, so waking up isn't enough: they must be re-pushed from the training
        # model
        if self.mode == "colocate" and self.enable_sleep_mode and self._llm_weights_sleeping:
            self.sync_weights()

        # Generate completions using vLLM: gather all prompts and use them in a single call in the main process
        if self.mode == "server":
            all_prompts = gather_object(prompts)
            # Always gather images (even when None) to avoid deadlock: images may be None on some ranks
            # and non-None on others in mixed datasets, and gather_object is a collective operation.
            all_images = gather_object(images if images is not None else [None] * len(prompts))
            if all(img is None for img in all_images):
                all_images = None
            # Ranks don't necessarily hold the same number of prompts: a multi-turn tool loop regenerates only the
            # rollouts that called a tool, and that count is data-dependent. Gather the per-rank counts so each rank
            # can locate its own slice of the gathered results below.
            all_counts = gather_object([len(prompts)])

            if accelerator.is_main_process:
                # Since 'prompts' contains 'num_generations' duplicates, we first take unique prompts, and
                # generate num_generations outputs for each one. This is faster than generating outputs for each
                # duplicate prompt individually.
                ordered_set_of_prompt_ids = all_prompts[::num_generations]

                # The server generates from either token IDs or images, so images are processed on their own first
                # and the resulting features are paired with the token IDs.
                features = None
                if all_images is not None:
                    features = self.vllm_client.image_features(all_images[::num_generations])
                    features = [
                        self._place_features(prompt_features, prompt_ids)
                        for prompt_features, prompt_ids in zip(features, ordered_set_of_prompt_ids, strict=True)
                    ]

                sampling_params = {
                    "n": num_generations,
                    "repetition_penalty": repetition_penalty,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "min_p": 0.0 if min_p is None else min_p,
                    "max_tokens": max_completion_length,
                    "logprobs": self.logprobs,
                    "structured_outputs_regex": self.structured_outputs_regex,
                    "generation_kwargs": self.generation_kwargs,
                    "return_sampling_mask": self.return_sampling_mask,
                }
                with profiler:
                    output = self.vllm_client.generate(
                        prompts=ordered_set_of_prompt_ids, features=features, **sampling_params
                    )
                    payload = (
                        output["prompt_ids"],
                        output["completion_ids"],
                        output["logprobs"],
                        output.get("logprob_token_ids"),
                        output.get("sampling_mask"),
                    )
            else:
                payload = None

            # Broadcast the completions from the main process to all processes, ensuring each process receives its corresponding slice.
            obj_list = [payload]
            broadcast_object_list(obj_list, from_process=0)
            all_prompt_ids, all_completion_ids, all_logprobs, all_logprob_token_ids, all_sampling_mask = obj_list[0]

            # vllm_client.generate(n=num_generations) returns num_generations completions per prompt.
            # Duplicate prompt_ids to align with per-completion entries.
            all_prompt_ids = [ids for ids in all_prompt_ids for _ in range(num_generations)]

            start = sum(all_counts[: accelerator.process_index])
            process_slice = slice(start, start + len(prompts))
            prompt_ids = all_prompt_ids[process_slice]
            completion_ids = all_completion_ids[process_slice]
            logprobs = all_logprobs[process_slice] if all_logprobs is not None else None
            logprob_token_ids = all_logprob_token_ids[process_slice] if all_logprob_token_ids is not None else None
            sampling_mask = all_sampling_mask[process_slice] if all_sampling_mask is not None else None

        # Generate completions using colocated vLLM instances: each device holds vLLM copy and work on their own batch of prompts
        elif self.mode == "colocate":
            generation_kwargs = {
                "n": 1,  # vLLM on each GPU generates only 1 in colocate mode
                "repetition_penalty": repetition_penalty,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "min_p": 0.0 if min_p is None else min_p,
                "max_tokens": max_completion_length,
                "logprobs": self.logprobs,
            }
            generation_kwargs.update(self.generation_kwargs)

            if self.structured_outputs_regex is not None:
                if generation_kwargs.get("structured_outputs") is not None:
                    logger.warning(
                        "Both `structured_outputs_regex` and `generation_kwargs['structured_outputs']` are set; "
                        "`structured_outputs_regex` takes precedence."
                    )
                generation_kwargs["structured_outputs"] = StructuredOutputsParams(regex=self.structured_outputs_regex)
            elif isinstance(structured_outputs_kwargs := generation_kwargs.get("structured_outputs"), dict):
                generation_kwargs["structured_outputs"] = StructuredOutputsParams(**structured_outputs_kwargs)
            sampling_params = SamplingParams(**generation_kwargs)

            if self.tensor_parallel_size > 1:
                # Gather prompts from all ranks in the TP group and flatten.
                # Each rank starts with its own prompts; after gathering, all ranks see the full group set.
                orig_size = len(prompts)
                gathered_prompts = [None for _ in range(self.tensor_parallel_size)]
                torch.distributed.all_gather_object(gathered_prompts, prompts, group=self.tp_group)
                all_prompts = [p for sublist in gathered_prompts for p in sublist]
                # Always gather images (even when None) to avoid deadlock: images may be None on some
                # ranks and non-None on others in mixed datasets, and all_gather_object is collective.
                local_images = images if images is not None else [None] * len(prompts)
                gathered_images = [None for _ in range(self.tensor_parallel_size)]
                torch.distributed.all_gather_object(gathered_images, local_images, group=self.tp_group)
                all_images = [img for sublist in gathered_images for img in sublist]
                if all(img is None for img in all_images):
                    all_images = None
            else:
                all_prompts = prompts
                all_images = images

            if self._llm_kv_cache_sleeping:
                self.llm.wake_up(tags=["kv_cache"])
                self._llm_kv_cache_sleeping = False

            # Build vLLM-compatible prompt inputs with token IDs and optional multi-modal data
            vllm_prompts = []
            if all_images is not None:
                for ids, img_list in zip(all_prompts, all_images, strict=True):
                    row = {"prompt_token_ids": ids}
                    if img_list:
                        row["multi_modal_data"] = {"image": img_list if len(img_list) > 1 else img_list[0]}
                    vllm_prompts.append(row)
            else:
                vllm_prompts = [{"prompt_token_ids": ids} for ids in all_prompts]

            # When PEFT is used, DDP gradient all-reduce only covers the small LoRA parameters, so
            # NCCL operations complete very quickly. On non-NVLink hardware (e.g., A40/A100), vLLM's
            # TP NCCL collective can race with NCCL's internal P2P/SHM channel cleanup from that
            # all-reduce, causing llm.generate() to hang. A barrier on the default process group
            # forces NCCL to fully drain before vLLM's TP communication starts. We pass device_ids
            # so NCCL uses this rank's device rather than guessing, which itself risks a hang.
            # See https://github.com/huggingface/trl/issues/3671
            if is_peft_model(self.model) and self.tensor_parallel_size > 1:
                torch.distributed.barrier(device_ids=[accelerator.local_process_index])

            with profiler:
                all_outputs = self.llm.generate(vllm_prompts, sampling_params=sampling_params, use_tqdm=False)

            all_prompt_ids = [output.prompt_token_ids for output in all_outputs]
            all_completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]
            all_logprobs, all_logprob_token_ids = extract_logprobs(all_outputs)
            all_sampling_mask = None
            if self.return_sampling_mask:
                all_sampling_mask = [
                    output.sampling_mask.token_ids for outputs in all_outputs for output in outputs.outputs
                ]

            if self.tensor_parallel_size > 1:
                # Slice completions for this rank within its TP group.
                # Each rank generates all outputs — we keep only our share. Ranks don't necessarily hold the same
                # number of prompts (see the server branch), so the offset comes from the gathered prompt counts.
                local_rank_in_group = torch.distributed.get_rank(group=self.tp_group)
                start = sum(len(rank_prompts) for rank_prompts in gathered_prompts[:local_rank_in_group])
                tp_slice = slice(start, start + orig_size)
                prompt_ids = all_prompt_ids[tp_slice]
                completion_ids = all_completion_ids[tp_slice]
                logprobs = all_logprobs[tp_slice] if all_logprobs is not None else None
                logprob_token_ids = all_logprob_token_ids[tp_slice] if all_logprob_token_ids is not None else None
                sampling_mask = all_sampling_mask[tp_slice] if all_sampling_mask is not None else None
            else:
                prompt_ids = all_prompt_ids
                completion_ids = all_completion_ids
                logprobs = all_logprobs
                logprob_token_ids = all_logprob_token_ids
                sampling_mask = all_sampling_mask

        return prompt_ids, completion_ids, logprobs, logprob_token_ids, sampling_mask

    def sleep(self):
        """Put the colocated vLLM engine to sleep, to free its memory for training.

        The engine stays awake between the calls to [`~VLLMGeneration.generate`] of one rollout, so that the turns of a
        multi-turn rollout share the weights and the prefix cache. The trainer calls this once the rollout is done.
        Does nothing unless `mode="colocate"` and `enable_sleep_mode=True`.
        """
        if self.mode == "colocate" and self.enable_sleep_mode and not self._llm_weights_sleeping:
            self.llm.sleep(level=2)
            self._llm_weights_sleeping = True
            self._llm_kv_cache_sleeping = True
