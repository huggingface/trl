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

import asyncio
import copy
import functools
import hashlib
import importlib.resources as pkg_resources
import inspect
import json
import os
import random
import re
import socket
import threading
import types
from collections.abc import Callable, Mapping, Sequence, Sized
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from importlib.metadata import version
from itertools import accumulate
from typing import TypeVar

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from accelerate import Accelerator, PartialState
from accelerate.logging import get_logger
from accelerate.utils import align_module_device
from datasets import IterableDataset
from huggingface_hub import ModelCard, ModelCardData
from packaging.version import Version
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Partial
from torch.func import functional_call
from torch.utils.checkpoint import get_device_states, set_device_states
from torch.utils.data import Sampler
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    BitsAndBytesConfig,
    FineGrainedFP8Config,
    Mxfp4Config,
    PretrainedConfig,
    PreTrainedModel,
    is_comet_available,
    is_trackio_available,
)
from transformers.models.auto.auto_factory import _BaseAutoModelClass
from transformers.utils import ModelOutput, is_peft_available, is_rich_available, is_triton_available

from ..kernels import ChunkedLogProbFunction as _ChunkedLogProbFunction
from ..kernels.chunked_logprob import _use_triton
from ..trainer.model_config import ModelConfig


if is_comet_available():
    import comet_ml


if is_triton_available():
    from ..kernels import selective_log_softmax_and_entropy as _fused_logprob_entropy


if is_peft_available():
    from peft import LoraConfig, PeftConfig, PeftModel
    from peft.tuners.lora import LoraLayer
    from peft.tuners.tuners_utils import BaseTunerLayer


if is_rich_available():
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text


logger = get_logger(__name__)


def _is_port_free(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
            return True
    except OSError:
        return False


def _find_free_port() -> int:
    candidates = (29500, 23456, 12355, 12345)
    for p in candidates:
        if _is_port_free(p):
            return p
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def ensure_master_addr_port(addr: str | None = None, port: int | None = None) -> None:
    """
    Ensure `MASTER_ADDR`/`MASTER_PORT` are set safely.

    - Respects existing environment variables.
    - Defaults `MASTER_ADDR` to localhost if unset.
    - Chooses a free TCP port if `MASTER_PORT` is unset to avoid collisions.
    - If `MASTER_PORT` is set to `"0"` or `"auto"`, it is resolved to a free port.
    """
    os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR") or addr or "localhost"

    env_port = os.environ.get("MASTER_PORT", "").strip().lower()
    if port is None and env_port not in {"", "0", "auto"}:
        try:
            port = int(env_port)
        except ValueError:
            pass

    os.environ["MASTER_PORT"] = str(_find_free_port() if port in (None, 0) else port)


def pad(
    tensors: list[torch.Tensor],
    padding_value: int = 0,
    padding_side: str = "right",
    pad_to_multiple_of: int | None = None,
) -> torch.Tensor:
    """
    Pads a list of tensors to the same shape along the first dimension.

    Args:
        tensors (`list[torch.Tensor]`):
            List of input tensors to pad.
        padding_value (`int`, *optional*, defaults to `0`):
            Value to use for padding.
        padding_side (`str`, *optional*, defaults to `"right"`):
            Side on which to add padding. Must be `"left"` or `"right"`.
        pad_to_multiple_of (`int`, *optional*):
            If set will pad the sequence to a multiple of the provided value.

    Returns:
        `torch.Tensor`:
            A single tensor containing the padded tensors.

    Examples:
    ```python
    >>> import torch

    >>> pad([torch.tensor([1, 2, 3]), torch.tensor([4, 5])])
    tensor([[1, 2, 3],
            [4, 5, 0]])

    >>> pad([torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6]])])
    tensor([[[1, 2],
            [3, 4]],
            [[5, 6],
            [0, 0]]])
    ```
    """
    # Determine the maximum shape for each dimension
    output_shape = np.max([t.shape for t in tensors], 0).tolist()

    # Apply pad_to_multiple_of to the first (sequence) dimension
    if pad_to_multiple_of is not None:
        remainder = output_shape[0] % pad_to_multiple_of
        if remainder != 0:
            output_shape[0] += pad_to_multiple_of - remainder

    # Create an output tensor filled with the padding value
    output = torch.full((len(tensors), *output_shape), padding_value, dtype=tensors[0].dtype, device=tensors[0].device)

    for i, t in enumerate(tensors):
        if padding_side == "left":
            seq_start = output_shape[0] - t.shape[0]
        elif padding_side == "right":
            seq_start = 0
        else:
            raise ValueError("`padding_side` must be `'left'` or `'right'`.")

        # Define the slices
        seq_slice = slice(seq_start, seq_start + t.shape[0])
        slices = (seq_slice,) + tuple(slice(0, s) for s in t.shape[1:])
        output[i][slices] = t

    return output


def disable_dropout_in_model(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0


def maybe_gather_lm_head_ctx(*params: torch.nn.Parameter, fwd_module: torch.nn.Module | None = None):
    """
    Context manager that allgathers ZeRO-3 partitioned `lm_head` weight/bias for a fused loss.

    Fused losses (e.g., Liger) read `lm_head.weight` directly and hand it to the kernel without ever calling the
    `lm_head` module. Under DeepSpeed ZeRO-3 every parameter is sharded to `numel 0` and only re-materialized inside
    its owning module's forward hook, so the head's gather hook never fires and the kernel receives an empty weight.
    This gathers the given parameters for the duration of a direct access, so the matmul sees the full weight. Fused
    losses compute and stash their gradients during the forward; custom autograd functions that recompute during the
    backward must enter this context again. The backward's gradient reduction relies on the ZeRO-3 pre-forward hooks
    being armed, so the caller must run the loss inside the model's forward (e.g., via `_ForwardRedirection`).

    Returns a null context when ZeRO-3 is not enabled, or when the parameters are already gathered — with tied
    embeddings `embed_tokens` keeps the weight `AVAILABLE`, and re-partitioning it on exit would collide with
    `embed_tokens`' active-submodule tracking.

    Args:
        *params (`torch.nn.Parameter`):
            Parameters to gather (e.g., `lm_head.weight` and `lm_head.bias`). `None` values are ignored.
        fwd_module (`torch.nn.Module`, *optional*):
            When provided, registers the gathered parameters as external parameters of `fwd_module` so DeepSpeed ZeRO-3
            keeps them gathered through `fwd_module`'s backward pass and `AccumulateGrad`.
    """
    from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled

    if not is_deepspeed_zero3_enabled():
        return nullcontext()

    import deepspeed
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    # Deduplicate by identity: with a shared reference (e.g., PEFT with no separate `ref_model`, or tied embeddings)
    # the same parameter is passed more than once, and ZeRO-3 mishandles duplicate entries in the gather list.
    # Parameters created outside `deepspeed.zero.Init()` (e.g., PEFT adapters before `deepspeed.initialize()`) have no
    # `ds_status` attribute yet and are already locally available.
    to_gather = {
        id(p): p
        for p in params
        if p is not None and getattr(p, "ds_status", ZeroParamStatus.AVAILABLE) != ZeroParamStatus.AVAILABLE
    }
    if not to_gather:
        return nullcontext()
    return deepspeed.zero.GatheredParameters(list(to_gather.values()), fwd_module=fwd_module)


def get_callable_name(func: Callable) -> str:
    """
    Return a display name for a callable, supporting the picklable reward forms: module-level functions,
    [`functools.partial`](https://docs.python.org/3/library/functools.html#functools.partial) (unwrapped to the wrapped
    function's name), and callable class instances (which fall back to their class name).
    """
    while isinstance(func, functools.partial):
        func = func.func
    return getattr(func, "__name__", type(func).__name__)


def is_async_callable(func: Callable) -> bool:
    """
    Return whether calling `func` returns a coroutine, for the same forms as [`get_callable_name`]: module-level
    functions, [`functools.partial`](https://docs.python.org/3/library/functools.html#functools.partial) (unwrapped to
    the wrapped callable), and callable class instances (which carry the `async` on their `__call__`).

    `inspect.iscoroutinefunction` alone covers only the first two: it inspects the instance itself, not its `__call__`,
    so an async callable class reads as synchronous and its coroutine is never awaited.
    """
    while isinstance(func, functools.partial):
        func = func.func
    return inspect.iscoroutinefunction(func) or inspect.iscoroutinefunction(func.__call__)


def get_quantization_config(model_args: ModelConfig) -> BitsAndBytesConfig | None:
    if model_args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=model_args.dtype,  # For consistency with model weights, we use the same value as `dtype`
            bnb_4bit_quant_type=model_args.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=model_args.use_bnb_nested_quant,
            bnb_4bit_quant_storage=model_args.bnb_4bit_quant_storage,
        )
    elif model_args.load_in_8bit:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )
    else:
        quantization_config = None

    return quantization_config


def get_peft_config(model_args: ModelConfig) -> "PeftConfig | None":
    if model_args.use_peft is False:
        return None

    if not is_peft_available():
        raise ValueError(
            "You need to have PEFT library installed in your environment, make sure to install `peft`. "
            "Make sure to run `pip install -U peft`."
        )

    peft_config = LoraConfig(
        task_type=model_args.lora_task_type,
        r=model_args.lora_r,
        target_modules=model_args.lora_target_modules,
        target_parameters=model_args.lora_target_parameters,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=model_args.lora_dropout,
        bias="none",
        use_rslora=model_args.use_rslora,
        use_dora=model_args.use_dora,
        modules_to_save=model_args.lora_modules_to_save,
    )

    return peft_config


def generate_model_card(
    base_model: str | None,
    model_name: str,
    hub_model_id: str,
    dataset_name: str | None,
    tags: list[str],
    wandb_url: str | None,
    trackio_url: str | None,
    trainer_name: str,
    trainer_citation: str | None = None,
    template_file: str | None = None,
    paper_title: str | None = None,
    paper_id: str | None = None,
    comet_url: str | None = None,
    hf_jobs_flavor: str | None = None,
) -> ModelCard:
    """
    Generate a [`~huggingface_hub.ModelCard`] from a template.

    Args:
        base_model (`str` or `None`):
            Base model name.
        model_name (`str`):
            Model name.
        hub_model_id (`str`):
            Hub model ID as `username/model_id`.
        dataset_name (`str` or `None`):
            Dataset name.
        tags (`list[str]`):
            Tags.
        wandb_url (`str` or `None`):
            Weights & Biases run URL.
        trackio_url (`str` or `None`):
            Trackio Space URL.
        trainer_name (`str`):
            Trainer name.
        trainer_citation (`str`, *optional*):
            Trainer citation as a BibTeX entry.
        template_file (`str`, *optional*):
            Template file name located in the `trl/templates` directory. Defaults to `lm_model_card.md`.
        paper_title (`str`, *optional*):
            Paper title.
        paper_id (`str`, *optional*):
            ArXiv paper ID as `YYMM.NNNNN`.
        comet_url (`str`, *optional*):
            Comet experiment URL.
        hf_jobs_flavor (`str`, *optional*):
            Hugging Face Jobs hardware flavor (e.g., `a10g-small`) the model was trained on.

    Returns:
        [`~huggingface_hub.ModelCard`]:
            A ModelCard object.
    """
    card_data = ModelCardData(
        base_model=base_model,
        datasets=dataset_name,
        library_name="transformers",
        model_name=model_name,
        tags=["generated_from_trainer", *tags],
    )
    template_file = template_file or "lm_model_card.md"
    card = ModelCard.from_template(
        card_data,
        template_str=pkg_resources.files("trl").joinpath(f"templates/{template_file}").read_text(encoding="utf-8"),
        base_model=base_model,
        model_name=model_name,
        hub_model_id=hub_model_id,
        dataset_name=dataset_name,
        wandb_url=wandb_url,
        trackio_url=trackio_url,
        comet_url=comet_url,
        trainer_name=trainer_name,
        trainer_citation=trainer_citation,
        paper_title=paper_title,
        paper_id=paper_id,
        hf_jobs_flavor=hf_jobs_flavor,
        trl_version=version("trl"),
        transformers_version=version("transformers"),
        pytorch_version=version("torch"),
        datasets_version=version("datasets"),
        tokenizers_version=version("tokenizers"),
    )
    return card


def get_comet_experiment_url() -> str | None:
    """
    If Comet integration is enabled, return the URL of the current Comet experiment; otherwise, return `None`.
    """
    if not is_comet_available():
        return None

    if comet_ml.get_running_experiment() is not None:
        return comet_ml.get_running_experiment().url

    return None


def get_trackio_space_url() -> str | None:
    """
    If Trackio integration is enabled, return the URL of the current Trackio Space; otherwise, return `None`.
    """
    if not is_trackio_available():
        return None

    from trackio import context_vars

    run = context_vars.current_run.get()
    if run is None:
        return None
    space_id = run._space_id
    if space_id is None:
        return None
    space_id = space_id.replace("/", "-")
    project = run.project
    name = run.name
    return f"https://{space_id}.hf.space?project={project}&runs={name}&sidebar=collapsed"


def log_table_to_comet_experiment(name: str, table: pd.DataFrame) -> None:
    """
    If Comet integration is enabled logs a table to the Comet experiment if it is currently running.

    Args:
        name (`str`):
            Table name.
        table (`pandas.DataFrame`):
            The Pandas DataFrame containing the table to log.
    """
    if not is_comet_available():
        raise ModuleNotFoundError("The comet-ml is not installed. Please install it first: `pip install comet-ml`.")

    experiment = comet_ml.get_running_experiment()
    if experiment is not None:
        experiment.log_table(tabular_data=table, filename=name)


def flush_left(mask: torch.Tensor, *tensors: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """
    Shift non-zero elements in the mask and corresponding tensors to the left.

    This function operates on a binary mask and any number of additional tensors with the same dimensions as the mask.
    For each row, non-zero values are shifted to the leftmost positions. Then, columns that contain only zeros across
    all rows are truncated from the mask and tensors. Visually, this operation can be represented as follows:

    ```
    [[0, 0, x, x, x, x],  ->  [[x, x, x, x],
     [0, x, x, x, 0, 0]]       [x, x, x, 0]]
    ```

    Args:
        mask (`torch.Tensor`):
            2D tensor (binary mask) with shape `(N, M)`.
        *tensors (`torch.Tensor`):
            One or more 2D tensors with the same shape as `mask`. These tensors will be processed alongside `mask`,
            with non-zero values shifted and excess zero columns truncated in the same manner.

    Returns:
        `torch.Tensor`:
            Updated binary mask with non-zero values flushed to the left and trailing zero columns removed.
        `*torch.Tensor`
            Updated tensors, processed in the same way as the mask.

    Example:
    ```python
    >>> mask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 0, 0]])
    >>> tensor = torch.tensor([[9, 9, 2, 3, 4], [9, 5, 6, 9, 9]])
    >>> new_mask, new_tensor = flush_left(mask, tensor)
    >>> print(new_mask)
    tensor([[1, 1, 1],
            [1, 1, 0]])

    >>> print(new_tensor)
    tensor([[2, 3, 4],
            [5, 6, 0]])
    ```
    """
    _, M = mask.shape

    # Create copy of mask and tensors
    mask_copy = mask.clone()
    tensors = [t.clone() for t in tensors]

    # Shift non-zero values to the left
    first_non_zero = mask_copy.argmax(dim=1)
    pos = torch.arange(M, device=mask_copy.device).unsqueeze(0)
    idx_roll = (pos + first_non_zero.unsqueeze(1)) % M
    mask_roll = mask_copy.gather(1, idx_roll)
    rolled_tensors = [t.gather(1, idx_roll) for t in tensors]

    # Truncate trailing columns that are all zeros in mask_roll
    col_sums = mask_roll.sum(dim=0)
    empty_cols = col_sums == 0
    first_empty_col = int(empty_cols.to(torch.int8).argmax()) if empty_cols.any() else M
    flushed_mask = mask_roll[:, :first_empty_col]
    flushed_tensors = [t[:, :first_empty_col] for t in rolled_tensors]

    if not flushed_tensors:
        return flushed_mask
    return flushed_mask, *flushed_tensors


def _supports_trl_loss_kernel(
    logits: torch.Tensor, index: torch.Tensor | None = None, row_mask: torch.Tensor | None = None
) -> bool:
    supported = (
        logits.device.type in ("cuda", "xpu")
        and logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 1 <= logits.ndim <= 3
        and logits.stride(-1) == 1
        and logits.shape[-1] > 0
    )
    if index is not None:
        supported = (
            supported
            and index.shape == logits.shape[:-1]
            and index.dtype in (torch.int32, torch.int64)
            and index.device == logits.device
        )
    if row_mask is not None:
        supported = (
            supported
            and index is not None
            and row_mask.shape == index.shape
            and row_mask.dtype in (torch.bool, torch.int32, torch.int64)
            and row_mask.device == logits.device
        )
    return supported


def selective_log_softmax(
    logits: torch.Tensor,
    index: torch.Tensor,
    temperature: float = 1.0,
    row_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    A memory-efficient implementation of the common `log_softmax -> gather` operation.

    This function is equivalent to the following naive implementation:
    ```python
    # for index with shape (...):
    logps = torch.gather(logits.log_softmax(-1), dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
    # for index with shape (..., K):
    logps = torch.gather(logits.log_softmax(-1), dim=-1, index=index)
    ```

    Args:
        logits (`torch.Tensor`):
            Logits tensor of shape `(..., num_classes)`.
        index (`torch.Tensor`):
            Index tensor of shape `(..., K)` or `(...)`, specifying the positions to gather from the log-softmax
            output. When the last case is used, `K` log-probabilities are gathered per position (e.g., for top-K)
        temperature (`float`, *optional*, defaults to `1.0`):
            Temperature used to scale the logits.
        row_mask (`torch.Tensor`, *optional*):
            Mask with the same shape as `index`. Rows containing zero are skipped and return zero log-probability.

    Returns:
        `torch.Tensor`:
            Gathered log probabilities with the same shape as `index`.
    """
    if temperature <= 0:
        raise ValueError("`temperature` must be positive.")
    if is_triton_available() and _supports_trl_loss_kernel(logits, index, row_mask):
        logprobs, _ = _fused_logprob_entropy(logits, index, temperature=temperature, row_mask=row_mask)
        return logprobs

    if temperature != 1.0:
        logits = logits / temperature
    squeeze = index.ndim == logits.ndim - 1
    if squeeze:
        index = index.unsqueeze(-1)

    if logits.dtype in [torch.float32, torch.float64]:
        selected_logits = torch.gather(logits, dim=-1, index=index)
        # loop to reduce peak mem consumption
        logsumexp_values = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
        per_token_logps = selected_logits - logsumexp_values.unsqueeze(-1)  # log_softmax(x_i) = x_i - logsumexp(x)
    else:
        # logsumexp approach is unstable with bfloat16, fall back to slightly less efficient approach
        per_token_logps = []
        for row_logits, row_labels in zip(logits, index, strict=True):  # loop to reduce peak mem consumption
            row_logps = F.log_softmax(row_logits, dim=-1)
            row_per_token_logps = row_logps.gather(dim=-1, index=row_labels)
            per_token_logps.append(row_per_token_logps)
        per_token_logps = torch.stack(per_token_logps)

    if squeeze:
        per_token_logps = per_token_logps.squeeze(-1)
    if row_mask is not None:
        per_token_logps = per_token_logps.masked_fill(row_mask == 0, 0.0)

    return per_token_logps


def entropy_from_logits(logits: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
    """
    Compute the Shannon entropy (in nats) for each row of *logits* in a memory-efficient way.

    Instead of materializing the full softmax for all rows at once, the logits are flattened to shape (N, num_classes),
    where N is the product of all leading dimensions. Computation is then performed in chunks of size `chunk_size`
    along this flattened dimension, reducing peak memory usage. The result is reshaped back to match the input's
    leading dimensions.

    Args:
        logits (`torch.Tensor`):
            Logits tensor of shape `(..., num_classes)`. Entropy is taken along the last axis; all leading dimensions
            are preserved in the output.
        chunk_size (`int`, *optional*, defaults to `128`):
            Number of rows from the flattened logits to process per iteration. Smaller values reduce memory usage at
            the cost of more iterations.

    Returns:
        `torch.Tensor`:
            Entropy values with shape `logits.shape[:-1]`.
    """
    if is_triton_available() and _supports_trl_loss_kernel(logits):
        index = torch.zeros(logits.shape[:-1], device=logits.device, dtype=torch.long)
        _, entropy = _fused_logprob_entropy(logits, index)
        return entropy

    original_shape = logits.shape[:-1]  # all dims except num_classes
    num_classes = logits.shape[-1]

    # Flatten all leading dimensions into one
    flat_logits = logits.reshape(-1, num_classes)

    entropies = []
    for chunk in flat_logits.split(chunk_size, dim=0):
        logps = F.log_softmax(chunk, dim=-1)
        chunk_entropy = -(torch.exp(logps) * logps).sum(-1)
        entropies.append(chunk_entropy)

    entropies = torch.cat(entropies, dim=0)
    return entropies.reshape(original_shape)


def strip_images_from_messages(messages):
    """
    Drop the image objects from a conversation, keeping its structure.

    Each `{"type": "image", "image": <PIL.Image>}` content block becomes `{"type": "image"}`, so the conversation can
    be logged or serialized. Messages with string content are returned unchanged.

    Args:
        messages (`list[dict]` or `str`):
            Conversation to strip. Anything other than a list is returned as is.

    Returns:
        `list[dict]` or `str`: The conversation without the image objects.
    """
    if not isinstance(messages, list):
        return messages
    result = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            content = [{"type": block["type"]} if block.get("type") == "image" else block for block in content]
            msg = {**msg, "content": content}
        result.append(msg)
    return result


def selective_log_softmax_and_entropy(
    logits: torch.Tensor,
    index: torch.Tensor,
    entropy_requires_grad: bool = True,
    temperature: float = 1.0,
    row_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute selected log-probabilities and entropy in one pass over the logits.

    Args:
        logits (`torch.Tensor`):
            Logits tensor of shape `(..., num_classes)`.
        index (`torch.Tensor`):
            Indices of shape `(...)` selecting one log-probability per row.
        entropy_requires_grad (`bool`, *optional*, defaults to `True`):
            Whether gradients should flow through the entropy output.
        temperature (`float`, *optional*, defaults to `1.0`):
            Temperature used to scale the logits.
        row_mask (`torch.Tensor`, *optional*):
            Mask with the same shape as `index`. Rows containing zero are skipped and return zero outputs.

    Returns:
        `tuple[torch.Tensor, torch.Tensor]`:
            The selected log-probabilities and per-row entropies.
    """
    if temperature <= 0:
        raise ValueError("`temperature` must be positive.")
    if is_triton_available() and _supports_trl_loss_kernel(logits, index, row_mask):
        logprobs, entropy = _fused_logprob_entropy(logits, index, temperature=temperature, row_mask=row_mask)
        return logprobs, entropy if entropy_requires_grad else entropy.detach()
    if temperature != 1.0:
        logits = logits / temperature
    logprobs = selective_log_softmax(logits, index, row_mask=row_mask)
    if entropy_requires_grad:
        entropy = entropy_from_logits(logits)
    else:
        with torch.no_grad():
            entropy = entropy_from_logits(logits)
    if row_mask is not None:
        entropy = entropy.masked_fill(row_mask == 0, 0.0)
    return logprobs, entropy


# Environment variables whose names look like credentials (HF_TOKEN, OPENAI_API_KEY, DB_PASSWORD, ...)
_SECRET_ENV_NAME = re.compile(r"(^|_)(TOKEN|KEY|SECRET|PASSWORD)(_|$)", re.IGNORECASE)
# Common token formats: Hugging Face, OpenAI and Anthropic (`sk-`), GitHub, AWS access key IDs, Google API keys, Slack
# and PEM private keys (up to the end of the text if the END line is missing)
_SECRET_PATTERN = re.compile(
    r"\b(?:hf_|api_org_)[A-Za-z0-9]{30,}"
    r"|\bsk-[A-Za-z0-9_-]{20,}"
    r"|\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bAIza[0-9A-Za-z_-]{35}"
    r"|\bxox[baprs]-[A-Za-z0-9-]{10,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)"
)


def redact_secrets(obj):
    """
    Replace secrets in logged prompts and completions with `"<REDACTED>"`.

    A completion can contain what a tool or an environment returned, so a model that prints its environment puts the
    trainer's credentials in the logs. This replaces the values of environment variables named like credentials
    (`HF_TOKEN`, `*_API_KEY`, ...) and strings shaped like common tokens, in strings nested in lists and dicts.

    Args:
        obj (`str`, `list`, `dict` or any other type):
            Prompt, completion or logged column value. Values that are not strings, lists or dicts (images, numbers)
            are returned unchanged.

    Returns:
        Same type as `obj`:
            A copy of `obj` with the secrets replaced.

    Example:

    ```python
    >>> import os

    >>> os.environ["MY_API_KEY"] = "my-secret-value"
    >>> redact_secrets([{"role": "tool", "content": "MY_API_KEY=my-secret-value"}])
    [{'role': 'tool', 'content': 'MY_API_KEY=<REDACTED>'}]
    ```
    """
    # Short values ("1", "true") would redact unrelated text. Longest first, so a secret that contains another one is
    # replaced whole.
    secrets = [value for name, value in os.environ.items() if _SECRET_ENV_NAME.search(name) and len(value) >= 8]
    secrets.sort(key=len, reverse=True)

    def redact(obj):
        if isinstance(obj, str):
            for secret in secrets:
                obj = obj.replace(secret, "<REDACTED>")
            return _SECRET_PATTERN.sub("<REDACTED>", obj)
        if isinstance(obj, list):
            return [redact(item) for item in obj]
        if isinstance(obj, dict):
            return {key: redact(value) for key, value in obj.items()}
        return obj

    return redact(obj)


def print_prompt_completions_sample(
    prompts: list,
    completions: list,
    rewards: dict[str, list[float]],
    advantages: list[float] | None,
    step: int,
    num_samples: int = None,
    extra: dict[str, list] | None = None,
) -> None:
    """
    Print out a sample of model completions to the console with multiple reward metrics.

    This function creates a nicely formatted table showing prompt-completion pairs, useful for monitoring model outputs
    during training. It requires the `rich` library to be installed.

    Args:
        prompts (`list`):
            List of prompts. Can be either strings or lists of messages.
        completions (`list`):
            List of completions corresponding to the prompts. Can be either strings or lists of messages.
        rewards (`dict[str, list[float]]`):
            Dictionary where keys are reward names and values are lists of rewards.
        advantages (`list[float]` or `None`):
            List of advantages corresponding to the prompts and completions. If `None`, the advantage column is omitted
            (e.g., for distillation, which has no advantages).
        step (`int`):
            Current training step number, used in the output title.
        num_samples (`int`, *optional*):
            Number of random samples to display. If `None` (default), all items will be displayed.
        extra (`dict[str, list]`, *optional*):
            Additional columns to display after the advantage column. Keys are column names and values are lists of
            per-completion data (strings or any value convertible to string). Typically populated via `log_extra` in
            reward functions. If `None` (default), no extra columns are shown.

    Example:
    ```python
    >>> from trl.trainer.utils import print_prompt_completions_sample

    >>> prompts = ["The sky is", "The sun is"]
    >>> completions = [" blue.", " in the sky."]
    >>> rewards = {"Correctness": [0.123, 0.456], "Format": [0.789, 0.101]}
    >>> advantages = [0.987, 0.654]
    >>> extra = {"source": ["dataset_A", "dataset_B"]}
    >>> print_prompt_completions_sample(prompts, completions, rewards, advantages, 42, extra=extra)
    ╭────────────────────────────────── Step 42 ───────────────────────────────────╮
    │ ┏━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━┓ │
    │ ┃ Prompt     ┃ Completion   ┃ Correctness ┃ Format ┃ Advantage ┃ source    ┃ │
    │ ┡━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━┩ │
    │ │ The sky is │  blue.       │        0.12 │   0.79 │      0.99 │ dataset_A │ │
    │ ├────────────┼──────────────┼─────────────┼────────┼───────────┼───────────┤ │
    │ │ The sun is │  in the sky. │        0.46 │   0.10 │      0.65 │ dataset_B │ │
    │ └────────────┴──────────────┴─────────────┴────────┴───────────┴───────────┘ │
    ╰──────────────────────────────────────────────────────────────────────────────╯
    ```
    """
    if not is_rich_available():
        raise ImportError(
            "The function `print_prompt_completions_sample` requires the `rich` library. Please install it with "
            "`pip install rich`."
        )
    console = Console()
    table = Table(show_header=True, header_style="bold white", expand=True)

    extra = extra or {}

    # Add columns
    table.add_column("Prompt", style="bright_yellow")
    table.add_column("Completion", style="bright_green")
    for reward_name in rewards.keys():
        table.add_column(reward_name, style="bold cyan", justify="right")
    if advantages is not None:
        table.add_column("Advantage", style="bold magenta", justify="right")
    for extra_name in extra.keys():
        table.add_column(extra_name, style="bright_white")

    def format_entry(entry) -> Text:
        t = Text()
        if isinstance(entry, list) and all(isinstance(m, dict) for m in entry):
            for j, msg in enumerate(entry):
                role = msg.get("role", "")
                t.append(f"{role.upper()}\n", style="bold red")
                if "reasoning_content" in msg or "thinking" in msg:
                    reasoning = msg.get("reasoning_content") or msg.get("thinking")
                    if reasoning:
                        t.append(reasoning, style="italic dim white")
                        t.append("\n")
                if "content" in msg:
                    content = msg["content"]
                    if isinstance(content, list):
                        # VLM format: content is a list of typed blocks, e.g.,
                        # [{"type": "image", ...}, {"type": "text", "text": "..."}]
                        for block in content:
                            if block.get("type") == "text":
                                t.append(block["text"])
                            elif block.get("type") == "image":
                                t.append("[IMAGE]", style="bold cyan")
                    elif isinstance(content, str):
                        t.append(content)
                if "tool_calls" in msg:
                    for k, tc in enumerate(msg["tool_calls"]):
                        if k > 0:
                            t.append("\n")
                        fn = tc.get("function", {})
                        raw = fn.get("arguments", {})
                        args = raw if isinstance(raw, dict) else json.loads(raw)
                        args_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
                        t.append(f"{fn.get('name', '?')}({args_str})")
                if j < len(entry) - 1:
                    t.append("\n\n")
        else:
            t.append(str(entry))
        return t

    # Some basic input validation
    if num_samples is not None:
        if num_samples >= len(prompts):
            num_samples = None
        elif num_samples <= 0:
            return

    # Subsample data if num_samples is specified
    if num_samples is not None:
        indices = random.sample(range(len(prompts)), num_samples)
        prompts = [prompts[i] for i in indices]
        completions = [completions[i] for i in indices]
        rewards = {key: [val[i] for i in indices] for key, val in rewards.items()}
        if advantages is not None:
            advantages = [advantages[i] for i in indices]
        extra = {key: [val[i] for i in indices] for key, val in extra.items()}

    for i in range(len(prompts)):
        reward_values = [f"{rewards[key][i]:.2f}" for key in rewards.keys()]  # 2 decimals
        extra_values = [format_entry(extra[key][i]) for key in extra.keys()]
        row = [format_entry(prompts[i]), format_entry(completions[i]), *reward_values]
        if advantages is not None:
            row.append(f"{advantages[i]:.2f}")
        row.extend(extra_values)
        table.add_row(*row)
        table.add_section()  # Adds a separator between rows

    panel = Panel(table, expand=False, title=f"Step {step}", border_style="bold white")
    console.print(panel)


class RepeatSampler(Sampler):
    """
    Sampler that repeats the indices of a dataset in a structured manner.

    Args:
        data_source (`Sized`):
            Dataset to sample from.
        mini_repeat_count (`int`):
            Number of times to repeat each index per batch.
        batch_size (`int`, *optional*, defaults to `1`):
            Number of unique indices per batch.
        repeat_count (`int`, *optional*, defaults to `1`):
            Number of times to repeat the full sampling process.
        shuffle (`bool`, *optional*, defaults to `True`):
            Whether to shuffle the dataset.
        seed (`int`, *optional*):
            Random seed for reproducibility (only affects this sampler).

    Example:
    ```python
    >>> sampler = RepeatSampler(["a", "b", "c", "d", "e", "f", "g"], mini_repeat_count=2, batch_size=3, repeat_count=4)
    >>> list(sampler)
    [4, 4, 3, 3, 0, 0,
     4, 4, 3, 3, 0, 0,
     4, 4, 3, 3, 0, 0,
     4, 4, 3, 3, 0, 0,
     1, 1, 2, 2, 6, 6,
     1, 1, 2, 2, 6, 6,
     1, 1, 2, 2, 6, 6,
     1, 1, 2, 2, 6, 6]
    ```

    ```txt
    mini_repeat_count = 3
          -   -   -
         [0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,      |
          4,  4,  4,  5,  5,  5,  6,  6,  6,  7,  7,  7,      |
          8,  8,  8,  9,  9,  9, 10, 10, 10, 11, 11, 11,      |
                                                                repeat_count = 2
          0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,      |
          4,  4,  4,  5,  5,  5,  6,  6,  6,  7,  7,  7,      |
          8,  8,  8,  9,  9,  9, 10, 10, 10, 11, 11, 11, ...] |
          ---------   ---------   ---------   ---------
           ---------   ---------   ---------   ---------
            ---------   ---------   ---------   ---------
                         batch_size = 12
    ```
    """

    def __init__(
        self,
        data_source: Sized,
        mini_repeat_count: int,
        batch_size: int = 1,
        repeat_count: int = 1,
        shuffle: bool = True,
        seed: int | None = None,
    ):
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = -1

        if shuffle:
            self.generator = torch.Generator()  # Create a local random generator
            if seed is not None:
                self.generator.manual_seed(seed)

    def set_epoch(self, epoch: int):
        # Replay the permutations up to `epoch` so that the order of an epoch depends only on `seed` and `epoch`. A run
        # resuming mid-epoch rebuilds its sampler, but the `Trainer` still tells it which epoch it resumes into, so it
        # replays the same order and skipping the batches already trained on lands on the right prompts.
        # Never rewind: the dataloader built to skip the trained batches starts its own epoch counter at 0 (accelerate).
        if self.shuffle and self.seed is not None and epoch > self.epoch:
            self.generator.manual_seed(self.seed)
            for _ in range(epoch):
                torch.randperm(self.num_samples, generator=self.generator)
            self.epoch = epoch

    def __iter__(self):
        if self.shuffle:
            # E.g., [2, 4, 3, 1, 0, 6, 5] (num_samples = 7)
            indexes = torch.randperm(self.num_samples, generator=self.generator).tolist()
        else:
            indexes = list(range(self.num_samples))

        #    [2, 4, 3, 1, 0, 6, 5]
        # -> [[2, 4, 3], [1, 0, 6], [5]]  (batch_size = 3)
        indexes = [indexes[i : i + self.batch_size] for i in range(0, len(indexes), self.batch_size)]

        #    [[2, 4, 3], [1, 0, 6], [5]]
        # -> [[2, 4, 3], [1, 0, 6]]
        indexes = [chunk for chunk in indexes if len(chunk) == self.batch_size]

        for chunk in indexes:
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        return (self.num_samples // self.batch_size) * self.batch_size * self.mini_repeat_count * self.repeat_count


def repeat_iterable_dataset(
    dataset: IterableDataset, mini_repeat_count: int, batch_size: int = 1, repeat_count: int = 1
):
    """
    Streaming counterpart of [`RepeatSampler`] for [`~datasets.IterableDataset`].

    An [`~datasets.IterableDataset`] cannot be indexed, so a sampler cannot be attached to it. Instead of reordering
    indices, this reorders the *stream* itself with [`~datasets.IterableDataset.map`], producing records in exactly the
    same order that [`RepeatSampler`] yields indices for a map-style dataset with the same arguments. Because the
    transform stays chained to `dataset`, `set_epoch` propagates to an upstream [`~datasets.IterableDataset.shuffle`]
    and the order is reshuffled every epoch, as [`RepeatSampler`] does.

    Shuffling is intentionally left out: it is handled upstream via [`~datasets.IterableDataset.shuffle`] (buffered
    shuffling), the streaming equivalent of the full permutation done by [`RepeatSampler`].

    Args:
        dataset (`datasets.IterableDataset`):
            Dataset to stream from.
        mini_repeat_count (`int`):
            Number of times to repeat each record per batch.
        batch_size (`int`, *optional*, defaults to `1`):
            Number of unique records per batch.
        repeat_count (`int`, *optional*, defaults to `1`):
            Number of times to repeat the full batch.

    Returns:
        `datasets.IterableDataset`: Dataset yielding the records of `dataset`, repeated and reordered.

    Example:
    ```python
    >>> from datasets import IterableDataset

    >>> dataset = IterableDataset.from_generator(lambda: ({"x": i} for i in range(7)))
    >>> repeated = repeat_iterable_dataset(dataset, mini_repeat_count=2, batch_size=3, repeat_count=4)
    >>> [record["x"] for record in repeated]
    [0, 0, 1, 1, 2, 2,
     0, 0, 1, 1, 2, 2,
     0, 0, 1, 1, 2, 2,
     0, 0, 1, 1, 2, 2,
     3, 3, 4, 4, 5, 5,
     3, 3, 4, 4, 5, 5,
     3, 3, 4, 4, 5, 5,
     3, 3, 4, 4, 5, 5]
    ```
    """

    def repeat_batch(batch: dict) -> dict:
        # `batch` maps each column to a list of `batch_size` values (fewer for the trailing batch, which is dropped to
        # match RepeatSampler). Transpose it back to records, repeating them as RepeatSampler repeats indices. Records
        # are deep-copied so repeats stay independent, matching the map-style path where the dataset re-materializes a
        # fresh object per access.
        keys = list(batch)
        if len(batch[keys[0]]) < batch_size:
            return {key: [] for key in keys}
        repeated = {key: [] for key in keys}
        for _ in range(repeat_count):
            for values in zip(*(batch[key] for key in keys), strict=True):
                for _ in range(mini_repeat_count):
                    for key, value in zip(keys, values, strict=True):
                        repeated[key].append(copy.deepcopy(value))
        return repeated

    return dataset.map(repeat_batch, batched=True, batch_size=batch_size)


# torch.nanstd doesn't exist, so we define it here
def nanstd(tensor: torch.Tensor, dim: int | tuple[int, ...] | None = None, keepdim: bool = False) -> torch.Tensor:
    """
    Compute the standard deviation of a tensor, ignoring NaNs.

    Args:
        tensor (`torch.Tensor`):
            Input tensor.
        dim (`int` or `tuple[int, ...]`, *optional*):
            Dimension(s) to reduce. Defaults to all dimensions.
        keepdim (`bool`, *optional*, defaults to `False`):
            Whether to keep reduced dimensions.

    Returns:
        `torch.Tensor`:
            Standard deviation of the tensor, ignoring NaNs.
    """
    # Compute variance ignoring NaNs
    mean = torch.nanmean(tensor, dim=dim, keepdim=True)
    variance = torch.nanmean((tensor - mean) ** 2, dim=dim, keepdim=True)
    count = torch.sum(~torch.isnan(tensor), dim=dim, keepdim=True)  # count of non-NaN values
    correction = count / (count - 1)
    correction = torch.where(count > 1, correction, torch.full_like(correction, float("nan")))
    variance *= correction  # Bessel's correction
    std = torch.sqrt(variance)
    if keepdim:
        return std
    if dim is None:
        return std.squeeze()
    if isinstance(dim, int):
        return std.squeeze(dim)
    dims = [(d if d >= 0 else d + std.ndim) for d in dim]
    for d in sorted(dims, reverse=True):
        std = std.squeeze(d)
    return std


def split_tensor_dict(
    tensor_dict: dict[str, torch.Tensor | None], num_chunks: int
) -> list[dict[str, torch.Tensor | None]]:
    """
    Splits a dictionary of tensors along the first dimension into `num_chunks` equal parts.

    Example:
    ```python
    >>> x = torch.arange(12).reshape(6, 2)
    >>> y = torch.arange(6).reshape(6, 1)
    >>> tensor_dict = {"x": x, "y": y}
    >>> split_tensor_dict(tensor_dict, 3)
    [
        {"x": tensor([[0, 1], [2, 3]]), "y": tensor([[0], [1]])},
        {"x": tensor([[4, 5], [6, 7]]), "y": tensor([[2], [3]])},
        {"x": tensor([[ 8,  9], [10, 11]]), "y": tensor([[4], [5]])}
    ]
    ```
    """
    first_tensor = next(tensor for tensor in tensor_dict.values() if tensor is not None)
    chunk_size = first_tensor.shape[0] // num_chunks
    chunks = []
    for i in range(num_chunks):
        chunk_dict = {}
        for key, tensor in tensor_dict.items():
            if tensor is not None and (isinstance(tensor, list) or tensor.ndim > 0):
                chunk_dict[key] = tensor[i * chunk_size : (i + 1) * chunk_size]
            elif tensor is not None and tensor.ndim == 0:
                chunk_dict[key] = tensor
            else:
                chunk_dict[key] = None
        chunks.append(chunk_dict)
    return chunks


def shuffle_sequence_dict(seq_dict: dict[str, Sequence | None]) -> dict[str, Sequence | None]:
    """
    Shuffles all sequence-like values in a dictionary along the first dimension in unison.

    Example:
    ```python
    >>> x = torch.arange(6).reshape(3, 2)
    >>> y = ["a", "b", "c"]
    >>> seq_dict = {"x": x, "y": y}
    >>> shuffle_sequence_dict(seq_dict)
    {'x': tensor([[2, 3],
                  [0, 1],
                  [4, 5]]),
     'y': ['b', 'a', 'c']}
    ```
    """
    # Determine batch size from the first non-None sequence
    batch_size = len(next(v for v in seq_dict.values() if v is not None))
    return permute_sequence_dict(seq_dict, torch.randperm(batch_size))


def permute_sequence_dict(
    seq_dict: dict[str, Sequence | None], permutation: torch.Tensor
) -> dict[str, Sequence | None]:
    """
    Reorders all sequence-like values in a dictionary along the first dimension in unison, by `permutation`.

    Example:
    ```python
    >>> x = torch.arange(6).reshape(3, 2)
    >>> y = ["a", "b", "c"]
    >>> permute_sequence_dict({"x": x, "y": y}, torch.tensor([2, 0, 1]))
    {'x': tensor([[4, 5],
                  [0, 1],
                  [2, 3]]),
     'y': ['c', 'a', 'b']}
    ```
    """

    def permute(v: Sequence | None) -> Sequence | None:
        if v is None:
            return None
        if isinstance(v, torch.Tensor) and v.ndim == 0:
            return v
        if isinstance(v, torch.Tensor) and v.ndim >= 1:
            return v[permutation]
        return [v[i] for i in permutation]

    return {key: permute(val) for key, val in seq_dict.items()}


def nanmin(tensor: torch.Tensor) -> torch.Tensor:
    """
    Compute the minimum value of a tensor, ignoring NaNs. This function only supports 1D tensors.

    Args:
        tensor (`torch.Tensor`):
            Input tensor of shape `(N,)`.

    Returns:
        `torch.Tensor`:
            Minimum value of the tensor, ignoring NaNs. Returns NaN if all values are NaN.
    """
    if torch.isnan(tensor).all():
        return torch.tensor(float("nan"), dtype=tensor.dtype, device=tensor.device)
    return torch.min(tensor[~torch.isnan(tensor)])


def nanmax(tensor: torch.Tensor) -> torch.Tensor:
    """
    Compute the maximum value of a tensor, ignoring NaNs. This function only supports 1D tensors.

    Args:
        tensor (`torch.Tensor`):
            Input tensor of shape `(N,)`.

    Returns:
        `torch.Tensor`:
            Maximum value of the tensor, ignoring NaNs. Returns NaN if all values are NaN.
    """
    if torch.isnan(tensor).all():
        return torch.tensor(float("nan"), dtype=tensor.dtype, device=tensor.device)
    return torch.max(tensor[~torch.isnan(tensor)])


def identity(x):
    """Do we really need docs for this?"""
    return x


def split_pixel_values_by_grid(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    """
    Splits `batch["pixel_values"]` into a list of tensors, one per sample, based on `batch["num_images"]`.

    For models with `image_grid_thw` (e.g., Qwen), the grid dimensions determine how many rows of `pixel_values` belong
    to each image. For models with `image_position_ids` instead (e.g., Gemma), `pixel_values` is indexed directly by
    image count. For models with `spatial_shapes` (e.g., LFM2-VL) or with `num_tiles` alone (e.g., InternVL, Inkling),
    tile-indexed tensors are split using `num_tiles`. For models with `target_sizes` (e.g., MiniCPM-V), `pixel_values`
    packs every slice along its last dim and is split there, using `num_tiles` slices per sample. Models with none of
    these store `pixel_values` either flat, one row per image (e.g., LLaVA), in which case it is split by image count,
    or already padded to one row per sample (e.g., Idefics), in which case it is left as is.
    """
    if "pixel_values" not in batch or "num_images" not in batch:
        return batch

    num_images = batch["num_images"]
    pixel_values = batch["pixel_values"]  # [total, feature_dim]

    if "image_grid_thw" in batch:
        lengths = batch["image_grid_thw"].prod(-1).tolist()  # [num_images]
        if sum(lengths) != pixel_values.size(0):
            raise ValueError(
                f"Mismatch: `sum(lengths)` = {sum(lengths)} != `pixel_values.size(0)` = {pixel_values.size(0)}."
            )

        boundaries = [0, *accumulate(num_images)]
        image_grid_thw = batch["image_grid_thw"]  # [total, 3]
        sections = [sum(lengths[boundaries[i] : boundaries[i + 1]]) for i in range(len(num_images))]
        split_pixel_values = list(torch.split(pixel_values, sections, dim=0))
        split_image_grid_thw = list(torch.split(image_grid_thw, num_images, dim=0))
        return {**batch, "pixel_values": split_pixel_values, "image_grid_thw": split_image_grid_thw}

    if "image_position_ids" in batch:
        image_position_ids = batch["image_position_ids"]  # [total]
        split_pixel_values = list(torch.split(pixel_values, num_images, dim=0))
        split_image_position_ids = list(torch.split(image_position_ids, num_images, dim=0))
        return {**batch, "pixel_values": split_pixel_values, "image_position_ids": split_image_position_ids}

    if "spatial_shapes" in batch:
        num_tiles = batch["num_tiles"]
        pixel_attention_mask = batch["pixel_attention_mask"]
        spatial_shapes = batch["spatial_shapes"]
        split_pixel_values = list(torch.split(pixel_values, num_tiles, dim=0))
        split_pixel_attention_mask = list(torch.split(pixel_attention_mask, num_tiles, dim=0))
        split_spatial_shapes = list(torch.split(spatial_shapes, num_tiles, dim=0))
        return {
            **batch,
            "pixel_values": split_pixel_values,
            "pixel_attention_mask": split_pixel_attention_mask,
            "spatial_shapes": split_spatial_shapes,
        }

    if "target_sizes" in batch:
        num_tiles = batch["num_tiles"]
        target_sizes = batch["target_sizes"]
        # MiniCPM-V packs the patches of every slice along the last dim, `patch_size` columns per patch (#8900)
        sections = [s.prod(-1).sum().item() * pixel_values.size(2) for s in torch.split(target_sizes, num_tiles)]
        split_pixel_values = list(torch.split(pixel_values, sections, dim=-1))
        split_target_sizes = list(torch.split(target_sizes, num_tiles, dim=0))
        return {**batch, "pixel_values": split_pixel_values, "target_sizes": split_target_sizes}

    if "num_tiles" in batch:
        num_tiles = batch["num_tiles"]
        return {**batch, "pixel_values": list(torch.split(pixel_values, num_tiles, dim=0))}

    # Models without extra metadata store pixel_values either flat, one row per image (e.g., LLaVA), or already
    # padded to one row per sample (e.g., Idefics, SmolVLM). Only the flat layout needs splitting.
    if pixel_values.size(0) != sum(num_images):
        return batch

    batch = {**batch, "pixel_values": list(torch.split(pixel_values, num_images, dim=0))}
    if "image_sizes" in batch:
        batch = {**batch, "image_sizes": list(torch.split(batch["image_sizes"], num_images, dim=0))}
    return batch


def unsplit_pixel_values_by_grid(batch: dict[str, torch.Tensor | list[torch.Tensor]]) -> dict[str, torch.Tensor]:
    """
    Opposite of `split_pixel_values_by_grid`. Merges a list of tensors in `batch["pixel_values"]` back into a single
    tensor along the first dimension.
    """
    pixel_values = batch.get("pixel_values")
    if isinstance(pixel_values, list):
        # MiniCPM-V (with `target_sizes`) packs pixel_values along the last dim (#8900)
        merged = torch.cat(pixel_values, dim=-1 if "target_sizes" in batch else 0)
        batch = {**batch, "pixel_values": merged}

    image_grid_thw = batch.get("image_grid_thw")
    if isinstance(image_grid_thw, list):
        merged = torch.cat(image_grid_thw, dim=0)
        batch = {**batch, "image_grid_thw": merged}

    image_position_ids = batch.get("image_position_ids")
    if isinstance(image_position_ids, list):
        merged = torch.cat(image_position_ids, dim=0)
        batch = {**batch, "image_position_ids": merged}

    pixel_attention_mask = batch.get("pixel_attention_mask")
    if isinstance(pixel_attention_mask, list):
        merged = torch.cat(pixel_attention_mask, dim=0)
        batch = {**batch, "pixel_attention_mask": merged}

    spatial_shapes = batch.get("spatial_shapes")
    if isinstance(spatial_shapes, list):
        merged = torch.cat(spatial_shapes, dim=0)
        batch = {**batch, "spatial_shapes": merged}

    target_sizes = batch.get("target_sizes")
    if isinstance(target_sizes, list):
        merged = torch.cat(target_sizes, dim=0)
        batch = {**batch, "target_sizes": merged}

    image_sizes = batch.get("image_sizes")
    if isinstance(image_sizes, list):
        merged = torch.cat(image_sizes, dim=0)
        batch = {**batch, "image_sizes": merged}

    return batch


TListOrMapping = TypeVar("TListOrMapping", list, Mapping)


# This function is intentionally not used internally. It is provided as a utility for users whose datasets contain
# `None` values inserted by tabular backends (e.g., Arrow/Parquet) for missing keys in nested structures. This
# situation arises when loading datasets created before `datasets` v4.7.0 (which introduced the Json dtype), or when
# datasets created after that version were saved without using the Json feature. In both cases, users can apply this
# function via `dataset = dataset.with_transform(remove_none_values)` before training to strip the spurious `None`
# values. See the migration guide for more details.
def remove_none_values(example: TListOrMapping) -> TListOrMapping:
    """
    Recursively removes entries with `None` values from a nested structure (list or dictionary).

    Args:
        example (`list` or `Mapping`):
            Input nested structure (list or dictionary) from which to remove `None`.

    Examples:
    ```python
    >>> dataset = dataset.with_transform(remove_none_values)
    ```
    ```python
    >>> [
    ...     {
    ...         "a": {"aa": None, "ab": 1},
    ...         "b": "my_string",
    ...     }
    ... ]
    >>> remove_none_values(example)
    [{'a': {'ab': 1}, 'b': 'my_string'}]
    ```
    """
    if isinstance(example, list):
        return [remove_none_values(value) if isinstance(value, (dict, list)) else value for value in example]
    elif isinstance(example, Mapping):
        return {
            key: remove_none_values(value) if isinstance(value, (dict, list)) else value
            for key, value in example.items()
            if value is not None
        }
    else:
        raise TypeError("Input must be a list or a dictionary.")


def create_model_from_path(
    model_id: str, architecture: _BaseAutoModelClass | None = None, **kwargs
) -> PreTrainedModel:
    """
    Create a model from a given path using the specified initialization arguments.

    Args:
        model_id (`str`):
            Path to the model. Can be either a local directory or a model identifier from the Hugging Face Hub.
        architecture (`_BaseAutoModelClass`, *optional*):
            Model architecture class to instantiate. The model is initialized using the `from_pretrained` method of
            this class. If `None`, the architecture will be inferred from the model's configuration.
        kwargs (`dict`):
            Initialization keyword arguments to pass to the model's `from_pretrained` method. When `'dtype'` is
            specified, it can be either a `torch.dtype` or one of the strings: `'bfloat16'`, `'float16'`, `'float32'`,
            or `'auto'`. If not explicitly set, `dtype` defaults to `'float32'`. A checkpoint quantized in MXFP4 or FP8
            is loaded dequantized, unless `'quantization_config'` is set.

    Returns:
        [`~transformers.PreTrainedModel`]:
            The instantiated model.
    """
    # The config decides how the weights load, so it comes from the revision they load from
    config = AutoConfig.from_pretrained(
        model_id, revision=kwargs.get("revision"), trust_remote_code=kwargs.get("trust_remote_code", False)
    )
    # A quantized checkpoint is a serving artifact: neither MXFP4 nor FP8 weights train in place, so the checkpoint is
    # loaded dequantized, unless the caller chose how to load it with `quantization_config`
    dequantizers = {"mxfp4": Mxfp4Config, "fp8": FineGrainedFP8Config}
    quant_method = config.to_dict().get("quantization_config", {}).get("quant_method")
    if quant_method in dequantizers and "quantization_config" not in kwargs:
        if quant_method == "fp8" and Version(transformers.__version__) < Version("5.0.0"):
            raise ValueError(f"`{model_id}` is quantized in FP8, and dequantizing it needs transformers>=5.0.0.")
        kwargs["quantization_config"] = dequantizers[quant_method](dequantize=True)
    dtype = kwargs.get("dtype", "float32")
    if isinstance(dtype, torch.dtype) or dtype == "auto" or dtype is None:
        pass  # dtype is already a torch.dtype or "auto" or None
    elif isinstance(dtype, str) and dtype in ["bfloat16", "float16", "float32"]:
        kwargs["dtype"] = getattr(torch, dtype)
    else:
        raise ValueError(
            "Invalid `dtype` passed to the config. Expected either `'auto'` or a string representing "
            f"a valid `torch.dtype` (e.g., `'float32'`), but got {dtype}."
        )
    # transformers 5.2/5.3 pin a kernels<0.11 that fails to load the Hub kernels (fixed in 5.4.0, transformers#44887)
    if kwargs.get("use_kernels") and Version("5.2.0") <= Version(transformers.__version__) < Version("5.4.0"):
        raise ValueError(
            "`use_kernels=True` requires transformers>=5.4.0: 5.2.0 and 5.3.0 fail to load the Hub kernels."
        )
    # Respect CPU-only execution: device_map="auto" dispatches the model to the GPU even when the user requested
    # use_cpu=True, which later splits models across devices (e.g., a teacher placed on CPU vs. a student on GPU).
    # On MPS, "auto" segfaults when casting bf16 weights to float32 (huggingface/transformers#48029).
    if "device_map" not in kwargs:
        kwargs["device_map"] = None if PartialState().device.type in ("cpu", "mps") else "auto"
    if architecture is None:
        # Best effort to infer architecture from config, but we fall back to AutoModelForCausalLM if we can't find it
        architecture = getattr(transformers, config.architectures[0], None)
        if architecture is None:
            # Remote-code checkpoint: the architecture name lives in the dynamic module, not in
            # `transformers`. Pick the most specific auto class declared in `config.auto_map`.
            auto_map = config.auto_map or {}
            for candidate in (AutoModelForImageTextToText, AutoModelForCausalLM):
                if candidate.__name__ in auto_map:
                    architecture = candidate
                    break
            else:
                architecture = AutoModelForCausalLM
    model = architecture.from_pretrained(model_id, **kwargs)
    # transformers 5.3.0 skips tying remote-code tied embeddings, leaving them on meta (transformers#44469)
    if Version(transformers.__version__) == Version("5.3.0"):
        model.tie_weights()
    return model


def hash_module(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for _, tensor in sorted(module.state_dict().items()):
        tensor = tensor.cpu()
        h.update(str(tensor.dtype).encode())
        if tensor.dtype in [torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2]:
            tensor = tensor.to(torch.float32)
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def get_config_model_id(config: PretrainedConfig) -> str:
    """
    Retrieve the model identifier from a given model configuration.

    Args:
        config ([`~transformers.PreTrainedConfig`]):
            Configuration from which to extract the model identifier.

    Returns:
        `str`:
            The model identifier associated with the model configuration.
    """
    return getattr(config, "_name_or_path", "")


def model_accepts_images(model: PreTrainedModel) -> bool:
    """
    Whether a model takes images as input, so that its processing class is a processor rather than a tokenizer.

    A multimodal checkpoint loaded as a language model alone (e.g., Qwen3.5 with `AutoModelForCausalLM`) does not.

    Args:
        model ([`~transformers.PreTrainedModel`]):
            Model to inspect.

    Returns:
        `bool`:
            Whether the model takes images as input.
    """
    # Before transformers 5.21, several VLMs (e.g., Qwen3.5) report `input_modalities == "text"`, see
    # huggingface/transformers#49677
    if Version(transformers.__version__) < Version("5.21.0"):
        return "vision_config" in model.config.sub_configs
    else:
        return "image" in model.input_modalities


@contextmanager
def global_then_local_main_first():
    """
    Context manager that lets the global main process run the block first, then the local main of each node, then
    everyone else. Both scopes of `PartialState.main_process_first`, one after the other.

    Work that writes to a cache only has to happen once per cache the processes can read. The global main goes first,
    which is enough when the cache is shared. The local mains then go first, so a cache on node-local disk costs one
    pass per node rather than one per process.
    """
    state = PartialState()
    with state.main_process_first(), state.local_main_process_first():
        yield


def is_adapter_zero_initialized(model: "PeftModel", adapter_name: str = "default") -> bool:
    """
    Whether an adapter still carries its initialization, i.e., every `lora_B`-style matrix is zero, so that the adapter
    computes `base + 0` and the model's output equals the base model's.

    This is what lets an adapter-based trainer use the base model as its reference instead of keeping a frozen copy of
    an untrained adapter.

    Args:
        model ([`~peft.PeftModel`]):
            PEFT model to inspect.
        adapter_name (`str`, *optional*, defaults to `"default"`):
            Name of the adapter to inspect.

    Returns:
        `bool`: whether the adapter is zero-initialized.
    """
    for name, param in model.named_parameters():
        # The adapter name is a component of the parameter name, in the middle (`lora_B.default.weight`) or last
        # (`lora_embedding_B.default`)
        if adapter_name not in name.split("."):
            continue
        # One matrix of each pair starts at zero, so their product is zero: `lora_B` for linear layers,
        # `lora_embedding_A` for embeddings. Anything else in the adapter (DoRA magnitudes, trainable tokens,
        # `modules_to_save`) changes the output, so it counts as initialized.
        if "lora_B" in name or "lora_embedding_A" in name:
            if param.abs().max() != 0:
                return False
        elif "lora_A" not in name and "lora_embedding_B" not in name:
            return False
    return True


@contextmanager
def use_adapter(model: "PeftModel", adapter_name: str | None):
    """
    Context manager to temporarily set and reset the active adapter in a PEFT model.

    Args:
        model ([`~peft.PeftModel`]):
            PEFT model to manage.
        adapter_name (`str` or `None`):
            Name of the adapter to set as active. If `None`, the context manager will disable all adapters.

    Example:
    ```python
    >>> from trl.trainer.utils import use_adapter
    >>> from peft import AutoPeftModelForCausalLM
    >>> import torch

    >>> model = AutoPeftModelForCausalLM.from_pretrained("path/to/model")
    >>> input_ids = torch.tensor([[1, 2, 3]])
    >>> with use_adapter(model, "adapter_name"):
    ...     outputs = model(input_ids)
    ```
    """

    if not is_peft_available():
        raise ImportError(
            "You're trying to use a PEFT adapter but PEFT is not installed. Please install it with `pip install peft`."
        )
    if adapter_name is None:
        with model.disable_adapter():
            yield
    else:
        previous_adapter = model.active_adapter
        model.set_adapter(adapter_name)
        try:
            yield
        finally:
            model.set_adapter(previous_adapter)


def start_event_loop_in_daemon(
    name: str | None = None,
) -> tuple[threading.Thread, asyncio.AbstractEventLoop, threading.Event]:
    """
    This function creates a new daemon thread that runs the provided event loop.

    Args:
        name (`str`, *optional*):
            Name of the thread. If `None`, the default thread naming will be used.

    Returns:
        `threading.Thread`:
            The thread running the event loop.
        `asyncio.AbstractEventLoop`:
            The event loop being run in the thread.
        `threading.Event`:
            An event that is set when the loop is ready.
    """
    loop = asyncio.new_event_loop()
    loop_ready_event = threading.Event()

    def run_loop():
        asyncio.set_event_loop(loop)
        loop_ready_event.set()
        loop.run_forever()

    thread = threading.Thread(target=run_loop, name=name, daemon=True)
    thread.start()
    return thread, loop, loop_ready_event


def shutdown_event_loop_in_daemon(
    thread: threading.Thread | None,
    loop: asyncio.AbstractEventLoop | None,
) -> None:
    """
    Shutdown an asyncio event loop running in a separate thread.

    This function stops the event loop and waits for the associated thread to finish execution.

    Args:
        thread (`threading.Thread`):
            The thread running the event loop.
        loop (`asyncio.AbstractEventLoop`):
            The asyncio event loop to shut down.
    """
    if loop is None or thread is None:
        return
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)


_CHUNKED_LOGPROB_CHUNK_SIZE = 32768
_ADAPTER_LOGPROB_CHUNK_SIZE = 512


def _can_project_lora_functionally(lm_head: torch.nn.Module, param_names: tuple[str, ...]) -> bool:
    """
    Whether `lm_head` can be projected purely functionally with `F.linear` / `F.dropout`, avoiding submodule `__call__`
    invocations whose DeepSpeed ZeRO-3 / FSDP2 hooks would fire once per chunk and deadlock across ranks with differing
    valid-token counts.
    """
    if not (is_peft_available() and isinstance(lm_head, LoraLayer)):
        return False
    if type(lm_head.get_base_layer()) is not torch.nn.Linear:
        return False
    if "base_layer.weight" not in param_names:
        return False
    lora_variant = getattr(lm_head, "lora_variant", {})
    use_dora = getattr(lm_head, "use_dora", {})
    for adapter in lm_head.active_adapters:
        if adapter not in lm_head.lora_A:
            continue
        if adapter in lora_variant and not use_dora.get(adapter, False):
            return False
    return True


def _project_adapter_chunk(
    lm_head: torch.nn.Module,
    call_params: dict[str, torch.Tensor],
    chunk_hidden: torch.Tensor,
    is_functional_lora: bool,
) -> torch.Tensor:
    autocast_enabled = torch.is_autocast_enabled(chunk_hidden.device.type)
    if not is_functional_lora:
        if not autocast_enabled:
            base_w = call_params.get("base_layer.weight")
            if base_w is not None and base_w.is_floating_point() and base_w.dtype != chunk_hidden.dtype:
                call_params = {
                    k: (v.to(chunk_hidden.dtype) if v.is_floating_point() and v.dtype != chunk_hidden.dtype else v)
                    for k, v in call_params.items()
                }
        return functional_call(lm_head, call_params, (chunk_hidden,))

    base_weight = call_params["base_layer.weight"]
    base_bias = call_params.get("base_layer.bias")
    if getattr(lm_head, "fan_in_fan_out", False):
        base_weight = base_weight.T
    # Under FSDP2 `MixedPrecisionPolicy(param_dtype=bf16)` (no `torch.autocast`), `chunk_hidden` is bf16 while
    # `full_tensor()` returns fp32 master weights; cast base weights to `chunk_hidden.dtype` like `_ChunkedLogProbFunction`.
    if not autocast_enabled:
        if base_weight.dtype != chunk_hidden.dtype:
            base_weight = base_weight.to(chunk_hidden.dtype)
        if base_bias is not None and base_bias.dtype != chunk_hidden.dtype:
            base_bias = base_bias.to(chunk_hidden.dtype)
    result = F.linear(chunk_hidden, base_weight, base_bias)
    result_dtype = result.dtype

    use_dora = getattr(lm_head, "use_dora", {})
    x = chunk_hidden
    for adapter in lm_head.active_adapters:
        if adapter not in lm_head.lora_A:
            continue
        lora_a_weight = call_params[f"lora_A.{adapter}.weight"]
        lora_a_bias = call_params.get(f"lora_A.{adapter}.bias")
        lora_b_weight = call_params[f"lora_B.{adapter}.weight"]
        lora_b_bias = call_params.get(f"lora_B.{adapter}.bias")
        scaling = lm_head.scaling[adapter]
        dropout = lm_head.lora_dropout[adapter]
        x = lm_head._cast_input_dtype(x, lora_a_weight.dtype)
        if not autocast_enabled:
            if lora_a_weight.dtype != x.dtype:
                lora_a_weight = lora_a_weight.to(x.dtype)
            if lora_a_bias is not None and lora_a_bias.dtype != x.dtype:
                lora_a_bias = lora_a_bias.to(x.dtype)
            if lora_b_weight.dtype != x.dtype:
                lora_b_weight = lora_b_weight.to(x.dtype)
            if lora_b_bias is not None and lora_b_bias.dtype != x.dtype:
                lora_b_bias = lora_b_bias.to(x.dtype)

        if use_dora.get(adapter, False):
            if isinstance(dropout, torch.nn.Dropout) and dropout.p > 0 and lm_head.training:
                x_dora = F.dropout(x, p=dropout.p, training=True)
                base_result = F.linear(x_dora, base_weight.to(x_dora.dtype))
            else:
                x_dora = x
                base_result = result - base_bias if base_bias is not None else result
            lora_weight = (lora_b_weight @ lora_a_weight).to(x_dora.dtype)
            weight_norm = torch.linalg.norm(base_weight.to(x_dora.dtype) + scaling * lora_weight.detach(), dim=1)
            weight_norm = weight_norm.to(x_dora.dtype).detach()
            magnitude = call_params[f"lora_magnitude_vector.{adapter}.weight"]
            mag_norm_scale = (magnitude / weight_norm).view(1, -1)
            lora_result = F.linear(F.linear(x_dora, lora_a_weight, lora_a_bias), lora_b_weight, lora_b_bias)
            result = result + (mag_norm_scale - 1) * base_result + mag_norm_scale * lora_result * scaling
        else:
            x_drop = (
                F.dropout(x, p=dropout.p, training=True)
                if isinstance(dropout, torch.nn.Dropout) and dropout.p > 0 and lm_head.training
                else x
            )
            lora_result = F.linear(F.linear(x_drop, lora_a_weight, lora_a_bias), lora_b_weight, lora_b_bias)
            result = result + lora_result * scaling

    return result.to(result_dtype)


def _adapter_chunk_outputs(
    lm_head: torch.nn.Module,
    call_params: dict[str, torch.Tensor],
    chunk_hidden: torch.Tensor,
    chunk_targets: torch.Tensor,
    chunk_support_ids: torch.Tensor | None,
    chunk_score_ids: torch.Tensor | None,
    temperature: float,
    final_logit_softcapping: float | None,
    logit_scale: float,
    outputs: tuple[str, ...],
    vocab_size: int | None,
    compute_non_diff: bool,
    is_functional_lora: bool,
) -> tuple[torch.Tensor | None, ...]:
    logits = _project_adapter_chunk(lm_head, call_params, chunk_hidden, is_functional_lora)
    if vocab_size is not None:
        logits = logits[:, :vocab_size]
    z = logits.float() * logit_scale
    if final_logit_softcapping is not None:
        z = final_logit_softcapping * torch.tanh(z / final_logit_softcapping)
    z = z * (1.0 / temperature)

    log_z = torch.logsumexp(z, dim=-1)
    if chunk_support_ids is not None:
        vocab = z.shape[-1]
        valid = (chunk_support_ids >= 0) & (chunk_support_ids < vocab)
        in_support = torch.zeros((z.shape[0], vocab), device=z.device, dtype=torch.int8)
        in_support.scatter_add_(1, chunk_support_ids.clamp(0, vocab - 1), valid.to(torch.int8))
        norm_log_z = torch.logsumexp(z.masked_fill(in_support == 0, float("-inf")), dim=-1)
    else:
        norm_log_z = log_z

    chunk_log_probs = z.gather(-1, chunk_targets.unsqueeze(-1)).squeeze(-1) - norm_log_z

    chunk_entropy = None
    if "entropy" in outputs:
        p = (z - log_z.unsqueeze(-1)).exp()
        chunk_entropy = log_z - (p * z).sum(dim=-1)

    chunk_log_sum_sq_probs = None
    chunk_mean_logits = None
    chunk_is_top1 = None
    if compute_non_diff:
        with torch.no_grad():
            if "log_sum_sq_probs" in outputs:
                chunk_log_sum_sq_probs = torch.logsumexp(2.0 * z, dim=-1) - 2.0 * log_z
            if "mean_logits" in outputs:
                chunk_mean_logits = z.mean(dim=-1)
            if "is_top1" in outputs:
                chunk_is_top1 = z.argmax(dim=-1) == chunk_targets

    chunk_score_log_probs = None
    if chunk_score_ids is not None:
        chunk_score_log_probs = (z.gather(-1, chunk_score_ids.clamp(min=0)) - norm_log_z.unsqueeze(-1)).masked_fill(
            chunk_score_ids < 0, 0.0
        )

    return (
        chunk_log_probs,
        chunk_entropy,
        chunk_log_sum_sq_probs,
        chunk_mean_logits,
        chunk_is_top1,
        chunk_score_log_probs,
    )


class _ChunkedAdapterLogProbFunction(torch.autograd.Function):
    """
    Token-chunked per-token log-probabilities through a PEFT `BaseTunerLayer` `lm_head`, keeping peak logits memory at
    `O(chunk_size * vocab)` while entering `maybe_gather_lm_head_ctx` once in forward and once in backward so ZeRO-3
    collectives remain rank-consistent even when per-rank valid token counts differ.
    """

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        support_ids: torch.Tensor | None,
        score_ids: torch.Tensor | None,
        lm_head: torch.nn.Module,
        param_names: tuple[str, ...],
        raw_params: tuple[torch.nn.Parameter, ...],
        temperature: float,
        chunk_size: int,
        final_logit_softcapping: float | None,
        logit_scale: float,
        outputs: tuple[str, ...],
        vocab_size: int | None,
        cast_lm_head_to_fp32: bool,
        *param_tensors: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        ctx.set_materialize_grads(False)
        device = hidden.device
        device_type = device.type
        autocast_enabled = torch.is_autocast_enabled(device_type)
        autocast_dtype = torch.get_autocast_dtype(device_type) if autocast_enabled else None
        num_tokens = hidden.shape[0]
        is_functional_lora = _can_project_lora_functionally(lm_head, param_names)
        num_chunks = (num_tokens + chunk_size - 1) // chunk_size
        max_chunks = num_chunks
        if not is_functional_lora and torch.distributed.is_available() and torch.distributed.is_initialized():
            chunks_t = torch.tensor(num_chunks, device=device, dtype=torch.int64)
            torch.distributed.all_reduce(chunks_t, op=torch.distributed.ReduceOp.MAX)
            max_chunks = int(chunks_t.item())
        save_rng = (
            any(ctx.needs_input_grad)
            and lm_head.training
            and any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in lm_head.modules())
        )
        rng_states: list[tuple[torch.Tensor, list[int], list[torch.Tensor]]] = []

        # `_chunked_adapter_logprobs` wraps `.apply(...)` in `maybe_gather_lm_head_ctx` so ZeRO-3 params already have
        # full shapes when PyTorch records `input_metadata` at `.apply(...)` entry.
        with torch.no_grad():
            call_params = {
                name: (p.float() if cast_lm_head_to_fp32 and p.is_floating_point() else p)
                for name, p in zip(param_names, param_tensors, strict=True)
            }
            if num_tokens == 0:
                log_probs = torch.empty((0,), device=device, dtype=torch.float32)
                entropy = torch.empty((0,), device=device, dtype=torch.float32) if "entropy" in outputs else None
                log_sum_sq_probs = (
                    torch.empty((0,), device=device, dtype=torch.float32) if "log_sum_sq_probs" in outputs else None
                )
                mean_logits = (
                    torch.empty((0,), device=device, dtype=torch.float32) if "mean_logits" in outputs else None
                )
                is_top1 = torch.empty((0,), device=device, dtype=torch.bool) if "is_top1" in outputs else None
                score_log_probs = (
                    torch.empty((0, score_ids.shape[1]), device=device, dtype=torch.float32)
                    if score_ids is not None
                    else None
                )
            else:
                chunks = []
                for start in range(0, num_tokens, chunk_size):
                    end = min(start + chunk_size, num_tokens)
                    if save_rng:
                        devs, dev_states = get_device_states(hidden)
                        rng_states.append((torch.get_rng_state(), devs, dev_states))
                    chunks.append(
                        _adapter_chunk_outputs(
                            lm_head,
                            call_params,
                            hidden[start:end],
                            targets[start:end],
                            support_ids[start:end] if support_ids is not None else None,
                            score_ids[start:end] if score_ids is not None else None,
                            temperature,
                            final_logit_softcapping,
                            logit_scale,
                            outputs,
                            vocab_size,
                            compute_non_diff=True,
                            is_functional_lora=is_functional_lora,
                        )
                    )
                if len(chunks) == 1:
                    log_probs, entropy, log_sum_sq_probs, mean_logits, is_top1, score_log_probs = chunks[0]
                else:
                    log_probs, entropy, log_sum_sq_probs, mean_logits, is_top1, score_log_probs = (
                        None if chunks[0][i] is None else torch.cat([c[i] for c in chunks], dim=0) for i in range(6)
                    )
            # For non-LoRA fallback tuners that invoke submodule hooks via `functional_call`, pad shorter ranks with
            # zero-token calls so every rank fires the same number of submodule hooks.
            for _ in range(max_chunks - num_chunks):
                _project_adapter_chunk(lm_head, call_params, hidden[:0], is_functional_lora=False)

        ctx.save_for_backward(hidden, targets, support_ids, score_ids, *param_tensors)
        ctx.lm_head = lm_head
        ctx.param_names = param_names
        ctx.raw_params = raw_params
        ctx.temperature = temperature
        ctx.chunk_size = chunk_size
        ctx.final_logit_softcapping = final_logit_softcapping
        ctx.logit_scale = logit_scale
        ctx.outputs = outputs
        ctx.vocab_size = vocab_size
        ctx.cast_lm_head_to_fp32 = cast_lm_head_to_fp32
        ctx.device_type = device_type
        ctx.autocast_enabled = autocast_enabled
        ctx.autocast_dtype = autocast_dtype
        ctx.rng_states = rng_states
        ctx.is_functional_lora = is_functional_lora
        ctx.max_chunks = max_chunks
        ctx.mark_non_differentiable(*(x for x in (log_sum_sq_probs, mean_logits, is_top1) if x is not None))
        return log_probs, entropy, log_sum_sq_probs, mean_logits, is_top1, score_log_probs

    @staticmethod
    def backward(ctx, grad_log_probs, grad_entropy, _grad_sq, _grad_mean, _grad_top1, grad_score):  # type: ignore
        hidden, targets, support_ids, score_ids, *param_tensors = ctx.saved_tensors
        lm_head = ctx.lm_head
        param_names = ctx.param_names
        raw_params = ctx.raw_params
        # FSDP pre-forward replaces parameters on its first unshard; do it before functional_call swaps in leaves.
        if not ctx.is_functional_lora and isinstance(lm_head, FSDPModule):
            lm_head.unshard()
        needs_hidden_grad = ctx.needs_input_grad[0]
        needs_param_grads = ctx.needs_input_grad[14:]
        num_tokens = hidden.shape[0]
        has_any_grad = grad_log_probs is not None or grad_entropy is not None or grad_score is not None

        autocast_ctx = (
            torch.autocast(ctx.device_type, dtype=ctx.autocast_dtype, enabled=True)
            if ctx.autocast_enabled
            else torch.autocast(ctx.device_type, enabled=False)
        )
        # Enter `maybe_gather_lm_head_ctx` exactly once across all ranks regardless of `num_tokens`.
        with align_module_device(lm_head), maybe_gather_lm_head_ctx(*raw_params):
            grad_hidden = (
                torch.zeros(hidden.shape, device=hidden.device, dtype=torch.float32) if needs_hidden_grad else None
            )
            grad_params: list[torch.Tensor | None] = [None] * len(param_tensors)
            bwd_calls = 0
            if has_any_grad and (needs_hidden_grad or any(needs_param_grads)):
                active_param_indices = [i for i, need in enumerate(needs_param_grads) if need]
                base_call_params = {}
                for name, p, need in zip(param_names, param_tensors, needs_param_grads, strict=True):
                    if not need:
                        base_call_params[name] = (
                            p.detach().float() if ctx.cast_lm_head_to_fp32 and p.is_floating_point() else p.detach()
                        )
                if num_tokens == 0:
                    # Run a zero-token projection so active adapter params receive connected zero gradients (needed by
                    # DDP/FSDP2/ZeRO-3) while inactive trainable adapters keep `None` gradients, matching `lm_head`.
                    if active_param_indices:
                        with torch.enable_grad(), autocast_ctx:
                            diff_params = [
                                param_tensors[i].detach().requires_grad_(True) for i in active_param_indices
                            ]
                            call_params = dict(base_call_params)
                            for i, p_leaf in zip(active_param_indices, diff_params, strict=True):
                                call_params[param_names[i]] = (
                                    p_leaf.float()
                                    if ctx.cast_lm_head_to_fp32 and p_leaf.is_floating_point()
                                    else p_leaf
                                )
                            zero_logits = _project_adapter_chunk(
                                lm_head, call_params, hidden[:0].detach(), ctx.is_functional_lora
                            )
                            bwd_calls += 1
                            if zero_logits.requires_grad:
                                grads = torch.autograd.grad(zero_logits.sum(), diff_params, allow_unused=True)
                                for i, g in zip(active_param_indices, grads, strict=True):
                                    if g is not None:
                                        grad_params[i] = g.float()
                else:
                    backward_outputs = ("entropy",) if grad_entropy is not None else ()
                    chunk_size = ctx.chunk_size
                    for chunk_idx, start in enumerate(range(0, num_tokens, chunk_size)):
                        end = min(start + chunk_size, num_tokens)
                        with torch.enable_grad(), autocast_ctx:
                            chunk_hidden = hidden[start:end].detach().requires_grad_(needs_hidden_grad)
                            diff_params = [
                                param_tensors[i].detach().requires_grad_(True) for i in active_param_indices
                            ]
                            call_params = dict(base_call_params)
                            for i, p_leaf in zip(active_param_indices, diff_params, strict=True):
                                call_params[param_names[i]] = (
                                    p_leaf.float()
                                    if ctx.cast_lm_head_to_fp32 and p_leaf.is_floating_point()
                                    else p_leaf
                                )

                            if ctx.rng_states:
                                cpu_state, devs, dev_states = ctx.rng_states[chunk_idx]
                                rng_ctx = torch.random.fork_rng(devices=devs, device_type=ctx.device_type)
                            else:
                                rng_ctx = nullcontext()
                            with rng_ctx:
                                if ctx.rng_states:
                                    torch.set_rng_state(cpu_state)
                                    set_device_states(devs, dev_states, device_type=ctx.device_type)
                                c_lp, c_ent, _, _, _, c_score = _adapter_chunk_outputs(
                                    lm_head,
                                    call_params,
                                    chunk_hidden,
                                    targets[start:end],
                                    support_ids[start:end] if support_ids is not None else None,
                                    score_ids[start:end]
                                    if (score_ids is not None and grad_score is not None)
                                    else None,
                                    ctx.temperature,
                                    ctx.final_logit_softcapping,
                                    ctx.logit_scale,
                                    backward_outputs,
                                    ctx.vocab_size,
                                    compute_non_diff=False,
                                    is_functional_lora=ctx.is_functional_lora,
                                )
                                bwd_calls += 1

                            terms = []
                            if grad_log_probs is not None:
                                terms.append((c_lp * grad_log_probs[start:end].float()).sum())
                            if grad_entropy is not None and c_ent is not None:
                                terms.append((c_ent * grad_entropy[start:end].float()).sum())
                            if grad_score is not None and c_score is not None:
                                terms.append((c_score * grad_score[start:end].float()).sum())
                            chunk_obj = sum(terms)
                            if chunk_obj.requires_grad:
                                diff_inputs = ([chunk_hidden] if needs_hidden_grad else []) + diff_params
                                grads = torch.autograd.grad(chunk_obj, diff_inputs, allow_unused=True)
                                offset = 0
                                if needs_hidden_grad:
                                    if grads[0] is not None:
                                        grad_hidden[start:end] = grads[0].float()
                                    offset = 1
                                for i, g in zip(active_param_indices, grads[offset:], strict=True):
                                    if g is not None:
                                        if grad_params[i] is None:
                                            grad_params[i] = g.float()
                                        else:
                                            grad_params[i].add_(g.float())

            if not ctx.is_functional_lora and bwd_calls < ctx.max_chunks:
                pad_active_indices = [i for i, need in enumerate(needs_param_grads) if need]
                pad_base_params = {
                    name: (p.detach().float() if ctx.cast_lm_head_to_fp32 and p.is_floating_point() else p.detach())
                    for name, p, need in zip(param_names, param_tensors, needs_param_grads, strict=True)
                    if not need
                }
                # Run padded zero-token chunks with `enable_grad` + `autograd.grad` so shorter ranks execute the exact
                # same forward-and-backward submodule hook schedule as longer ranks without mutating `grad_params`.
                for _ in range(ctx.max_chunks - bwd_calls):
                    with torch.enable_grad(), autocast_ctx:
                        dummy_hidden = hidden[:0].detach().requires_grad_(needs_hidden_grad)
                        diff_params = [param_tensors[i].detach().requires_grad_(True) for i in pad_active_indices]
                        call_params = dict(pad_base_params)
                        for i, p_leaf in zip(pad_active_indices, diff_params, strict=True):
                            call_params[param_names[i]] = (
                                p_leaf.float() if ctx.cast_lm_head_to_fp32 and p_leaf.is_floating_point() else p_leaf
                            )
                        dummy_logits = _project_adapter_chunk(
                            lm_head, call_params, dummy_hidden, is_functional_lora=False
                        )
                        if dummy_logits.requires_grad:
                            diff_inputs = ([dummy_hidden] if needs_hidden_grad else []) + diff_params
                            torch.autograd.grad(dummy_logits.sum(), diff_inputs, allow_unused=True)

            out_grad_hidden = grad_hidden.to(hidden.dtype) if grad_hidden is not None else None
            out_grad_params = tuple(
                g.to(p.dtype) if g is not None else None for g, p in zip(grad_params, param_tensors, strict=True)
            )

        return (
            out_grad_hidden,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            *out_grad_params,
        )


class _GatherAdapterParam(torch.autograd.Function):
    """Gather an FSDP parameter while preserving unused gradients and averaging rank-local gradients.

    `full_tensor()` assumes replicated gradients by default. Its unused-gradient path can also materialize a plain
    tensor for a DTensor redistribution, so handle both cases explicitly.
    """

    @staticmethod
    def forward(ctx, param):
        ctx.set_materialize_grads(False)
        ctx.mesh = param.device_mesh
        ctx.placements = param.placements
        return param.full_tensor()

    @staticmethod
    def backward(ctx, grad):
        if grad is None:
            return None
        return DTensor.from_local(grad / ctx.mesh.size(), ctx.mesh, [Partial()] * ctx.mesh.ndim).redistribute(
            placements=ctx.placements
        )


def _chunked_adapter_logprobs(
    hidden: torch.Tensor,
    lm_head: torch.nn.Module,
    targets: torch.Tensor,
    temperature: float,
    chunk_size: int,
    final_logit_softcapping: float | None,
    logit_scale: float,
    outputs: tuple[str, ...],
    support_ids: torch.Tensor | None,
    score_ids: torch.Tensor | None,
    vocab_size: int | None,
    cast_lm_head_to_fp32: bool,
    fwd_module: torch.nn.Module | None = None,
) -> tuple[torch.Tensor | None, ...]:
    named_params = list(lm_head.named_parameters())
    param_names = tuple(name for name, _ in named_params)
    raw_params = tuple(p for _, p in named_params)
    # Gather FSDP2 DTensors once. The backward averages rank-local contributions and leaves unused adapters as None.
    param_tensors = tuple(_GatherAdapterParam.apply(p) if isinstance(p, DTensor) else p for p in raw_params)
    # Gather ZeRO-3 parameters *outside* `.apply(...)` (matching `_ChunkedLogProbFunction`) so PyTorch autograd
    # records full parameter shapes in `input_metadata` instead of partitioned `shape=[0]`, and register them as
    # external parameters on `fwd_module` so ZeRO-3 keeps them gathered through backward `AccumulateGrad`.
    with maybe_gather_lm_head_ctx(*raw_params, fwd_module=fwd_module):
        return _ChunkedAdapterLogProbFunction.apply(
            hidden,
            targets,
            support_ids,
            score_ids,
            lm_head,
            param_names,
            raw_params,
            temperature,
            chunk_size,
            final_logit_softcapping,
            logit_scale,
            outputs,
            vocab_size,
            cast_lm_head_to_fp32,
            *param_tensors,
        )


@dataclass
class FusedCausalLMOutput(ModelOutput):
    """
    Output of a model given a fused LM head with [`add_fused_lm_head`] and called with `fused_lm_head=True`. Every
    per-token field is zero where the label is `-100`. Per-token fields not listed in `outputs` are `None`.

    Args:
        loss (`torch.Tensor`):
            Negative log-likelihood under the temperature-scaled distribution, summed over the non-ignored tokens and
            divided by `num_items_in_batch` (their count when not passed), plus the MoE load-balancing loss weighted by
            the config's `router_aux_loss_coef` when router logits are requested. At `temperature=1.0`, this is the
            loss the model's own forward computes.
        log_probs (`torch.Tensor` of shape `(batch, seq_len - 1)`, or `(batch, seq_len)` with `shift_labels`):
            Log-probability of each next-token label.
        entropy (`torch.Tensor`, same shape as `log_probs`):
            Entropy of the next-token distribution.
        log_sum_sq_probs (`torch.Tensor`, same shape as `log_probs`):
            `log(sum_v p_v^2)` of the next-token distribution, without gradient.
        mean_logits (`torch.Tensor`, same shape as `log_probs`):
            Mean of the temperature-scaled next-token logits over the vocabulary, without gradient.
        is_top1 (`torch.Tensor`, same shape as `log_probs`):
            Whether the label is the most likely next token.
        score_log_probs (`torch.Tensor` of shape `(*log_probs.shape, K)`):
            Log-probability of each token of the `score_ids` given to the forward, normalized like `log_probs`, `0` at
            padding.
        label_mask (`torch.Tensor`, same shape as `log_probs`):
            Whether the label is not `-100`. Prompt-learning PEFT pads the labels, so this can count one more token per
            sequence than the caller's labels.
        aux_loss (`torch.Tensor`, *optional*):
            MoE load-balancing loss, when called with `output_router_logits=True`.
    """

    loss: torch.Tensor | None = None
    log_probs: torch.Tensor | None = None
    entropy: torch.Tensor | None = None
    log_sum_sq_probs: torch.Tensor | None = None
    mean_logits: torch.Tensor | None = None
    is_top1: torch.Tensor | None = None
    score_log_probs: torch.Tensor | None = None
    label_mask: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None


def add_fused_lm_head(
    model: PreTrainedModel,
    temperature: float = 1.0,
    cast_lm_head_to_fp32: bool = False,
    outputs: tuple[str, ...] = ("log_probs",),
) -> None:
    """
    Add a fused LM head to `model`: `model(..., labels=labels, fused_lm_head=True)` returns per-token log-probabilities
    instead of logits, without materializing the `(batch, seq_len, vocab)` logits.

    With `fused_lm_head=True`, the forward runs the backbone and projects through the LM head, in tiles, only the
    positions whose next-token label is not `-100`, and returns a [`FusedCausalLMOutput`]. Pre-shifted `shift_labels`,
    as passed under context or sequence parallelism, are scored without shifting. Without it, the forward is the
    original one, so generation is unchanged. Works on the base model, whether added before or after wrapping it with
    PEFT.

    `support_ids`, a `(batch, seq_len, K)` tensor of token ids padded with `-1`, is the support each token was sampled
    from: the tokens left after top-k/top-p truncation. Given, the log-probabilities are normalized over that set
    rather than the whole vocabulary, as the sampler's were. It is aligned with `input_ids` and shifted like `labels`.

    `score_ids`, a `(batch, seq_len, K)` tensor of token ids padded with `-1`, asks for the log-probability of those
    tokens at each position as well, returned as `score_log_probs` and normalized like `log_probs`. It is aligned and
    shifted like `support_ids`.

    For MoE models, `loss` includes the load-balancing loss weighted by `router_aux_loss_coef`, the one of the model
    config unless passed to the forward.

    Args:
        model ([`~transformers.PreTrainedModel`]):
            Causal language model to patch.
        temperature (`float`, *optional*, defaults to `1.0`):
            Temperature the logits are divided by.
        cast_lm_head_to_fp32 (`bool`, *optional*, defaults to `False`):
            Whether to run the LM head projection in float32, outside autocast.
        outputs (`tuple[str, ...]`, *optional*, defaults to `("log_probs",)`):
            Per-token fields of [`FusedCausalLMOutput`] the kernel computes, among `"log_probs"`, `"entropy"`,
            `"log_sum_sq_probs"`, `"mean_logits"` and `"is_top1"`. The others are `None`. `log_probs` (and so `loss`)
            is always computed; each extra field costs a little on every call.
    """
    original_forward = model.forward
    text_config = model.config.get_text_config()
    final_logit_softcapping = getattr(text_config, "final_logit_softcapping", None)
    # `logit_scale` is None on models that don't scale (e.g., MPT); read that as unscaled (1.0). A real 0.0 is kept
    # as-is. Muse Glimmer applies the same pre-softcap multiplier as `output_multiplier`.
    logit_scale = getattr(text_config, "logit_scale", None)
    if logit_scale is None:
        logit_scale = getattr(text_config, "output_multiplier", None)
    # Falcon-H1 multiplies the logits by `lm_head_multiplier`. Granite and MiniCPM3 divide them by
    # `logits_scaling`, while HyperCLOVA X multiplies them by it.
    if logit_scale is None:
        logit_scale = getattr(text_config, "lm_head_multiplier", None)
    if logit_scale is None and getattr(text_config, "logits_scaling", None) is not None:
        logits_scaling = text_config.logits_scaling
        logit_scale = logits_scaling if text_config.model_type == "hyperclovax" else 1 / logits_scaling
    # Inkling divides the hidden states by `logits_mup_width_multiplier` before the LM head (#8675)
    if logit_scale is None and getattr(text_config, "logits_mup_width_multiplier", None) is not None:
        logit_scale = 1 / text_config.logits_mup_width_multiplier
    logit_scale = 1.0 if logit_scale is None else logit_scale
    # Inkling scores only the first `unpadded_vocab_size` rows of its padded LM head (#8675)
    vocab_size = getattr(text_config, "unpadded_vocab_size", None)
    # Before transformers 5, vision-language models expose their language backbone as `model` rather than through
    # `base_model_prefix`.
    backbone_attr = "base_model"
    if text_config is not model.config and Version(transformers.__version__) < Version("5.0.0"):
        backbone_attr = "model"

    # Keep the original signature: `generate` validates its model kwargs against it
    @functools.wraps(type(model).forward)
    def _fused_forward(
        self,
        *args,
        fused_lm_head=False,
        labels=None,
        shift_labels=None,
        num_items_in_batch=None,
        support_ids=None,
        score_ids=None,
        router_aux_loss_coef=None,
        **kwargs,
    ):
        if not fused_lm_head:
            if labels is not None:
                kwargs["labels"] = labels
            if shift_labels is not None:
                kwargs["shift_labels"] = shift_labels
            if num_items_in_batch is not None:
                kwargs["num_items_in_batch"] = num_items_in_batch
            return original_forward(*args, **kwargs)

        # The backbone and the LM head are looked up on each call, since FSDP and PEFT replace them after patching
        kwargs["use_cache"] = False
        # MoE models: like the model's own forward, request router logits when the config asks for them
        if getattr(text_config, "output_router_logits", False):
            kwargs.setdefault("output_router_logits", True)
        backbone_outputs = getattr(self, backbone_attr)(*args, **kwargs)
        if shift_labels is None:
            hidden_states = backbone_outputs.last_hidden_state[:, :-1]
            labels = labels[:, 1:]
            if support_ids is not None:
                support_ids = support_ids[:, 1:]
            if score_ids is not None:
                score_ids = score_ids[:, 1:]
        else:
            hidden_states = backbone_outputs.last_hidden_state
            labels = shift_labels
        lm_head = self.get_output_embeddings()
        # An offloaded head keeps its weights on meta until its accelerate hook loads them (#8761)
        with align_module_device(lm_head):
            # With the model split across devices (`device_map`), the backbone can end on another device than the head
            hidden_states = hidden_states.to(lm_head.weight.device)
            labels = labels.to(lm_head.weight.device)
            mask = labels != -100
            autocast_ctx = nullcontext()
            if cast_lm_head_to_fp32:
                hidden_states = hidden_states.float()
                autocast_ctx = torch.autocast(hidden_states.device.type, enabled=False)

            if (
                is_peft_available()
                and isinstance(lm_head, BaseTunerLayer)
                and lm_head.disable_adapters
                and lm_head.merged
            ):
                lm_head.unmerge()
            use_adapter_path = (
                is_peft_available()
                and isinstance(lm_head, BaseTunerLayer)
                and not lm_head.disable_adapters
                and not lm_head.merged
                and bool(lm_head.active_adapters)
            )
            # On Triton devices, only the valid positions are scored. Elsewhere (e.g., Neuron), the number of valid positions
            # would change the tile shapes on every batch and trigger a recompilation, so every position is scored instead.
            compact = _use_triton(hidden_states.device)
            if support_ids is not None:
                support_ids = support_ids.to(lm_head.weight.device)
                support_ids = (
                    support_ids[mask] if compact else support_ids.masked_fill(~mask.unsqueeze(-1), 0).flatten(0, 1)
                )
            if score_ids is not None:
                score_ids = score_ids.to(lm_head.weight.device)
                score_ids = score_ids[mask] if compact else score_ids.masked_fill(~mask.unsqueeze(-1), 0).flatten(0, 1)
            flat_hidden = hidden_states[mask] if compact else hidden_states.reshape(-1, hidden_states.size(-1))
            flat_labels = labels[mask] if compact else labels.clamp(min=0).reshape(-1)
            if use_adapter_path:
                with autocast_ctx:
                    per_token = _chunked_adapter_logprobs(
                        flat_hidden,
                        lm_head,
                        flat_labels,
                        temperature,
                        _ADAPTER_LOGPROB_CHUNK_SIZE,
                        final_logit_softcapping,
                        logit_scale,
                        outputs,
                        support_ids,
                        score_ids,
                        vocab_size,
                        cast_lm_head_to_fp32,
                        fwd_module=self,
                    )
            else:
                weight, bias = lm_head.weight, lm_head.bias
                # FSDP2 exposes sharded parameters as DTensors, while the backbone output is a regular tensor. Gather the
                # head once before splitting tokens so every projection uses compatible tensor types.
                if isinstance(weight, DTensor):
                    weight = weight.full_tensor()
                    if bias is not None:
                        bias = bias.full_tensor()
                with autocast_ctx, maybe_gather_lm_head_ctx(weight, bias):
                    per_token = _ChunkedLogProbFunction.apply(
                        flat_hidden,
                        weight,
                        bias,
                        flat_labels,
                        temperature,
                        _CHUNKED_LOGPROB_CHUNK_SIZE,
                        final_logit_softcapping,
                        logit_scale,
                        outputs,
                        support_ids,
                        score_ids,
                        vocab_size,
                    )
        if compact:
            # `masked_scatter` keeps the output connected to the model even when no label is valid. This lets an
            # all-masked microbatch contribute a differentiable zero instead of failing in `backward()`.
            per_token = (
                None
                if x is None
                else x.new_zeros(mask.shape + x.shape[1:]).masked_scatter(
                    mask.view(mask.shape + (1,) * (x.dim() - 1)), x
                )
                for x in per_token
            )
        else:
            per_token = (
                None
                if x is None
                else x.view(mask.shape + x.shape[1:]).masked_fill(~mask.view(mask.shape + (1,) * (x.dim() - 1)), 0)
                for x in per_token
            )
        log_probs, entropy, log_sum_sq_probs, mean_logits, is_top1, score_log_probs = per_token
        loss = -log_probs.sum() / (mask.sum().clamp(min=1) if num_items_in_batch is None else num_items_in_batch)

        aux_loss = None
        if kwargs.get("output_router_logits"):
            # Mixtral's load-balancing loss is the one every MoE family pulls in through the modular system.
            from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

            router_logits = backbone_outputs.router_logits
            if router_logits:
                if Version(transformers.__version__) < Version("5.0.0"):
                    num_experts_per_tok = self.num_experts_per_tok
                else:
                    num_experts_per_tok = text_config.num_experts_per_tok
                # Configs name the expert count `num_experts` or `num_local_experts`, so read it off the router logits
                num_experts = router_logits[0].shape[-1]
                # Padding-free packs all real tokens into a single row, so `attention_mask` is None and every token
                # counts.
                aux_loss = load_balancing_loss_func(
                    router_logits, num_experts, num_experts_per_tok, kwargs.get("attention_mask")
                )
            else:
                # Some models return no router logits, e.g., granite-4.0-h-350m, which has no experts
                aux_loss = loss.new_zeros(())
            if router_aux_loss_coef is None:
                router_aux_loss_coef = getattr(text_config, "router_aux_loss_coef", 0.0)
            loss = loss + router_aux_loss_coef * aux_loss

        return FusedCausalLMOutput(
            loss=loss,
            log_probs=log_probs,
            entropy=entropy,
            log_sum_sq_probs=log_sum_sq_probs,
            mean_logits=mean_logits,
            is_top1=is_top1,
            score_log_probs=score_log_probs,
            label_mask=mask,
            aux_loss=aux_loss,
        )

    model.forward = types.MethodType(_fused_forward, model)


# Model types whose layers `compute_flops_per_token` describes: full, sliding-window or multi-head latent attention,
# with linear attention, Mamba or convolution layers in between. The weights are counted from the model itself, so any
# MLP or experts layout works.
_FLOPS_PER_TOKEN_MODEL_TYPES = (
    "beam",
    "deepseek_v3",
    "gemma",
    "gemma2",
    "gemma3_text",
    "glm4_moe",
    "gpt_oss",
    "granite",
    "granitemoe",
    "lfm2",
    "llama",
    "ministral",
    "mistral",
    "mixtral",
    "nemotron_h",
    "olmo2",
    "phi3",
    "phimoe",
    "qwen2",
    "qwen2_moe",
    "qwen3",
    "qwen3_5_moe_text",
    "qwen3_5_text",
    "qwen3_moe",
    "qwen3_vl_moe_text",
    "qwen3_vl_text",
    "smollm3",
)


def compute_flops_per_token(model: PreTrainedModel, seq_len: int) -> int | None:
    """
    Estimate training FLOPs per token for a causal language model (forward + backward).

    Supports the model types in `_FLOPS_PER_TOKEN_MODEL_TYPES`. Every weight a token goes through costs 2 FLOPs (a
    multiply and an add), counted from the model's own parameters. Backward is assumed to cost 2× the forward pass, so
    total training FLOPs = 3 × forward FLOPs. The attention-score term uses the non-causal convention (every token
    attends to the full `seq_len`, or to the window on sliding-window layers, matching PaLM / Megatron / nanoGPT).

    Args:
        model ([`~transformers.PreTrainedModel`]):
            The model.
        seq_len (`int`):
            The sequence length used for training.

    Returns:
        `int` or `None`: Estimated training FLOPs per token, or `None` if the model type is unsupported.
    """
    config = model.config.get_text_config()
    if config.model_type not in _FLOPS_PER_TOKEN_MODEL_TYPES:
        return None
    # Before transformers 5.0, each MoE model lays out its experts its own way (one module per expert, or GraniteMoE's
    # `input_linear`), so the routed experts below can't be told apart
    if Version(transformers.__version__) < Version("5.0.0") and getattr(config, "num_experts_per_tok", None):
        return None
    # Nemotron-H's config has no `layer_types` before transformers 5.5, so its attention layers can't be told apart
    if config.model_type == "nemotron_h" and Version(transformers.__version__) < Version("5.5.0"):
        return None

    # Weights: the embedding is a lookup, and norms and biases aren't matmuls. Routed experts are stacked along their
    # first dimension, and a token only goes through `num_experts_per_tok` of them.
    embedding = model.get_input_embeddings().weight
    weight_flops = 0
    for name, param in model.get_decoder().named_parameters():
        if param is embedding or param.ndim < 2 or name.endswith("bias"):
            continue
        if ".experts." in name:
            weight_flops += 2 * param.numel() * config.num_experts_per_tok // param.shape[0]
        else:
            weight_flops += 2 * param.numel()
    # lm_head is a matmul, tied or not
    weight_flops += 2 * model.get_output_embeddings().weight.numel()

    # Attention score (Q·Kᵀ and attn·V). `head_dim` is optional on configs: Llama and Mistral declare it, Qwen2
    # doesn't. Derive it when missing, like transformers' own modeling code does.
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    # A token attends to at most `sliding_window` tokens on sliding-window layers. Configs without `layer_types`
    # (Mistral, Phi-3) apply their `sliding_window`, if any, to every layer. The other layers (linear attention, Mamba,
    # convolution, MLP only) have no attention score: their projections and convolutions are in the weights, and their
    # recurrent state updates, about 1% of the total, are left out.
    sliding_window = getattr(config, "sliding_window", None)
    layer_types = getattr(config, "layer_types", None) or config.num_hidden_layers * [
        "sliding_attention" if sliding_window else "full_attention"
    ]
    attended = 0
    for layer_type in layer_types:
        if layer_type in ("full_attention", "attention"):  # `attention`: Nemotron-H's name before transformers 5.13
            attended += seq_len
        elif layer_type == "sliding_attention":
            attended += min(seq_len, sliding_window)
    # MLA (DeepSeek-V3) scores with `qk_head_dim` and mixes values of `v_head_dim`
    qk_head_dim = getattr(config, "qk_head_dim", head_dim)
    v_head_dim = getattr(config, "v_head_dim", head_dim)
    attn_score_flops = 2 * config.num_attention_heads * (qk_head_dim + v_head_dim) * attended

    forward_flops = weight_flops + attn_score_flops
    return 3 * forward_flops


# Theoretical dense accelerator throughput. Values and sources follow TorchTitan's BF16 peak-FLOPs lookup, extended
# with the additional NVIDIA GPUs offered by Hugging Face Jobs. More specific names must precede their prefixes.
_PEAK_FLOPS_BY_DEVICE = (
    # NVIDIA
    ("GB300", {"bfloat16": 2.5e15}),
    ("GB200", {"bfloat16": 2.5e15}),
    ("B300", {"bfloat16": 2.25e15}),
    ("B200", {"bfloat16": 2.25e15}),
    ("H100 NVL", {"float16": 835e12, "bfloat16": 835e12}),
    ("H100 PCIe", {"float16": 756e12, "bfloat16": 756e12}),
    ("H100", {"float16": 989e12, "bfloat16": 989e12}),
    ("H200 NVL", {"float16": 835e12, "bfloat16": 835e12}),
    ("H200", {"float16": 989e12, "bfloat16": 989e12}),
    ("H20", {"float16": 148e12, "bfloat16": 148e12}),
    ("RTX PRO 6000", {"float16": 500e12, "bfloat16": 500e12}),
    ("A100", {"float16": 312e12, "bfloat16": 312e12}),
    ("A6000", {"float16": 154.85e12, "bfloat16": 154.85e12}),
    ("A10G", {"float16": 125e12, "bfloat16": 125e12}),
    ("A10", {"float16": 125e12, "bfloat16": 125e12}),
    ("L40S", {"float16": 362e12, "bfloat16": 362e12}),
    ("L4", {"float16": 121e12, "bfloat16": 121e12}),
    ("T4", {"float16": 65e12}),
    # AMD
    ("MI355X", {"bfloat16": 2500e12}),
    ("MI325X", {"bfloat16": 1300e12}),
    ("MI300X", {"bfloat16": 1300e12}),
    ("MI250X", {"bfloat16": 191.5e12}),
)


def get_peak_flops(device_name: str, dtype: str) -> float | None:
    """
    Get the theoretical dense accelerator peak FLOPs for a device and dtype.

    Args:
        device_name (`str`):
            Device name as returned by the accelerator runtime.
        dtype (`str`):
            Floating-point dtype used by the model's matrix multiplications.

    Returns:
        `float` or `None`: Peak FLOPs, or `None` when the device or dtype is not in the lookup table.
    """
    device_name = device_name.casefold()
    for model_name, peak_flops_by_dtype in _PEAK_FLOPS_BY_DEVICE:
        if re.search(rf"\b{re.escape(model_name.casefold())}\b", device_name):
            return peak_flops_by_dtype.get(dtype)
    return None


def get_peak_flops_per_device(accelerator: Accelerator, dtype: str) -> float | None:
    """
    Resolve the theoretical dense peak FLOPs for the local training device.

    Args:
        accelerator ([`~accelerate.Accelerator`]):
            Accelerator managing the training devices.
        dtype (`str`):
            Configured model dtype.

    Returns:
        `float` or `None`: Local device peak FLOPs, or `None` if the device or precision is unsupported.
    """
    device_name = torch.cuda.get_device_name(accelerator.device)
    peak_flops = get_peak_flops(device_name, dtype)
    if peak_flops is None:
        logger.info(
            "MFU metrics are disabled because the peak FLOPs are unknown for the local training device or "
            "precision. Throughput and timing metrics are still reported."
        )
    return peak_flops


def compute_mfu(
    flops_per_token: int,
    tokens_per_second: float,
    world_size: int,
    peak_flops_per_device: float,
) -> float:
    """
    Compute Model FLOPs Utilization (MFU) as a percentage.

    The caller is responsible for correcting `tokens_per_second` for any parallelism dimension that causes the
    trainer's token counter to over-count (e.g., context parallelism, sequence parallelism, tensor parallelism — every
    rank in those dims sees the same input tokens).

    Args:
        flops_per_token (`int`):
            Training FLOPs per token (from [`compute_flops_per_token`]).
        tokens_per_second (`float`):
            Aggregate tokens per second across all devices, after any parallelism corrections.
        world_size (`int`):
            Number of devices (GPUs).
        peak_flops_per_device (`float`):
            Theoretical dense peak FLOPs per device for the training precision.

    Returns:
        `float`: MFU as a percentage (0-100).
    """
    return 100 * (flops_per_token * tokens_per_second) / (peak_flops_per_device * world_size)
