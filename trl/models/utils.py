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

import itertools
import math
import mmap
import os
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import accelerate
import torch
import torch.nn as nn
import transformers
from accelerate import Accelerator, cpu_offload
from accelerate.utils import fsdp2_prepare_model, gather_object
from accelerate.utils.fsdp_utils import get_parameters_from_modules
from packaging.version import Version
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP
from transformers import GenerationConfig, PreTrainedModel


if TYPE_CHECKING:
    from deepspeed.runtime.engine import DeepSpeedEngine
    from torch.nn import Module
    from torch.nn.parallel.distributed import DistributedDataParallel


def remove_hooks(model: "DeepSpeedEngine") -> None:
    """Removes the optimizer hooks from a DeepSpeed ZeRO-3 model."""
    if not hasattr(model, "optimizer"):  # before the first training step, the model has no optimizer
        return
    if model.optimizer is not None and hasattr(model.optimizer, "parameter_offload"):
        optimizer_offload = model.optimizer.parameter_offload
    elif model.optimizer is not None:
        optimizer_offload = model.optimizer
    else:
        raise RuntimeError("The model optimizer is `None`, which is not yet supported.")

    for param in iter_params(optimizer_offload.module, recurse=True):
        param.ds_active_sub_modules.clear()

    for hook in optimizer_offload.forward_hooks:
        hook.remove()
    for hook in optimizer_offload.backward_hooks:
        hook.remove()

    optimizer_offload.forward_hooks = []
    optimizer_offload.backward_hooks = []


def get_all_parameters(sub_module, recurse=False):
    return itertools.chain(sub_module.named_parameters(recurse=recurse), sub_module.ds_external_parameters())


def iter_params(module, recurse=False):
    return [param for _, param in get_all_parameters(module, recurse)]


def add_hooks(model: "DeepSpeedEngine") -> None:
    """Adds the optimizer hooks from a DeepSpeed ZeRO-3 model."""
    if not hasattr(model, "optimizer"):  # before the first training step, the model has no optimizer
        return
    if model.optimizer is not None and hasattr(model.optimizer, "parameter_offload"):
        optimizer_offload = model.optimizer.parameter_offload
    elif model.optimizer is not None:
        optimizer_offload = model.optimizer
    else:
        raise RuntimeError("The model optimizer is `None`, which is not yet supported.")

    # Invalidate parameter coordinator trace to prevent stale state
    # after generation forward passes (fixes ZeRO-3 + GKD compatibility)
    if hasattr(optimizer_offload, "param_coordinator"):  # param_coordinator only exists in ZeRO stage 3
        coordinator = optimizer_offload.param_coordinator
        # Only invalidate if trace is not already invalid
        if not coordinator.is_invalid_trace():
            coordinator._invalidate_trace()

    optimizer_offload._register_deepspeed_module(optimizer_offload.module)


@contextmanager
def _unwrap_model_for_generation(
    model: "DistributedDataParallel | DeepSpeedEngine",
    accelerator: "Accelerator",
    gather_deepspeed3_params: bool = True,
    gradient_checkpointing_kwargs: dict | None = None,
):
    """
    Context manager to unwrap distributed or accelerated models for generation tasks.

    Args:
        model (`DistributedDataParallel | DeepSpeedEngine`):
            Model to be unwrapped.
        accelerator ([`~accelerate.Accelerator`]):
            Accelerator instance managing the model.
        gather_deepspeed3_params (`bool`, *optional*, defaults to `True`):
            Whether to gather weights for DeepSpeed ZeRO Stage 3 models. If `False`, skips parameter gathering, which
            can be more memory-efficient but may lead to slower generation times.
        gradient_checkpointing_kwargs (`dict`, *optional*):
            Additional kwargs for gradient checkpointing enabling.

    Yields:
        Unwrapped model.

    Example:
    ```python
    >>> with _unwrap_model_for_generation(model, accelerator) as unwrapped_model:
    ...     generated_outputs = unwrapped_model.generate(input_ids)
    ```
    """
    unwrapped_model = accelerator.unwrap_model(model)
    # transformers 5.23 renamed `gradient_checkpointing*` to `activation_checkpointing*` (see #8135)
    if Version(transformers.__version__) >= Version("5.23.0"):
        is_gradient_checkpointing = unwrapped_model.is_activation_checkpointing
        disable_checkpointing = unwrapped_model.activation_checkpointing_disable
        enable_checkpointing = unwrapped_model.activation_checkpointing_enable
    else:
        is_gradient_checkpointing = unwrapped_model.is_gradient_checkpointing
        disable_checkpointing = unwrapped_model.gradient_checkpointing_disable
        enable_checkpointing = unwrapped_model.gradient_checkpointing_enable
    if is_gradient_checkpointing:
        disable_checkpointing()
    from ..distributed import DistributedBackend

    if DistributedBackend(accelerator).is_zero3:
        if not gather_deepspeed3_params:
            yield accelerator.unwrap_model(model)
        else:
            import deepspeed

            with deepspeed.zero.GatheredParameters(model.parameters()):
                remove_hooks(model)
                yield accelerator.unwrap_model(model)
                add_hooks(model)
    else:
        yield unwrapped_model
    if is_gradient_checkpointing:
        enable_checkpointing(gradient_checkpointing_kwargs)


@contextmanager
def _override_model_generation_config(model, generation_kwargs=None):
    """
    Context manager to temporarily override a model's generation_config with training config.

    This works around transformers' config merging logic that would otherwise overwrite values matching global defaults
    with model-specific values (see upstream issue transformers#42762; fixed in transformers v5 by PR
    `transformers#42702`).

    By temporarily setting the model's generation_config to match the passed generation_config, we avoid the conflict.

    The model's original generation_config is preserved outside this context, ensuring that saved/pushed models retain
    their intended inference behavior.

    Args:
        model ([`~transformers.PreTrainedModel`]):
            The model (typically unwrapped_model) whose generation_config to temporarily override.
        generation_kwargs (`dict`, *optional*):
            Generation kwargs to be used to override model's generation config.
    """
    if (
        # Issue fixed in transformers v5 by PR transformers#42702
        Version(transformers.__version__) >= Version("5.0.0")
        or generation_kwargs is None
        or not hasattr(model, "generation_config")
    ):
        yield model
        return
    # If it is a PEFT model, override the underlying base model
    if hasattr(model, "get_base_model"):
        model = model.get_base_model()
    # Keep original model generation_config
    original_config = model.generation_config
    # Create training-specific generation config from the model's original generation config
    # Then overwrite it with the training-specific generation kwargs
    generation_config = GenerationConfig.from_dict(model.generation_config.to_dict())
    generation_config.update(**generation_kwargs)
    model.generation_config = generation_config
    try:
        yield
    finally:
        model.generation_config = original_config


@contextmanager
def unwrap_model_for_generation(
    model: "DistributedDataParallel | DeepSpeedEngine",
    accelerator: "Accelerator",
    gather_deepspeed3_params: bool = True,
    generation_kwargs: dict | None = None,
    gradient_checkpointing_kwargs: dict | None = None,
):
    """
    Context manager to unwrap distributed or accelerated models for generation tasks.

    This function unwraps distributed models (FSDP, DeepSpeed) and optionally overrides the model's generation_config
    temporarily during generation. This is useful for applying training-specific generation parameters without
    permanently modifying the model's original generation_config.

    Args:
        model (`DistributedDataParallel | DeepSpeedEngine`):
            Model to be unwrapped.
        accelerator ([`~accelerate.Accelerator`]):
            Accelerator instance managing the model.
        gather_deepspeed3_params (`bool`, *optional*, defaults to `True`):
            Whether to gather weights for DeepSpeed ZeRO Stage 3 models. If `False`, skips parameter gathering, which
            can be more memory-efficient but may lead to slower generation times.
        generation_kwargs (`dict`, *optional*):
            If provided, temporarily overrides the model's generation_config during generation. The original config is
            automatically restored when exiting the context. This is useful for using different generation parameters
            during training vs. inference.
        gradient_checkpointing_kwargs (`dict`, *optional*):
            Additional kwargs for gradient checkpointing enabling.

    Yields:
        Unwrapped model with optionally overridden generation_config.
    """
    with (
        _unwrap_model_for_generation(
            model,
            accelerator,
            gather_deepspeed3_params=gather_deepspeed3_params,
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs,
        ) as unwrapped_model,
        _override_model_generation_config(unwrapped_model, generation_kwargs=generation_kwargs),
    ):
        yield unwrapped_model


def prepare_deepspeed(model: "Module", accelerator: "Accelerator"):
    """Prepares the model for DeepSpeed inference or evaluation by initializing it with the appropriate configuration.

    Adapted from accelerate:
    https://github.com/huggingface/accelerate/blob/739b135f8367becb67ffaada12fe76e3aa60fefd/src/accelerate/accelerator.py#L1473
    """
    import deepspeed  # local import (instead of top-level) to avoid DS init interfering with other backends (like vllm): https://github.com/deepspeedai/DeepSpeed/issues/7252

    deepspeed_plugin = accelerator.state.deepspeed_plugin
    config_kwargs = deepcopy(deepspeed_plugin.deepspeed_config)
    stage = config_kwargs["zero_optimization"]["stage"]

    if model is not None:
        hidden_size = (
            max(model.config.hidden_sizes)
            if getattr(model.config, "hidden_sizes", None)
            else getattr(model.config, "hidden_size", None)
        )
        if hidden_size is not None and stage == 3:
            # Note that `stage3_prefetch_bucket_size` can produce DeepSpeed messages like: `Invalidate trace cache
            # @ step 0: expected module 1, but got module 0`
            # This is expected and is not an error, see: https://github.com/microsoft/DeepSpeed/discussions/4081
            config_kwargs.update(
                {
                    "zero_optimization.reduce_bucket_size": hidden_size * hidden_size,
                    "zero_optimization.stage3_param_persistence_threshold": 10 * hidden_size,
                    "zero_optimization.stage3_prefetch_bucket_size": 0.9 * hidden_size * hidden_size,
                }
            )

    # No optimizer is passed below, so drop the training-only blocks (as transformers does for inference-mode
    # deepspeed_init). Otherwise DeepSpeed builds a CPUAdam on GPU params from `optimizer` + `offload_optimizer`, or
    # an LR scheduler with no optimizer to attach to from `scheduler`, and the run dies before training.
    config_kwargs.pop("optimizer", None)
    config_kwargs.pop("scheduler", None)
    config_kwargs["zero_optimization"].pop("offload_optimizer", None)
    # If ZeRO-3 is used, we shard both the active and reference model.
    # Otherwise, we assume the reference model fits in memory and is initialized on each device with ZeRO
    # disabled (stage 0)
    if stage != 3:
        config_kwargs["zero_optimization"]["stage"] = 0
    model, *_ = deepspeed.initialize(model=model, config=config_kwargs)
    model.eval()
    return model


def _move_to_pinned_memory(model: PreTrainedModel, accelerator: Accelerator) -> dict[str, torch.Tensor]:
    """Moves the weights to pinned CPU memory, which makes the transfers to the GPU faster, once per node."""
    state_dict = model.state_dict(keep_vars=True)
    # Lay out the weights in a single buffer. Tied weights are the same parameter, so they are stored once.
    offsets, size = {}, 0
    for tensor in state_dict.values():
        if id(tensor) not in offsets:
            offsets[id(tensor)] = size
            size += math.ceil(tensor.nbytes / 64) * 64  # keep every tensor aligned

    if accelerator.num_processes == 1:
        buffer = torch.empty(size, dtype=torch.uint8)
    else:
        # The processes of a node map the same anonymous file, created by the local main process. Unlike a file in
        # `/dev/shm`, it is not limited by the shared memory size of the container, and it disappears with them.
        fd = None
        if accelerator.is_local_main_process:
            fd = os.memfd_create("cpu_offload")
            os.ftruncate(fd, size)
        paths = gather_object([f"/proc/{os.getpid()}/fd/{fd}"])
        with open(paths[accelerator.process_index - accelerator.local_process_index], "r+b") as file:
            buffer = torch.frombuffer(mmap.mmap(file.fileno(), size), dtype=torch.uint8)
        accelerator.wait_for_everyone()
        if accelerator.is_local_main_process:
            os.close(fd)

    pinned_state_dict = {}
    for name, tensor in state_dict.items():
        offset = offsets[id(tensor)]
        pinned_state_dict[name] = buffer[offset : offset + tensor.nbytes].view(tensor.dtype).view(tensor.shape)
        if accelerator.is_local_main_process:
            pinned_state_dict[name].copy_(tensor.detach())
        tensor.data = pinned_state_dict[name]  # free the original right away, to never hold the model twice
    accelerator.wait_for_everyone()

    # `pin_memory()` would make a private copy, so pin the buffer in place, until the model is garbage collected. Pinning
    # allocates the whole buffer, so it comes after the originals are freed. The finalizer holds the buffer, which must
    # not be freed while it is pinned.
    cudart = torch.cuda.cudart()
    torch.cuda.check_error(int(cudart.cudaHostRegister(buffer.data_ptr(), size, 0)))
    weakref.finalize(model, lambda buffer: cudart.cudaHostUnregister(buffer.data_ptr()), buffer)
    return pinned_state_dict


def prepare_cpu_offload(model: PreTrainedModel, accelerator: Accelerator) -> PreTrainedModel:
    """Keeps the weights of a frozen model in CPU memory and moves each block to the accelerator for its forward."""
    # Offloaded weights are on meta, and weights sharded by ZeRO-3 are empty
    if any(param.is_meta or param.numel() == 0 for param in model.parameters()):
        raise ValueError(
            f"The weights of {model.__class__.__name__} cannot be offloaded: they are already offloaded, e.g. by a "
            "previous trainer, or sharded by ZeRO-3. Pass the model as a model ID instead, so that the trainer loads it."
        )
    model.eval()
    # Autocast caches the cast weights that require grad, which would keep the whole model on the accelerator
    model.requires_grad_(False)
    state_dict = _move_to_pinned_memory(model, accelerator) if accelerator.device.type == "cuda" else None
    return cpu_offload(
        model,
        execution_device=accelerator.device,
        state_dict=state_dict,
        # Some blocks read the weights of their submodules directly, so move each block as a whole
        preload_module_classes=model._no_split_modules,
    )


def prepare_fsdp_teacher(model, accelerator: Accelerator, **prepare_model_kwargs):
    """Keep quantized teachers on the evaluation preparation path used without FSDP."""
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        return accelerator.prepare_model(model, evaluation_mode=True, **prepare_model_kwargs)
    return prepare_fsdp(model, accelerator)


def prepare_fsdp(model, accelerator: Accelerator) -> FSDP | FSDPModule:
    # Check if the model is already an FSDP model due to `Manual Wrapping` and if so, don't wrap it again
    if not isinstance(model, (FSDP, FSDPModule)):
        fsdp_plugin = accelerator.state.fsdp_plugin
        # Wrapping this model can change the shared policy; preserve it for the student.
        auto_wrap_policy = fsdp_plugin.auto_wrap_policy
        transformer_cls_names_to_wrap = fsdp_plugin.transformer_cls_names_to_wrap
        if fsdp_plugin.fsdp_version == 1:
            accelerator.state.fsdp_plugin.set_auto_wrap_policy(model)
            kwargs = {
                "sharding_strategy": fsdp_plugin.sharding_strategy or fsdp_plugin.reshard_after_forward,
                "cpu_offload": fsdp_plugin.cpu_offload,
                "auto_wrap_policy": fsdp_plugin.auto_wrap_policy,
                "mixed_precision": fsdp_plugin.mixed_precision_policy,
                "sync_module_states": fsdp_plugin.sync_module_states,
                "backward_prefetch": fsdp_plugin.backward_prefetch,
                "forward_prefetch": fsdp_plugin.forward_prefetch,
                "use_orig_params": fsdp_plugin.use_orig_params,
                "param_init_fn": fsdp_plugin.param_init_fn,
                "ignored_modules": fsdp_plugin.ignored_modules,
                "limit_all_gathers": fsdp_plugin.limit_all_gathers,
                "device_id": accelerator.device,
            }
            model = FSDP(model, **kwargs)
        elif fsdp_plugin.fsdp_version == 2:
            # From accelerate 1.13.0, `fsdp2_prepare_model` keeps frozen parameters in their dtype and supports
            # torch < 2.7. Remove the else branch once the accelerate floor reaches 1.13.0.
            if Version(accelerate.__version__) >= Version("1.13.0"):
                # Frozen, otherwise accelerate upcasts the parameters to fp32 as it does for a trained model
                model.requires_grad_(False)
                model = fsdp2_prepare_model(accelerator, model)
            else:
                from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

                ignored_params = get_parameters_from_modules(fsdp_plugin.ignored_modules, model, accelerator.device)
                fsdp2_kwargs = {
                    "reshard_after_forward": fsdp_plugin.reshard_after_forward,
                    "offload_policy": fsdp_plugin.cpu_offload,
                    # `fully_shard` doesn't accept `None` in case of `MixedPrecisionPolicy`
                    "mp_policy": fsdp_plugin.mixed_precision_policy or MixedPrecisionPolicy(),
                    "mesh": accelerator.torch_device_mesh[tuple(accelerator.parallelism_config.fsdp_dim_names)]
                    if accelerator.torch_device_mesh is not None
                    else None,
                }
                # `ignored_params` is only supported in torch >= 2.7.0
                if Version(torch.__version__) >= Version("2.7.0"):
                    fsdp2_kwargs["ignored_params"] = ignored_params
                fully_shard(model, **fsdp2_kwargs)
        else:
            raise ValueError(f"FSDP version {fsdp_plugin.fsdp_version} is not supported.")
        fsdp_plugin.auto_wrap_policy = auto_wrap_policy
        fsdp_plugin.transformer_cls_names_to_wrap = transformer_cls_names_to_wrap
    model.eval()
    return model


class _ForwardRedirection:
    """Implements the `forward-redirection`.

    Taken from PyTorch Lightning:
    https://github.com/Lightning-AI/pytorch-lightning/blob/02311d03fb982560246eead7c08104481fac9579/src/lightning/pytorch/strategies/strategy.py#L602

    A method call to a wrapped module gets rerouted through the wrapper's `forward` method instead.

    """

    def __call__(
        self, wrapper_module: nn.Module, original_module: nn.Module, method: Callable, *args: Any, **kwargs: Any
    ):
        """Reroutes a method call through the `wrapper_module`'s `forward` method.

        Args:
            wrapper_module: The module that has `original_module` wrapped.
            original_module: The module that was wrapped inside `wrapper_module`.
            method: The method that should be called on the `original_module` after inputs get
                redirected through the `wrapper_module`'s `forward` method.
            *args: The positional arguments to the `method`. They will get passed to a patched
                `forward` method instead.
            **kwargs: The keyword arguments to the `method`. They will get passed to a patched
                `forward` method instead.

        """
        original_forward = original_module.forward

        def wrapped_forward(*_args: Any, **_kwargs: Any) -> Any:
            # Unpatch ourselves immediately before calling the method `method_name`
            # because itself may want to call the real `forward`
            original_module.forward = original_forward  # type: ignore[method-assign]
            # Call the actual method e.g., `.training_step(...)`
            out = method(*_args, **_kwargs)
            self.on_after_inner_forward(wrapper_module, original_module)
            return out

        # Patch the original_module's forward so we can redirect the arguments back to the real method
        original_module.forward = wrapped_forward  # type: ignore[method-assign]

        wrapper_output = wrapper_module(*args, **kwargs)
        self.on_after_outer_forward(wrapper_module, original_module)
        return wrapper_output

    def on_after_inner_forward(self, wrapper_module: nn.Module, original_module: nn.Module) -> None:
        pass

    def on_after_outer_forward(self, wrapper_module: nn.Module, original_module: nn.Module) -> None:
        pass


@contextmanager
def disable_gradient_checkpointing(model: PreTrainedModel, gradient_checkpointing_kwargs: dict | None = None):
    """
    Temporarily disable gradient checkpointing, restoring the previous state afterward.

    Args:
        model (`PreTrainedModel`):
            Model for which to temporarily disable gradient checkpointing.
        gradient_checkpointing_kwargs (`dict`, *optional*):
            Additional kwargs for gradient checkpointing enabling.
    """
    # transformers 5.23 renamed `gradient_checkpointing*` to `activation_checkpointing*` (see #8135)
    if Version(transformers.__version__) >= Version("5.23.0"):
        was_enabled = model.is_activation_checkpointing
        disable_checkpointing = model.activation_checkpointing_disable
        enable_checkpointing = model.activation_checkpointing_enable
    else:
        was_enabled = model.is_gradient_checkpointing
        disable_checkpointing = model.gradient_checkpointing_disable
        enable_checkpointing = model.gradient_checkpointing_enable
    if was_enabled:
        disable_checkpointing()
    try:
        yield
    finally:
        if was_enabled:
            enable_checkpointing(gradient_checkpointing_kwargs)
