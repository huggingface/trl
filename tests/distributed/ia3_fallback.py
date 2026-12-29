# Copyright 2026 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Two-rank IA3 gradient comparison, launched by test_distributed.py."""

import copy
import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import IA3Config, get_peft_model
from torch.distributed.tensor import DTensor
from transformers import AutoModelForCausalLM
from transformers.testing_utils import torch_device

import trl.trainer.utils as trainer_utils
from trl.trainer.utils import add_fused_lm_head


backend = sys.argv[1]
rank = int(os.environ["LOCAL_RANK"])
device = torch.device("cpu" if backend in ("cpu", "fsdp_cpu") else f"{torch_device}:{rank}")
if device.type != "cpu":
    getattr(torch, device.type).set_device(device)
dist.init_process_group({"cpu": "gloo", "cuda": "nccl", "xpu": "xccl"}[device.type])
assert dist.get_world_size() == 2

torch.manual_seed(42)
base = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen3ForCausalLM", dtype=torch.float32)
model = get_peft_model(base, IA3Config(target_modules=["lm_head"], feedforward_modules=[])).to(device)
if backend in ("fsdp2", "fsdp_cpu"):
    model.add_adapter("inactive", IA3Config(target_modules=["lm_head"], feedforward_modules=[]))
    model.set_adapter("default")
    for name, param in model.named_parameters():
        if "inactive" in name:
            param.requires_grad_(True)
reference = copy.deepcopy(model)
add_fused_lm_head(model.get_base_model())
trainer_utils._ADAPTER_LOGPROB_CHUNK_SIZE = 8
if backend in ("cpu", "fsdp_cpu"):
    # Exercise the compact path on CPU as a local reference smoke test.
    trainer_utils._use_triton = lambda _: True

inputs = torch.arange(24, device=device).remainder(base.config.vocab_size).unsqueeze(0)
labels = torch.full_like(inputs, -100)
if rank == 1:
    labels[:, 1:20] = inputs[:, 1:20]  # three chunks versus no valid tokens on rank 0

logits = reference(input_ids=inputs).logits[:, :-1].contiguous()
ref_loss = F.cross_entropy(logits.flatten(0, 1), labels[:, 1:].reshape(-1), ignore_index=-100, reduction="sum") / 19
ref_loss.backward()
ref_grad = next(
    p.grad for n, p in reference.named_parameters() if "lm_head" in n and "default" in n and p.requires_grad
)
dist.all_reduce(ref_grad)
ref_grad /= 2
assert torch.isfinite(ref_grad).all() and torch.count_nonzero(ref_grad) > 0

if backend == "zero3":
    import deepspeed
    from deepspeed.utils import safe_get_full_grad

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
    model, _, _, _ = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        config={
            "train_batch_size": 2,
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {"stage": 3, "stage3_param_persistence_threshold": 0},
        },
    )
elif backend in ("fsdp2", "fsdp_cpu"):
    from torch.distributed.fsdp import fully_shard

    fully_shard(model.get_output_embeddings())
    fully_shard(model)

loss = model(input_ids=inputs, labels=labels, num_items_in_batch=19, fused_lm_head=True).loss
if backend == "zero3":
    model.backward(loss)
    grad = safe_get_full_grad(
        next(p for n, p in model.named_parameters() if "lm_head" in n and "default" in n and p.requires_grad)
    )
else:
    loss.backward()
    grad = next(p.grad for n, p in model.named_parameters() if "lm_head" in n and "default" in n and p.requires_grad)
    if isinstance(grad, DTensor):
        grad = grad.full_tensor()
    elif backend == "cpu":
        dist.all_reduce(grad)
        grad /= 2

if backend in ("fsdp2", "fsdp_cpu"):
    assert next(p.grad for n, p in model.named_parameters() if "inactive" in n) is None
torch.testing.assert_close(grad, ref_grad, atol=2e-5, rtol=2e-4)
dist.destroy_process_group()
