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

import contextvars
import copy
import itertools
import json
import math
import os
import queue
import shutil
import textwrap
import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import broadcast_object_list, is_peft_model, set_seed
from datasets import Dataset, IterableDataset
from packaging.version import Version
from torch.distributed._tensor import DTensor
from torch.distributed.tensor.experimental import implicit_replication
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    TrainerCallback,
    is_trackio_available,
)
from transformers.data.data_collator import DataCollatorMixin
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR, SaveStrategy
from transformers.utils import is_peft_available

from ...chat_template_utils import get_chat_template_end_of_turn_token_id
from ...data_utils import is_conversational
from ...models.utils import _ForwardRedirection
from ...trainer.base_trainer import _BaseTrainer
from ...trainer.utils import (
    compute_flops_per_token,
    compute_mfu,
    create_model_from_path,
    get_config_model_id,
    get_peak_flops_per_device,
    pad,
)
from .async_distillation_config import AsyncDistillationConfig
from .async_rollout_worker import AsyncRolloutWorker, RolloutSample
from .csd import csd_divergence
from .vllm_client import VLLMClient
from .weight_transfer import WeightTransferClient


logger = get_logger(__name__)

if is_peft_available():
    from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
    from peft.tuners.lora import LoraLayer, ParamWrapper
    from peft.tuners.tuners_utils import BaseTunerLayer

if is_trackio_available():
    import trackio

# One logged value is either a float or a `(numerator, denominator)` pair; see `_reduce_metric`.
MetricValue = float | tuple[float, float]


def _reduce_metric(key: str, values: list[MetricValue]) -> float:
    """Reduce one logging window into the number that gets logged.

    Ported verbatim from [`~trainer.async_grpo_trainer._reduce_metric`]. The value's shape and the key's suffix declare
    the reduction, so nothing has to be registered or configured:

    - `(numerator, denominator)` pairs are a rate, reduced as Σnum / Σden. A rate is never stored *as* a rate, which is
      what makes a mean-of-ratios impossible — the defect that made `training_tok/s` unusable.
    - a `count` word in the name is a count of events in the window, summed (producers push deltas).
    - a `max` or `min` word is an extremum. Matching whole words rather than a suffix keeps the upstream spellings
      (`completions/max_length`) working alongside this trainer's own (`row_tokens_max`).
    - anything else is a gauge, and its window mean is meaningful.

    A key must always be logged with the same shape, since the reduction is picked from the first value seen.
    """
    if isinstance(values[0], tuple):
        numerator, denominator = (sum(v) for v in zip(*values, strict=True))
        return numerator / denominator if denominator else float("nan")
    words = key.split("/")[-1].split("_")
    if "count" in words:
        return sum(values)
    if "max" in words:
        return max(values)
    if "min" in words:
        return min(values)
    return sum(values) / len(values)


def _add_tail_bucket(log_probs, valid_mask):
    """Append a (K+1)-th tail element: log(1 - sum(exp(top_k_logps))).

    Ported verbatim from [`~trl.experimental.server_distillation.server_distillation_trainer._add_tail_bucket`].
    Creates a proper probability distribution over K+1 elements, preventing trivial zero loss when the candidate set is
    small.
    """
    log_sum = torch.logsumexp(log_probs, dim=-1, keepdim=True)
    log_sum = torch.clamp(log_sum, max=-1e-7)  # ensure sum < 1
    tail = torch.log(-torch.expm1(log_sum))  # log(1 - exp(log_sum))
    tail_mask = torch.ones_like(valid_mask[..., :1], dtype=torch.bool)
    return torch.cat([log_probs, tail], dim=-1), torch.cat([valid_mask, tail_mask], dim=-1)


def _jsd_divergence(student_log_probs, teacher_log_probs, beta, support_mask):
    """Compute per-element JSD (or forward/reverse KL) from log-probability tensors over a fixed support.

    Ported verbatim from [`~trl.experimental.server_distillation.server_distillation_trainer._jsd_divergence`]'s masked
    branch: the async teacher is always scored over a sparse, fixed support (`teacher_top_k` candidates), so the dense
    `F.kl_div` branch that function also has (used when the sync trainer has full local access to both distributions)
    does not apply here.
    """
    safe_student = torch.where(support_mask, student_log_probs, torch.zeros_like(student_log_probs))
    safe_teacher = torch.where(support_mask, teacher_log_probs, torch.zeros_like(teacher_log_probs))
    student_probs = torch.where(support_mask, student_log_probs.exp(), torch.zeros_like(student_log_probs))
    teacher_probs = torch.where(support_mask, teacher_log_probs.exp(), torch.zeros_like(teacher_log_probs))

    if beta == 0:
        return torch.nan_to_num(teacher_probs * (safe_teacher - safe_student), nan=0.0)
    elif beta == 1:
        return torch.nan_to_num(student_probs * (safe_student - safe_teacher), nan=0.0)
    else:
        beta_t = torch.tensor(beta, dtype=student_log_probs.dtype, device=student_log_probs.device)
        tiny = torch.finfo(student_probs.dtype).tiny
        mixture_probs = (1 - beta_t) * student_probs + beta_t * teacher_probs
        safe_mixture = torch.where(
            support_mask, torch.log(mixture_probs.clamp_min(tiny)), torch.zeros_like(student_log_probs)
        )
        kl_teacher = torch.nan_to_num(teacher_probs * (safe_teacher - safe_mixture), nan=0.0)
        kl_student = torch.nan_to_num(student_probs * (safe_student - safe_mixture), nan=0.0)
        return beta_t * kl_teacher + (1 - beta_t) * kl_student


def _narrow_top1_actual_support(
    teacher_topk_ids, teacher_topk_logprobs, actual_token_ids, valid_candidate_mask_wide, beta
):
    """Narrow the teacher's reported top-k support to the candidates a `beta != 0.0` divergence needs.

    Mirrors [`~trl.experimental.server_distillation.ServerDistillationTrainer`]'s `beta > 0` path exactly, including
    its `beta == 1.0` special case: pure reverse KL is a purely student-weighted expectation, so the teacher's own
    top-1 token contributes nothing to it and is dropped, leaving only the completion's actual/realized token as
    support (width 1). For any other `beta != 0.0` (generalized JSD mixture), both the teacher's own top-1 token and
    the actual token are kept (width 2, deduplicated if they're the same token) since the mixture's forward-KL
    component does need the teacher's own top-1. These are the only token identities the wire protocol guarantees a
    teacher logprob for without transmitting a wider (or full) vocabulary. `teacher_topk_ids` is already rank-sorted
    (see `_parse_teacher_logprobs_at_position`), so index 0 is always the top-1 token; the actual token's logprob is
    somewhere within `teacher_topk_ids` because vLLM's `prompt_logprobs` always includes it, regardless of rank.

    Returns `(narrow_token_ids, teacher_support_logps, valid_candidate_mask)`, each shaped `[..., 1]` (beta == 1.0) or
    `[..., 2]` (otherwise), ready to feed into `_add_tail_bucket`/`_jsd_divergence` the same way the `beta=0.0` path's
    wide support does.
    """
    neg_inf = torch.full((), float("-inf"), dtype=teacher_topk_logprobs.dtype, device=teacher_topk_logprobs.device)
    actual_match_mask = (teacher_topk_ids == actual_token_ids.unsqueeze(-1)) & valid_candidate_mask_wide
    has_actual_signal = actual_match_mask.any(dim=-1)
    actual_logprobs = torch.where(actual_match_mask, teacher_topk_logprobs, neg_inf).max(dim=-1).values

    if beta == 1.0:
        narrow_token_ids = actual_token_ids.unsqueeze(-1)
        teacher_support_logps = actual_logprobs.unsqueeze(-1)
        valid_candidate_mask = has_actual_signal.unsqueeze(-1)
        return narrow_token_ids, teacher_support_logps, valid_candidate_mask

    top1_token_ids = teacher_topk_ids[..., 0]
    top1_logprobs = teacher_topk_logprobs[..., 0]
    has_top1_signal = valid_candidate_mask_wide[..., 0]

    narrow_token_ids = torch.stack([top1_token_ids, actual_token_ids], dim=-1)
    teacher_support_logps = torch.stack([top1_logprobs, actual_logprobs], dim=-1)
    valid_candidate_mask = torch.stack([has_top1_signal, has_actual_signal], dim=-1)
    # Deduplicate: if the teacher's top-1 token is the same as the actual token, count it once, not twice.
    is_duplicate = narrow_token_ids[..., 1] == narrow_token_ids[..., 0]
    valid_candidate_mask = valid_candidate_mask & torch.stack([torch.ones_like(is_duplicate), ~is_duplicate], dim=-1)

    return narrow_token_ids, teacher_support_logps, valid_candidate_mask


# Number of valid completion positions projected through the `lm_head` per chunk (mirrors
# `DistillationTrainer`'s `_CHUNKED_LM_HEAD_CHUNK_SIZE`).
_CHUNKED_LM_HEAD_CHUNK_SIZE = 256


def _jsd_loss_chunk(
    hidden_chunk: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None,
    logit_scale: float,
    final_logit_softcapping: float | None,
    target_ids_chunk: torch.Tensor,
    teacher_logps_chunk: torch.Tensor,
    candidate_mask_chunk: torch.Tensor,
    beta: float,
    temperature: float,
    add_tail_bucket: bool,
    teacher_id_idx_chunk: torch.Tensor | None,
    num_teachers: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project one chunk of student hidden states through `lm_head` and accumulate this chunk's loss/metric sums.

    Mirrors `DistillationTrainer`'s `_chunk`/`_chunked_divergence_loss`: the full `(chunk_size, vocab_size)` logits are
    the only per-chunk tensor that scales with `vocab_size`, and `torch.utils.checkpoint.checkpoint` (see the caller)
    discards it after this chunk's forward, recomputing it on demand during backward — so peak logits memory is
    `chunk_size * vocab_size`, not `total_valid_tokens * vocab_size`. Unlike that sync-trainer function, there is only
    one model here (the teacher's sparse candidates are already precomputed off the wire, no second `lm_head` to
    chunk), and the target ids are a sparse candidate set (`teacher_top_k` wide, or narrowed to top-1+actual for `beta
    != 0.0`), not the full vocabulary.

    Args:
        hidden_chunk: `(chunk_size, H)`, this chunk's student backbone output (before `lm_head`).
        lm_head_weight: `(V, H)`, the student's `lm_head` weight (already `full_tensor()`-ed if it was a DTensor).
        lm_head_bias: `(V,)` or `None`.
        logit_scale: multiplier applied to the logits before the softmax (Cohere-style `logit_scale`; `1.0` if the
            model has none).
        final_logit_softcapping: if set, applies `softcap * tanh(logits / softcap)` (Gemma-style), after the scale.
        target_ids_chunk: `(chunk_size, K)`, the teacher's candidate token ids to gather the student's log-probs at.
        teacher_logps_chunk: `(chunk_size, K)`, the teacher's log-probs at `target_ids_chunk`.
        candidate_mask_chunk: `(chunk_size, K)` bool, `True` where that candidate slot is a real (not padding)
            candidate.
        beta, temperature, add_tail_bucket: see `AsyncDistillationConfig`.
        teacher_id_idx_chunk: `(chunk_size,)` long, or `None` with a single teacher (see MOPD in
            `AsyncDistillationConfig.teacher_server_urls`).
        num_teachers: `len(self._teacher_ids)`, fixed for the training run; sizes the (possibly all-zero)
            per-teacher stats tensor so every chunk/rank returns the same shape regardless of `teacher_id_idx_chunk`.

    Returns:
        `(chunk_loss, chunk_jsd_sum, chunk_entropy_sum, chunk_teacher_entropy_sum, chunk_per_teacher_stats)`: the first
        is connected to the autograd graph (student-parameter gradients only, the teacher data carries none); the rest
        are `torch.no_grad()` sums for this chunk only — callers accumulate them across chunks and reduce across ranks,
        exactly as the non-chunked path already did.
    """
    logits = hidden_chunk.float() @ lm_head_weight.float().t()
    if lm_head_bias is not None:
        logits = logits + lm_head_bias.float()
    if logit_scale != 1.0:
        logits = logits * logit_scale
    if final_logit_softcapping is not None:
        logits = final_logit_softcapping * torch.tanh(logits / final_logit_softcapping)
    logits = logits / temperature

    student_log_probs_full = F.log_softmax(logits, dim=-1)
    neg_inf = torch.full((), float("-inf"), dtype=student_log_probs_full.dtype, device=student_log_probs_full.device)
    student_support_logps = student_log_probs_full.gather(-1, target_ids_chunk.clamp_min(0))
    student_support_logps = torch.where(candidate_mask_chunk, student_support_logps, neg_inf)
    teacher_support_logps = torch.where(candidate_mask_chunk, teacher_logps_chunk, neg_inf)

    if add_tail_bucket:
        student_log_probs, support_mask = _add_tail_bucket(student_support_logps, candidate_mask_chunk)
        teacher_log_probs, _ = _add_tail_bucket(teacher_support_logps, candidate_mask_chunk)
    else:
        student_log_probs = student_support_logps - torch.logsumexp(student_support_logps, dim=-1, keepdim=True)
        teacher_log_probs = teacher_support_logps - torch.logsumexp(teacher_support_logps, dim=-1, keepdim=True)
        support_mask = candidate_mask_chunk

    jsd = _jsd_divergence(student_log_probs, teacher_log_probs, beta=beta, support_mask=support_mask)
    chunk_loss = jsd.sum()

    with torch.no_grad():
        per_token_jsd = jsd.sum(dim=-1)
        chunk_jsd_sum = per_token_jsd.sum()

        student_probs_full = student_log_probs_full.exp()
        per_token_entropy = -(student_probs_full * student_log_probs_full).sum(dim=-1)
        chunk_entropy_sum = per_token_entropy.sum()

        safe_teacher_log_probs = torch.where(support_mask, teacher_log_probs, torch.zeros_like(teacher_log_probs))
        teacher_probs = torch.where(support_mask, teacher_log_probs.exp(), torch.zeros_like(teacher_log_probs))
        per_token_teacher_entropy = torch.nan_to_num(-(teacher_probs * safe_teacher_log_probs).sum(dim=-1), nan=0.0)
        chunk_teacher_entropy_sum = per_token_teacher_entropy.sum()

        chunk_per_teacher_stats = jsd.new_zeros(3 * num_teachers)
        if teacher_id_idx_chunk is not None:
            stats = []
            for idx in range(num_teachers):
                # A teacher absent from this chunk selects nothing; an empty masked selection sums to a 0 scalar on
                # the right device, so no `teacher_mask.any()` guard is needed.
                teacher_mask = teacher_id_idx_chunk == idx
                stats.append(teacher_mask.sum().float())
                stats.append(per_token_jsd[teacher_mask].sum())
                stats.append(per_token_teacher_entropy[teacher_mask].sum())
            chunk_per_teacher_stats = torch.stack(stats)

    return chunk_loss, chunk_jsd_sum, chunk_entropy_sum, chunk_teacher_entropy_sum, chunk_per_teacher_stats


def _chunked_jsd_loss(
    hidden_valid: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None,
    logit_scale: float,
    final_logit_softcapping: float | None,
    target_ids: torch.Tensor,
    teacher_target_logps: torch.Tensor,
    valid_candidate_mask: torch.Tensor,
    beta: float,
    temperature: float,
    add_tail_bucket: bool,
    teacher_id_idx: torch.Tensor | None,
    num_teachers: int,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run `_jsd_loss_chunk` over `hidden_valid` in `chunk_size`-sized chunks and sum the results.

    Every position here is already known to carry usable teacher signal (the caller packs the valid ones to the front),
    so there is no masked tail to skip, unlike `DistillationTrainer._chunked_divergence_loss`'s static-shape padding.
    Each chunk runs under `torch.utils.checkpoint.checkpoint`, so its `(chunk_size, vocab_size)` logits are freed after
    the chunk's forward and recomputed during backward.

    Args:
        hidden_valid: `(n_valid, H)`, student backbone output at the valid completion positions.
        target_ids, teacher_target_logps, valid_candidate_mask: `(n_valid, K)`, the teacher-side candidates, already
            restricted to the same valid positions.
        teacher_id_idx: `(n_valid,)` long, or `None` with a single teacher.
        chunk_size: number of positions projected through `lm_head` at a time.

        The remaining arguments are passed through unchanged; see `_jsd_loss_chunk`.

    Returns:
        `(loss, jsd_sum, entropy_sum, teacher_entropy_sum, per_teacher_stats)`, each summed over all chunks.
    """
    loss = hidden_valid.new_zeros(())
    jsd_sum = hidden_valid.new_zeros(())
    entropy_sum = hidden_valid.new_zeros(())
    teacher_entropy_sum = hidden_valid.new_zeros(())
    per_teacher_stats = hidden_valid.new_zeros(3 * num_teachers)
    for start in range(0, hidden_valid.size(0), chunk_size):
        end = start + chunk_size
        chunk_loss, chunk_jsd_sum, chunk_entropy_sum, chunk_teacher_entropy_sum, chunk_per_teacher_stats = (
            torch.utils.checkpoint.checkpoint(
                _jsd_loss_chunk,
                hidden_valid[start:end],
                lm_head_weight,
                lm_head_bias,
                logit_scale,
                final_logit_softcapping,
                target_ids[start:end],
                teacher_target_logps[start:end],
                valid_candidate_mask[start:end],
                beta,
                temperature,
                add_tail_bucket,
                teacher_id_idx[start:end] if teacher_id_idx is not None else None,
                num_teachers,
                use_reentrant=False,
            )
        )
        loss = loss + chunk_loss
        jsd_sum = jsd_sum + chunk_jsd_sum
        entropy_sum = entropy_sum + chunk_entropy_sum
        teacher_entropy_sum = teacher_entropy_sum + chunk_teacher_entropy_sum
        per_teacher_stats = per_teacher_stats + chunk_per_teacher_stats
    return loss, jsd_sum, entropy_sum, teacher_entropy_sum, per_teacher_stats


def _csd_logps_chunk(hidden, weight, bias, logit_scale, softcap, target_ids, actual_ids, temperature):
    """Project a student tile and retain only sparse support and realized-token log-probabilities."""
    logits = hidden.float() @ weight.float().t()
    if bias is not None:
        logits = logits + bias.float()
    if logit_scale != 1.0:
        logits = logits * logit_scale
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    logits = logits / temperature
    max_index = logits.argmax(-1, keepdim=True)
    shifted = (logits - logits.gather(-1, max_index)).scatter(-1, max_index, 0.0)
    other_exp = shifted.exp().scatter(-1, max_index, 0.0)
    logps = shifted - torch.log1p(other_exp.sum(-1, keepdim=True))
    support = logps.gather(-1, target_ids.clamp_min(0))
    actual = logps.gather(-1, actual_ids.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        entropy = -(logps.exp() * logps).sum(-1)
    return support, actual, entropy


def _chunked_csd_loss(
    hidden,
    weight,
    bias,
    logit_scale,
    softcap,
    target_ids,
    teacher_logps,
    actual_ids,
    prefix_lengths,
    chunk_weights,
    beta,
    temperature,
    teacher_id_idx,
    num_teachers,
    chunk_size,
):
    """Compute CSD over observed chains while bounding student projection memory.

    Prefix lengths and weights live at each chunk's final student label. Other completion tokens still need
    realized-token log-probabilities for the chain products. Prefix sums retain gradients through every predictor in a
    chain. Samples must be packed without allowing a chunk to cross a sample boundary.
    """
    supports, actuals, entropies = [], [], []
    for start in range(0, hidden.size(0), chunk_size):
        end = start + chunk_size
        support, actual, entropy = torch.utils.checkpoint.checkpoint(
            _csd_logps_chunk,
            hidden[start:end],
            weight,
            bias,
            logit_scale,
            softcap,
            target_ids[start:end],
            actual_ids[start:end],
            temperature,
            use_reentrant=False,
        )
        supports.append(support)
        actuals.append(actual)
        entropies.append(entropy)
    student_logps = torch.cat(supports)
    actual_logps = torch.cat(actuals)
    # Long packed rows can accumulate large log-probability sums. Subtract
    # prefix sums in fp64 so a short chain late in a row keeps its precision.
    prefix_sum = F.pad(actual_logps.double().cumsum(0), (1, 0))
    anchor = chunk_weights > 0
    positions = torch.arange(hidden.size(0), device=hidden.device)[anchor]
    prefix_logps = prefix_sum[positions] - prefix_sum[positions - prefix_lengths[anchor]]
    candidate_mask = target_ids[anchor] >= 0
    student_logps = student_logps[anchor] + prefix_logps.unsqueeze(-1)
    student_logps = student_logps.masked_fill(~candidate_mask, -torch.inf)
    teacher_logps = teacher_logps[anchor].masked_fill(~candidate_mask, -torch.inf)
    divergence, teacher_entropy = csd_divergence(student_logps, teacher_logps, candidate_mask, beta)
    loss = (divergence * chunk_weights[anchor]).sum().float() * temperature**2
    with torch.no_grad():
        stats = divergence.new_zeros((num_teachers, 3))
        if teacher_id_idx is not None:
            values = torch.stack((torch.ones_like(divergence), divergence, teacher_entropy), dim=1)
            stats.index_add_(0, teacher_id_idx[anchor], values)
    # The prefix sums make these fp64, but a rank without trained tokens reports fp32 zeros and all are reduced together
    return (
        loss,
        divergence.detach().sum().float(),
        torch.cat(entropies)[anchor].sum(),
        teacher_entropy.sum().float(),
        stats.flatten().float(),
    )


class TokenBudgetBatcher(torch.utils.data.IterableDataset):
    """Token-budgeted dynamic batcher (the planner) wrapping [`RolloutQueueDataset`].

    Ported verbatim from [`~trainer.async_grpo_trainer.TokenBudgetBatcher`].
    """

    def __init__(self, dataset: "RolloutQueueDataset", num_processes: int, token_budget: int, metrics: dict):
        self.dataset = dataset
        self.num_processes = num_processes
        self.token_budget = token_budget
        self.metrics = metrics  # the trainer's sink, for the drop counter below

    def __iter__(self):
        rows = [[] for _ in range(self.num_processes)]
        squared_loads = [0] * self.num_processes  # Σ Lᵢ² per row, drives the balancing
        token_counts = [0] * self.num_processes  # tokens per row, drives the budget
        for sample in self.dataset:
            n = len(sample["input_ids"])
            if n > self.token_budget:
                logger.warning(
                    f"Dropping a rollout sample of {n} tokens that exceeds `token_budget={self.token_budget}`. "
                    "Raise `token_budget` to avoid dropping samples."
                )
                self.metrics["batch/dropped_oversize_count"].append(1.0)
                continue
            fits = [i for i in range(self.num_processes) if token_counts[i] + n <= self.token_budget]
            if not fits:
                yield rows
                rows = [[] for _ in range(self.num_processes)]
                squared_loads = [0] * self.num_processes
                token_counts = [0] * self.num_processes
                fits = list(range(self.num_processes))
            i = min(fits, key=lambda j: squared_loads[j])
            rows[i].append(sample)
            squared_loads[i] += n * n
            token_counts[i] += n


class StepIntervalCallback(TrainerCallback):
    """A callback that calls a function every N optimization steps."""

    def __init__(self, fn, every_n_steps: int):
        self.fn = fn
        self.every_n_steps = every_n_steps

    def on_step_end(self, _args, state, _control, **_kwargs):
        if state.global_step % self.every_n_steps == 0:
            self.fn()


class _StepMetricsCallback(TrainerCallback):
    """Flushes the step metrics at the end of every optimization step."""

    def __init__(self, trainer: "AsyncDistillationTrainer"):
        self._trainer = trainer

    def on_step_end(self, _args, _state, _control, **_kwargs):
        self._trainer._log_step_metrics()


class _OptimizerTimeCallback(TrainerCallback):
    """Times the optimizer step, which `training_step` cannot see.

    Without it, clip + step + zero_grad land in the same unmeasured gap as the rollout-queue wait and get read as
    starvation. Covers `optimizer.step()` only, not the gradient clipping that precedes it.
    """

    def __init__(self, trainer: "AsyncDistillationTrainer"):
        self._trainer = trainer
        self._t0 = None

    def on_pre_optimizer_step(self, _args, _state, _control, **_kwargs):
        self._t0 = time.perf_counter()

    def on_optimizer_step(self, _args, _state, _control, **_kwargs):
        self._trainer._step_optimizer_s += time.perf_counter() - self._t0


class _TrainBeginCallback(TrainerCallback):
    """Idempotent train-begin setup: NCCL group setup + cold weight sync to vLLM, then start the rollout worker.
    The weight sync must complete before the worker starts, which the ordering here guarantees.
    """

    def __init__(self, trainer: "AsyncDistillationTrainer"):
        self._trainer = trainer
        self._fired = False

    def on_train_begin(self, _args, _state, _control, **_kwargs):
        if self._fired:
            return
        self._fired = True
        if self._trainer.accelerator.is_main_process and self._trainer.weight_transfer is not None:
            self._trainer.weight_transfer.init_weight_transfer()
        self._trainer._sync_weight()
        if self._trainer.accelerator.is_main_process and self._trainer.rollout_worker is not None:
            self._trainer.rollout_worker.start()


class _EpochStopCallback(TrainerCallback):
    """Stop after `num_train_epochs` full passes over the prompt dataset.

    An epoch is counted in distinct prompts actually trained (recorded on the main process once their micro-batch's
    training step returns). Where [`~trainer.async_grpo_trainer`] counts prompt-groups, one prompt here yields exactly
    one training sample, so a prompt and a group are the same thing. Only the main process collates
    (`dispatch_batches=True`), so the stop decision is reduced across ranks to keep data-parallel workers in lockstep.
    """

    def __init__(self, trainer: "AsyncDistillationTrainer", target_prompts: int):
        self._trainer = trainer
        self._target = target_prompts

    def on_step_end(self, args, _state, control, **_kwargs):
        acc = self._trainer.accelerator
        trained = self._trainer._prompts_before_resume + len(self._trainer._trained_prompts)
        reached = torch.tensor(int(trained >= self._target), device=acc.device)
        if int(acc.reduce(reached, reduction="sum").item()) >= 1:
            control.should_training_stop = True
            # `max_steps` is only a safety ceiling here, so `DefaultFlowCallback` never reaches its end-of-training save.
            # Save the final step the same way, or the steps since the last multiple of `save_steps` are lost.
            if args.save_strategy == SaveStrategy.STEPS:
                control.should_save = True


def log_rollout_traces(samples: list[RolloutSample], step: int, report_to: list[str], max_traces: int = 16) -> None:
    """Log rollout samples to trackio as inspectable traces (prompt + completion + teacher/student metrics per sample).

    Call from rank 0 during training, where the HF trackio callback has already initialized the run; the traces then
    show up under the run's Traces tab so rollouts can be read directly instead of grepping logs. No-op unless trackio
    is the active logging backend (installed and listed in `report_to`). Best-effort: a trackio hiccup must never break
    training. Ported from [`~trainer.async_grpo_trainer.log_rollout_traces`]; unlike GRPO's version, there is no
    `advantage`/`group_id` to log (distillation has no group-relative baseline, see `RolloutSample`).

    Args:
        samples (`list[RolloutSample]`):
            Consumed rollout samples to log; the first `max_traces` are recorded.
        step (`int`):
            Step value the traces are logged under (e.g., the policy version, so the UI groups by policy).
        report_to (`list[str]`):
            The training args' `report_to`; logging happens only when it contains `"trackio"`.
        max_traces (`int`, *optional*, defaults to `16`):
            Maximum number of traces to log per call.
    """
    if not samples or "trackio" not in report_to or not is_trackio_available():
        return
    try:
        traces = [
            trackio.Trace(
                messages=list(sample.prompt) + list(sample.completion),
                metadata={
                    **sample.metrics,
                    "model_version": int(sample.model_version),
                    "teacher_id": sample.teacher_id,  # which teacher scored it; the one thing MOPD traces need
                    "prompt_tokens": len(sample.input_ids) - int(sample.completion_mask.sum()),
                    "completion_tokens": int(sample.completion_mask.sum()),
                },
            )
            for sample in samples[:max_traces]
        ]
        trackio.log({"rollouts": traces}, step=step)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"rollout trace logging skipped: {type(e).__name__}: {e}")


class RolloutQueueDataset(torch.utils.data.IterableDataset):
    def __init__(
        self,
        rollout_queue,
        model_version_fn,
        check_health_fn,
        stale_after_s,
        metrics,
        token_allowance,
        max_staleness=3,
        poll_interval_s=5.0,
        report_to=None,
    ):
        self.queue = rollout_queue
        self.token_allowance = token_allowance
        self.model_version_fn = model_version_fn
        self.check_health_fn = check_health_fn
        self.stale_after_s = stale_after_s
        # The trainer's metric sink, shared by reference. This dataset lives in the main process (`num_workers=0`,
        # `dispatch_batches=True`), which is also the only process where the queue wait is real, so its metrics need no
        # communication at all — they are appended straight into the sink the trainer reduces in `log()`.
        self.metrics = metrics
        # Blocking-get time, accumulated here and flushed by `_log_step_metrics` at the optimizer-step boundary — the
        # only place that knows when a step's worth of waiting is done.
        self.wait_s = 0.0
        self.consumed_tokens = 0
        self.step_tokens = 0
        self.lookahead_tokens = 0
        self.max_staleness = max_staleness
        self.poll_interval_s = poll_interval_s
        self.report_to = report_to or []
        self._trace_buf: list = []
        # Traces exist to be read, not to cover the run: a handful per sampled policy version is enough to eyeball
        # what the generator produced. Both numbers are therefore per *policy version* — `_traces_per_log` samples,
        # once every `_trace_log_interval` versions. Flushing every `_trace_log_interval` *samples* instead fired
        # ~60x per optimizer step at 484 samples/step, and since trackio writes a `metrics` row for every `log()`
        # call — empty, because the payload is all traces — the real per-step metrics ended up buried under ~60x
        # their own number of `{}` rows, which is what made the dashboard slow to query.
        self._traces_per_log = 8
        self._trace_log_interval = 8
        self._last_traced_version = -1
        # Log traces off the training path: __iter__ enqueues, a daemon thread drains. Bounded + drop-on-full so a
        # slow trackio backend never blocks sample delivery.
        self._trace_queue: queue.Queue = queue.Queue(maxsize=4)
        threading.Thread(target=self._drain_traces, name="rollout-trace-logger", daemon=True).start()

    def _drain_traces(self):
        while True:
            samples, step, ctx = self._trace_queue.get()
            # Replay the main-thread context captured at enqueue: trackio's run lives in a ContextVar this daemon
            # thread wouldn't otherwise inherit, so trackio.log() would raise "call init() first".
            ctx.run(log_rollout_traces, samples, step=step, report_to=self.report_to)

    def __iter__(self):
        while True:
            t0 = time.time()
            while True:
                try:
                    sample = self.queue.get(timeout=self.poll_interval_s)
                    break
                except queue.Empty:
                    # Returning here would broadcast None through accelerate's dispatch loop. A single `t0` is kept
                    # across repeated empty polls (rather than restarting the outer loop) so `perf/rollout_wait_s`
                    # reflects the true time blocked on an empty queue, not just the last poll interval (see
                    # huggingface/trl#6489, the same bug in `AsyncGRPOTrainer.RolloutQueueDataset`).
                    self.check_health_fn(self.stale_after_s)
            now = time.time()
            wait_s = now - t0
            self.wait_s += wait_s
            if wait_s > 1.0:
                logger.info(f"waited {wait_s:.1f}s for sample (qsize={self.queue.qsize()})")
            self.consumed_tokens += len(sample.input_ids)
            self.token_allowance.value = self.consumed_tokens + self.lookahead_tokens

            version = self.model_version_fn()
            staleness = version - sample.model_version
            if staleness > self.max_staleness:
                logger.info(f"dropping stale sample (staleness={staleness}, max={self.max_staleness})")
                self.metrics["sample/dropped_stale_count"].append(1.0)
                continue  # drop stale, pull next
            self.step_tokens += len(sample.input_ids)

            # Three different views of the same queue, and they must not be confused with each other:
            #   `rollout/queue_size`         how many scored samples are in it, counted where the TRAINER consumes
            #                                them rather than where the worker filled it
            #   `sample/time_in_queue_s`     how long THIS sample sat in it — its own idle time, and the seconds
            #                                half of its off-policyness
            #   `perf/rollout_wait_s`        how long the TRAINER sat blocked because the queue was empty
            # An empty queue with the trainer waiting is generation-bound; a queue holding `max_staleness - 1` steps with no
            # wait is trainer-bound (and then `rollout/backpressure_s` is what generation lost to it).
            self.metrics["rollout/queue_size"].append(float(self.queue.qsize()))
            if sample.enqueued_at is not None:
                self.metrics["sample/time_in_queue_s"].append(now - sample.enqueued_at)
            # Freshness
            self.metrics["sample/staleness_mean"].append(float(staleness))
            self.metrics["sample/staleness_max"].append(float(staleness))

            if version % self._trace_log_interval == 0 and version != self._last_traced_version:
                self._trace_buf.append(sample)
                if len(self._trace_buf) >= self._traces_per_log:
                    try:
                        # Capture the main-thread context (holds trackio's run) so the drain thread can replay it.
                        self._trace_queue.put_nowait((self._trace_buf, version, contextvars.copy_context()))
                    except queue.Full:
                        pass
                    self._trace_buf = []
                    self._last_traced_version = version

            example = {
                "input_ids": sample.input_ids,
                "completion_mask": sample.completion_mask,
                "teacher_topk_ids": sample.teacher_topk_ids,
                "teacher_topk_logprobs": sample.teacher_topk_logprobs,
                "teacher_id": sample.teacher_id,
                "prompt_id": sample.prompt_id,  # counted by the collator, never sent to the model
                "metrics": sample.metrics,  # per-sample scalars, including CSD alignment coverage
            }
            if sample.csd_prefix_lengths is not None:
                example["csd_prefix_lengths"] = sample.csd_prefix_lengths
                example["csd_weights"] = sample.csd_weights
            yield example


class _EmptyIterableDataset(torch.utils.data.IterableDataset):
    """Placeholder for non-rank-0 processes. Never actually iterated."""

    def __iter__(self):
        return iter([])


@dataclass
class DataCollatorForRollout(DataCollatorMixin):
    """
    Padding-free collator (the packer) for rollout samples. Packs a micro-batch (already partitioned into
    `num_processes` rows by the upstream planner, [`TokenBudgetBatcher`]) into one packed row per DP rank, with
    `position_ids` resetting per sequence. Rows are padded only to the longest row, so the batch stays rectangular for
    `DataLoaderDispatcher` to scatter row `i` -> rank `i`; this inter-rank padding is stripped per-rank in
    `compute_loss`.

    Structurally the same as [`~trainer.async_grpo_trainer.DataCollatorForRollout`], with `advantages` replaced by
    `teacher_topk_ids` / `teacher_topk_logprobs` (already padded by the worker to `teacher_top_k + 1` candidates with
    id `-1` / logprob `-inf`, then packed along the sequence dimension like every other per-token field).

    Args:
        pad_token_id (`int`):
            Token id used to pad `input_ids`.
        num_processes (`int`, *optional*, defaults to `1`):
            Number of DP ranks; the micro-batch is packed into this many rows.
        teacher_id_to_idx (`dict[str, int]`, *optional*):
            Maps each configured `teacher_server_urls` key to a stable integer index, packed per-position (like every
            other per-token field) as `teacher_id_idx` so `compute_loss` can break `jsd`/`entropy`/ `teacher_entropy`
            down per teacher (MOPD). `None` when there's only one teacher (no breakdown needed).
        metrics (`dict[str, list]`, *optional*):
            The trainer's metric sink, appended to with this micro-batch's sample and packing metrics.
        token_budget (`int`, *optional*, defaults to `0`):
            Per-row token cap of the planner, or `0` when batching by fixed sample count.
    """

    pad_token_id: int
    num_processes: int = 1
    teacher_id_to_idx: dict[str, int] | None = None
    return_tensors: str = "pt"
    # The trainer's metric sink, shared by reference.
    metrics: dict[str, list] = field(default_factory=lambda: defaultdict(list))
    token_budget: int = 0

    def torch_call(self, examples: list[Any]) -> dict[str, Any]:
        # The dataloader uses batch_size=1 over a planner that pre-partitions each micro-batch into `num_processes`
        # rows, so `examples` is a length-1 list holding that single micro-batch (one group per rank).
        (groups,) = examples

        input_ids, attention_mask, completion_mask, position_ids = [], [], [], []
        teacher_topk_ids, teacher_topk_logprobs = [], []
        teacher_id_idx = [] if self.teacher_id_to_idx else None
        for group in groups:
            seq_lengths = [len(example["input_ids"]) for example in group]
            ids = np.concatenate([example["input_ids"] for example in group])
            input_ids.append(torch.as_tensor(ids, dtype=torch.long))
            attention_mask.append(torch.ones(len(ids), dtype=torch.long))
            completion_mask.append(
                torch.as_tensor(np.concatenate([example["completion_mask"] for example in group]), dtype=torch.long)
            )
            position_ids.append(torch.cat([torch.arange(n) for n in seq_lengths]))

            teacher_topk_ids.append(
                torch.as_tensor(np.concatenate([example["teacher_topk_ids"] for example in group]), dtype=torch.long)
            )
            teacher_topk_logprobs.append(
                torch.as_tensor(
                    np.concatenate([example["teacher_topk_logprobs"] for example in group]), dtype=torch.float32
                )
            )

            if teacher_id_idx is not None:
                # One teacher_id per example, broadcast across its own tokens (constant within a sample).
                idx_per_token = [
                    self.teacher_id_to_idx[example["teacher_id"]]
                    for example, n in zip(group, seq_lengths, strict=True)
                    for _ in range(n)
                ]
                teacher_id_idx.append(torch.tensor(idx_per_token, dtype=torch.long))

        input_ids = pad(input_ids, padding_value=self.pad_token_id)
        attention_mask = pad(attention_mask, padding_value=0)
        completion_mask = pad(completion_mask, padding_value=0)
        position_ids = pad(position_ids, padding_value=0)
        teacher_topk_ids = pad(teacher_topk_ids, padding_value=-1)
        if teacher_id_idx is not None:
            teacher_id_idx = pad(teacher_id_idx, padding_value=-1)
        teacher_topk_logprobs = pad(teacher_topk_logprobs, padding_value=float("-inf"))

        all_examples = [example for group in groups for example in group]

        # Total valid completion tokens across the micro-batch. Repeated per rank so that DataLoaderDispatcher
        # (dispatch_batches=True) slices correctly on dim=0.
        n_trained_tokens = sum(int(example["completion_mask"].sum()) for example in all_examples)
        global_n_tokens = torch.full((self.num_processes,), float(n_trained_tokens), dtype=torch.float32)

        sample_tokens = [len(example["input_ids"]) for example in all_examples]
        n_forward_tokens = sum(sample_tokens)
        mean_seq_len = n_forward_tokens / len(all_examples)
        global_n_forward_tokens = torch.full((self.num_processes,), float(n_forward_tokens), dtype=torch.float32)
        mean_seq_len_t = torch.full((self.num_processes,), float(mean_seq_len), dtype=torch.float32)

        self._log_metrics(groups=groups, all_examples=all_examples, padded=attention_mask)

        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "completion_mask": completion_mask,
            "position_ids": position_ids,
            "teacher_topk_ids": teacher_topk_ids,
            "teacher_topk_logprobs": teacher_topk_logprobs,
            "global_n_tokens": global_n_tokens,
            "global_n_forward_tokens": global_n_forward_tokens,
            "mean_seq_len": mean_seq_len_t,
            # The trainer records these prompts once this micro-batch is trained: the dataloader collates one ahead.
            "global_prompt_ids": torch.tensor(sorted({example["prompt_id"] for example in all_examples})).repeat(
                self.num_processes, 1
            ),
        }
        if teacher_id_idx is not None:
            batch["teacher_id_idx"] = teacher_id_idx
        if "csd_prefix_lengths" in all_examples[0]:
            for key in ("csd_prefix_lengths", "csd_weights"):
                values = [torch.as_tensor(np.concatenate([example[key] for example in group])) for group in groups]
                batch[key] = pad(values, padding_value=0)
            n_chunks = sum(int((example["csd_weights"] > 0).sum()) for example in all_examples)
            batch["global_n_chunks"] = torch.full((self.num_processes,), float(n_chunks))
        return batch

    def _log_metrics(
        self, groups: list[list[dict[str, Any]]], all_examples: list[dict[str, Any]], padded: torch.Tensor
    ) -> None:
        """Append this micro-batch's sample and packing metrics straight into the trainer's sink.

        Rank 0 holds the whole micro-batch, so anything that is a property of the batch rather than of the model can be
        aggregated here instead of being packed into NaN-padded tensors, broadcast to every rank and reduced back —
        which is what this trainer used to do to compute a number rank 0 already had.
        """
        # A training row's tokens split in two: those the loss is taken over (`completion_mask == 1`) and those merely
        # forwarded — the prompt, and any completion position the teacher scored no candidate for. FLOPs are spent on
        # both, so both are worth a number, and their ratio is what says how much of the forward earns no gradient.
        forwarded = [len(example["input_ids"]) for example in all_examples]
        trained = [int(example["completion_mask"].sum()) for example in all_examples]
        self.metrics["sample/forwarded_tokens_mean"].append(sum(forwarded) / len(forwarded))
        self.metrics["sample/forwarded_tokens_max"].append(float(max(forwarded)))
        self.metrics["sample/trained_tokens_mean"].append(sum(trained) / len(trained))
        self.metrics["batch/masked_token_frac"].append((sum(forwarded) - sum(trained), sum(forwarded)))

        # Per-sample scalars, nan-aware: each key averages over the samples that carry it rather than over the whole
        # micro-batch. CSD measures alignment coverage here.
        keys = dict.fromkeys(key for example in all_examples for key in example["metrics"])
        for key in keys:
            values = [example["metrics"][key] for example in all_examples if key in example["metrics"]]
            valid = [v for v in values if not math.isnan(v)]
            self.metrics[key].append(sum(valid) / len(valid) if valid else float("nan"))

        # Packing quality. `row_imbalance` is what the Σ Lᵢ²-balancing planner exists to keep near 1.0: attention is
        # O(L²), so it is Σ Lᵢ² and not the token count that predicts which rank stalls the gradient all-reduce.
        row_tokens = [sum(len(example["input_ids"]) for example in group) for group in groups]
        squared_loads = [sum(len(example["input_ids"]) ** 2 for example in group) for group in groups]
        self.metrics["batch/samples_per_row"].append(len(all_examples) / len(groups))
        self.metrics["batch/row_tokens_mean"].append(sum(row_tokens) / len(row_tokens))
        self.metrics["batch/row_tokens_max"].append(float(max(row_tokens)))
        self.metrics["batch/row_imbalance"].append(max(squared_loads) / (sum(squared_loads) / len(squared_loads)))
        if self.token_budget:
            self.metrics["batch/row_fill_frac"].append((sum(row_tokens), self.token_budget * len(row_tokens)))
        # Inter-rank padding, added so the batch is rectangular for the dispatcher. It costs broadcast bytes only:
        # `compute_loss` strips it before the forward, so no FLOPs are spent on it.
        self.metrics["batch/pad_frac"].append((padded.numel() - int(padded.sum()), padded.numel()))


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


def _revert_weight_conversion(
    model: torch.nn.Module, name: str, tensor: torch.Tensor
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield the checkpoint names and tensors that transformers converted `tensor` from on load."""
    # vLLM takes the checkpoint names and layout, which transformers converts on load from 5.0 (#9027)
    if Version(transformers.__version__) >= Version("5.0.0"):
        from transformers.core_model_loading import revert_weight_conversion

        yield from revert_weight_conversion(model, {name: tensor}).items()
    else:
        yield name, tensor


def _iter_vllm_named_params(model: torch.nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield `(name, tensor)` for every parameter and persistent buffer the vLLM server receives, by transformers name.

    The weight manifest built once in `__init__` and the stream sent by `_streaming_iter` must agree
    element-for-element — the server sizes its receive buffers from the manifest — so both walk this generator rather
    than each re-deriving the name cleanup. Parameters are yielded as-is: `DTensor.shape` is the global shape, so
    building the manifest costs no all-gather.
    """
    is_peft = is_peft_model(model)
    # Persistent buffers are checkpoint weights too, and vLLM 0.35 rejects an update that skips them (#8786)
    persistent_buffers = (
        (f"{module_name}.{name}" if module_name else name, buffer)
        for module_name, module in model.named_modules()
        for name, buffer in module.named_buffers(recurse=False)
        if name not in module._non_persistent_buffers_set
    )
    for name, param in itertools.chain(model.named_parameters(), persistent_buffers):
        # Strip the prefixes DDP/FSDP1 and gradient checkpointing add, so the names match vLLM's
        name = name.removeprefix("module.").replace("_checkpoint_wrapped_module.", "")
        # When using PEFT, we need to recover the original parameter name
        name = name.removeprefix("base_model.model.").replace(".base_layer", "")
        # Skip PEFT layers: they don't exist in vLLM, and they are merged into the weights they adapt.
        if is_peft and model.prefix in name:
            continue
        # When module to save, remove its prefix and discard the original module
        # and the other adapters' copies (e.g., a "ref" adapter)
        if "original_module" in name or ("modules_to_save." in name and "modules_to_save.default." not in name):
            continue
        name = name.replace("modules_to_save.default.", "")
        yield name, param


# Ranks vLLM builds stacked LoRA buffers for. Any other value crashes engine construction.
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
    target_modules = peft_config.target_modules or []
    if isinstance(target_modules, str):  # a regex matching module names, rather than a collection of them
        target_modules = [target_modules]
    if any("lm_head" in module or "embed_tokens" in module for module in target_modules):
        raise ValueError(
            f"`target_modules={peft_config.target_modules}` targets the head or the embeddings. vLLM restricts LoRA "
            f"on those layers and drops the head delta from `prompt_logprobs` entirely "
            f"(https://github.com/vllm-project/vllm/issues/51594), so the trainer and the server would disagree on "
            f"every logprob. Sync merged weights instead."
        )
    return peft_config


def save_lora_adapter(model: "PeftModel", accelerator: Accelerator, adapter_name: str, dest_dir: str) -> None:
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


def select_adapter_sync(server_info: dict, model: "PeftModel", args: AsyncDistillationConfig) -> bool:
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
        args ([`AsyncDistillationConfig`]):
            The training arguments; `max_staleness` sets how many adapter versions the server must hold at once.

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
    min_loras = args.max_staleness + 2
    if server_lora_config["max_loras"] < min_loras:
        raise ValueError(
            f"The vLLM server was started with `--max-loras {server_lora_config['max_loras']}`, but "
            f"`max_staleness={args.max_staleness}` lets requests still name {min_loras - 1} distinct policy "
            f"versions, and each sync loads the next one before unloading the oldest. Restart the server with "
            f"`--max-loras {min_loras}`, or lower `max_staleness`."
        )
    return True


class AsyncDistillationTrainer(_BaseTrainer):
    """
    Async counterpart to [`DistillationTrainer`], architected exactly like [`AsyncGRPOTrainer`]: a background rollout
    worker generates the student's on-policy completions and scores them against a teacher server while training
    proceeds concurrently, decoupling rollout from the gradient-update loop. Where GRPO's clipped policy-gradient loss
    reads a group-relative advantage, this trainer's `compute_loss` reads a sparse per-position teacher distribution
    and minimizes a generalized JSD against it (see `AsyncDistillationConfig.beta`), always on-policy: the student
    generates every completion it trains on.

    Unlike the synchronous `DistillationTrainer`, this trainer only supports scoring against a teacher served over HTTP
    (an external vLLM server). A local (in-process, GPU) teacher forward pass cannot run inside the rollout worker's
    CUDA-disabled spawned child process the way GRPO's reward functions can, and would instead need to run back in the
    main training process; that path is not implemented yet.

    Example:

    ```python
    >>> from trl.experimental.async_distillation import AsyncDistillationTrainer
    >>> from datasets import load_dataset

    >>> dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

    >>> trainer = AsyncDistillationTrainer(
    ...     model="Qwen/Qwen2.5-0.5B-Instruct",
    ...     train_dataset=dataset,
    ... )
    >>> trainer.train()
    ```

    Args:
        model (`str` or [`~transformers.PreTrainedModel`]):
            Student model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or a
              path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`]. The model is loaded with the architecture declared in
              its config: [`~transformers.AutoModelForImageTextToText`] for a vision-language checkpoint,
              [`~transformers.AutoModelForCausalLM`] otherwise.
            - A [`~transformers.PreTrainedModel`] object. Its attention implementation is switched to the trainer's
              FlashAttention backend for padding-free training.

            The model name from the config is used to identify the student model on its vLLM server.
        args ([`experimental.async_distillation.AsyncDistillationConfig`], *optional*):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. Must include a `"prompt"` column
            ([conversational](dataset_formats#conversational) format). Any additional columns are ignored.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*):
            Processing class used to process the data. If `None`, it is loaded from the model's name with
            [`~transformers.AutoTokenizer.from_pretrained`]. If it has no padding token, `tokenizer.eos_token` is used.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*):
            List of callbacks to customize the training loop, added to the default callbacks (see
            [here](https://huggingface.co/docs/transformers/main_classes/callback)).
        optimizers (`tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Defaults to `AdamW` and a linear schedule
            controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped. When the student's vLLM
            server was started with `--enable-lora`, a LoRA adapter is synced to it as an adapter rather than as merged
            weights; see the LoRA section of the AsyncDistillation documentation.
    """

    loss_is_scaled_for_ga = True

    _tag_names = ["trl", "async-distillation"]
    _name = "AsyncDistillation"
    _paper = {
        "title": "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes",
        "id": "2306.13649",
        # docstyle-ignore
        "citation": textwrap.dedent("""\
            @inproceedings{agarwal2024on-policy,
                title        = {{On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes}},
                author       = {Rishabh Agarwal and Nino Vieillard and Yongchao Zhou and Piotr Stanczyk and Sabela Ramos Garea and Matthieu Geist and Olivier Bachem},
                year         = 2024,
                booktitle    = {The Twelfth International Conference on Learning Representations, {ICLR} 2024, Vienna, Austria, May 7-11, 2024},
                publisher    = {OpenReview.net},
                url          = {https://openreview.net/forum?id=3zKtaqxLhW},
            }"""),
    }

    def __init__(
        self,
        model: "str | PreTrainedModel",
        args: AsyncDistillationConfig | None = None,
        train_dataset: Dataset | IterableDataset | None = None,
        processing_class: PreTrainedTokenizerBase | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None] = (None, None),
        peft_config: "PeftConfig | None" = None,
    ):
        if args is None:
            model_name = model if isinstance(model, str) else get_config_model_id(model.config)
            model_name = model_name.split("/")[-1]
            args = AsyncDistillationConfig(f"{model_name}-AsyncDistillation")

        # Model
        # PEFT initializes the adapter weights randomly, so set_seed must be done before creating the model to ensure
        # reproducibility.
        set_seed(args.seed)
        # FlashAttention is required: training runs in padding-free mode, where sequences are concatenated into a
        # single row and attention is derived from `position_ids` resets. SDPA/eager can't handle this. Unlike
        # AsyncGRPOTrainer, the student's own lm_head is NOT given a fused head (via `add_fused_lm_head`), a chunked
        # realized-token-only head at load time: the divergence loss needs the student's log-probs at several
        # candidate token ids per position (the teacher's top-k + tail), not just the realized token's logprob, which
        # is all that head supports. `compute_loss` chunks the lm_head projection itself instead (`_jsd_loss_chunk`),
        # a different mechanism that does support multiple candidate ids per position.
        # FlashAttention-3 has no Blackwell kernels, and FlashAttention-4 crashes or hangs on some setups (#9153)
        if torch.version.hip:
            attn_implementation = "kernels-community/aiter-flash-attn@v2"
        elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
            attn_implementation = "kernels-community/flash-attn2@v4"
        else:
            attn_implementation = "kernels-community/flash-attn3"
        if isinstance(model, str):
            model_init_kwargs = dict(args.model_init_kwargs or {})  # copy to avoid mutating model_init_kwargs
            model_init_kwargs.setdefault("trust_remote_code", args.trust_remote_code)
            model_init_kwargs.setdefault("dtype", args.dtype)
            if "device_map" in model_init_kwargs:
                raise ValueError(
                    "`AsyncDistillationTrainer` places the model on its device itself, so `device_map` can't be set "
                    "in `model_init_kwargs`. Remove it."
                )
            attn_implementation = model_init_kwargs.get("attn_implementation", attn_implementation)
            # A per-sub-config dict loads with the model: `set_attn_implementation` rejects or drops it (#8695)
            if not isinstance(attn_implementation, dict):
                model_init_kwargs.pop("attn_implementation", None)
            model_revision = model_init_kwargs.get("revision")
            model = create_model_from_path(model, device_map=None, **model_init_kwargs)
        else:
            model_revision = None
            if args.model_init_kwargs is not None:
                logger.warning(
                    "You passed `model_init_kwargs` to the `AsyncDistillationConfig`, but your model is already "
                    "instantiated. The `model_init_kwargs` will be ignored."
                )
        if not isinstance(attn_implementation, dict):
            # Text-only training: FlashAttention goes on the language model, even if the full model refuses it (#8763)
            attn_model = model.get_decoder()
            # Before transformers 5.24.0, a FlashAttention kernel from the Hub skips the model's support check (#8324)
            if (
                Version(transformers.__version__) < Version("5.24.0")
                and "flash" in attn_implementation
                and not attn_model._supports_flash_attn
            ):
                raise ValueError(
                    f"{attn_model.__class__.__name__} does not support Flash Attention yet, so it cannot use the "
                    f"`{attn_implementation}` kernel."
                )
            attn_model.set_attn_implementation(attn_implementation)

        text_attn = model.get_decoder().config._attn_implementation
        if not isinstance(text_attn, str) or "flash" not in text_attn:
            raise ValueError(
                "`AsyncDistillationTrainer` requires a FlashAttention implementation for padding-free packed rows, "
                f"got `{text_attn}`. Non-FlashAttention backends would attend across packed sample boundaries."
            )

        if args.use_liger_kernel:
            raise NotImplementedError("`use_liger_kernel` is not supported yet.")

        text_config = model.config.get_text_config()
        layer_types = set(getattr(text_config, "layer_types", None) or []) - {
            "full_attention",
            "sliding_attention",
            "moe",
            "mlp",
        }
        if layer_types not in (set(), {"linear_attention"}, {"conv"}):
            raise ValueError(
                f"{type(model).__name__} has {sorted(layer_types)} layers. Padding-free packing only isolates "
                "attention, transformers' gated DeltaNet and Mamba2 layers, and LFM2's short convolutions; any other "
                "recurrent, convolutional, or hybrid layer would scan across packed samples."
            )
        if "linear_attention" in layer_types and Version(transformers.__version__) < Version("5.15.0"):
            raise ValueError(
                f"Padding-free packing of {type(model).__name__}'s linear attention layers requires "
                "transformers>=5.15.0: before it, these layers do not call the module-level functions TRL patches, "
                "so they would scan across samples."
            )
        if layer_types == {"conv"} and Version(transformers.__version__) < Version("5.22.0"):
            raise ValueError(
                f"Padding-free packing of {type(model).__name__}'s short convolution layers requires "
                "transformers>=5.22.0: before it, these layers do not pass the forward's keyword arguments down to "
                "the module-level function TRL patches, so they would scan across samples."
            )
        self._uses_tree_ops = bool(layer_types)
        if self._uses_tree_ops:
            from ...trainer.async_grpo_trainer import patch_tree_ops

            if not patch_tree_ops(model, *layer_types):
                raise ValueError(
                    f"{type(model).__name__}'s {sorted(layer_types)} layers don't run through the functions TRL "
                    "patches (transformers' gated DeltaNet, Mamba2 or short convolution), so they would scan across "
                    "samples."
                )

        # MoE load-balancing auxiliary loss. `output_router_logits` in the config means the model returns its router
        # logits; `router_aux_loss_coef` is the architecture's own coefficient, 0.0 when the config declares none.
        coef = args.router_aux_loss_coef
        self.router_aux_loss_coef = getattr(text_config, "router_aux_loss_coef", 0.0) if coef is None else coef
        if coef and not hasattr(text_config, "output_router_logits"):
            raise ValueError(
                f"`router_aux_loss_coef` is set to {coef} but {type(model).__name__} is not a Mixture-of-Experts model "
                f"that returns its router logits, so there is no auxiliary loss to weight."
            )
        self.aux_loss_enabled = hasattr(text_config, "output_router_logits") and self.router_aux_loss_coef != 0.0

        self._is_vlm = text_config is not model.config

        # Processing class
        if processing_class is None:
            processing_class = AutoTokenizer.from_pretrained(
                get_config_model_id(model.config), revision=model_revision, trust_remote_code=args.trust_remote_code
            )
        if processing_class.pad_token is None:
            processing_class.pad_token = processing_class.eos_token
        # The model must agree with the tokenizer on the pad token from construction, so mirror it onto the model
        # configs.
        model.config.get_text_config().pad_token_id = processing_class.pad_token_id
        model.generation_config.pad_token_id = processing_class.pad_token_id

        # The chat template's end-of-turn token also ends a completion (#8566)
        if train_dataset is not None and is_conversational(next(iter(train_dataset))):
            end_of_turn_id = get_chat_template_end_of_turn_token_id(processing_class)
            eos_token_ids = model.generation_config.eos_token_id
            if eos_token_ids is None:
                eos_token_ids = []
            elif isinstance(eos_token_ids, int):
                eos_token_ids = [eos_token_ids]
            if end_of_turn_id is not None and end_of_turn_id not in eos_token_ids:
                model.generation_config.eos_token_id = [*eos_token_ids, end_of_turn_id]

        # Every eos id the model declares (e.g., an end-of-turn token) ends a completion, not only the tokenizer's
        eos_token_ids = model.generation_config.eos_token_id
        if eos_token_ids is None:
            eos_token_ids = []
        elif isinstance(eos_token_ids, int):
            eos_token_ids = [eos_token_ids]
        if processing_class.eos_token_id not in eos_token_ids:
            eos_token_ids = [processing_class.eos_token_id, *eos_token_ids]
        self.eos_token_ids = eos_token_ids

        # PEFT
        if peft_config is not None:
            if not is_peft_available():
                raise ImportError(
                    "You passed `peft_config` but the `peft` library is not installed. "
                    "Install it with `pip install trl[peft]`."
                )
            if not isinstance(peft_config, PeftConfig):
                raise TypeError(
                    f"`peft_config` must be a `peft.PeftConfig` instance (e.g., `peft.LoraConfig`), "
                    f"got {type(peft_config).__name__}."
                )
            if is_peft_model(model):
                raise ValueError(
                    "You passed a `PeftModel` instance together with a `peft_config` to the trainer. Please first merge "
                    "and unload the existing adapter, save the resulting base model, and then pass that base model along "
                    "with the new `peft_config` to the trainer."
                )
            # Unlike `GRPOTrainer`, no `autocast_adapter_dtype=False` branch (it works around a DeepSpeed ZeRO-3
            # dtype mismatch, and AsyncDistillation is FSDP2-only) and no "ref" adapter (there is no reference model).
            model = get_peft_model(model, peft_config)

        if is_peft_model(model) and isinstance(model.get_output_embeddings(), BaseTunerLayer):
            # The log-probabilities are computed by multiplying the hidden states by `lm_head.weight` directly, so an
            # adapter on the LM head would be ignored and never trained.
            raise ValueError(
                "Applying a PEFT adapter to `lm_head` is not supported: the log-probabilities are computed from "
                "`lm_head.weight` directly, so the adapter would never be trained. Remove `'lm_head'` from your "
                "`target_modules`."
            )

        # Train the text model only: freeze everything else (the vision tower, the projector). The text model and the
        # output head are left as they are, so with an adapter, only the adapter trains. The text model is located
        # through the text config, since module names differ across architectures (`model.language_model` for Qwen-VL
        # and Gemma 3, `model.text_model` for SmolVLM).
        if self._is_vlm:
            text_model = next(
                module
                for module in model.modules()
                if isinstance(module, PreTrainedModel) and module is not model and module.config is text_config
            )
            trained = {
                id(param) for module in (text_model, model.get_output_embeddings()) for param in module.parameters()
            }
            for param in model.parameters():
                if id(param) not in trained:
                    param.requires_grad_(False)

        # Reentrant checkpointing (default before transformers 5.0.0, see transformers#43203) needs input gradients
        if (
            is_peft_model(model)
            and args.gradient_checkpointing
            and (
                Version(transformers.__version__) < Version("5.0.0")
                or (args.gradient_checkpointing_kwargs or {}).get("use_reentrant")
            )
        ):
            model.enable_input_require_grads()

        # Initialize the Trainer
        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        precision = self.accelerator.mixed_precision
        self.compute_dtype = {
            "bf16": "bfloat16",
            "fp16": "float16",
            "no": str(self.model.dtype).removeprefix("torch."),
        }.get(precision, precision)
        self._peak_flops_per_device = get_peak_flops_per_device(self.accelerator, self.compute_dtype)

        # Epoch handling: stop after num_train_epochs full passes over the PROMPT dataset, counted as distinct
        # prompts trained. Unlike AsyncGRPOTrainer there is no num_generations multiplier and no forking: each dataset
        # row yields exactly one training sample, not a group of them.
        self._trained_prompts: set[int] = set()
        # Tracks restart to match `num_train_epochs`
        self._prompts_before_resume = 0
        self._epoch_stop_prompts: int | None = None
        # This must happen after super().__init__() so that self.accelerator.num_processes is available. The training
        # dataloader is driven by the async rollout queue (an IterableDataset with no __len__), so max_steps must be
        # set explicitly for transformers.Trainer's step-counting to work.
        samples_per_step = (
            self.args.per_device_train_batch_size
            * self.args.gradient_accumulation_steps
            * self.accelerator.num_processes
        )
        if self.args.max_steps <= 0 and train_dataset is not None and hasattr(train_dataset, "__len__"):
            self._epoch_stop_prompts = math.ceil(self.args.num_train_epochs * len(train_dataset))
            # max_steps is a safety ceiling, left uninflated unlike AsyncGRPOTrainer's: `lr_scheduler_type` defaults
            # to `linear` here, so its value also sets the decay horizon. Under `TokenBudgetBatcher` (the default once
            # `token_budget` is set, see below) a step consumes more samples than assumed here, so the run reaches the
            # prompt count first; sequences near the whole budget consume fewer and stop short of it.
            samples_per_epoch = len(train_dataset)
            self.args.max_steps = math.ceil(self.args.num_train_epochs * samples_per_epoch / samples_per_step)
            logger.info(
                f"Epoch-driven stop: {self._epoch_stop_prompts} prompts "
                f"({self.args.num_train_epochs} epochs x {len(train_dataset)} prompts); "
                f"max_steps={self.args.max_steps} is a safety ceiling."
            )

        # `compute_loss` bypasses `lm_head` by calling `unwrapped_model.base_model(...)` directly, which skips the
        # wrapper's forward; route it through `_forward_redirection` so DDP.forward() fires `prepare_for_backward()`
        # and FSDP keeps the student's sharded parameters materialized for the projection. Mirrors
        # `DistillationTrainer`'s identical need for its own chunked JSD path.
        self._forward_redirection = _ForwardRedirection()

        # The base Trainer's data-skip replay loop doesn't apply to AsyncDistillation's live rollout queue;
        # force it off regardless of what the user passed.
        if not self.args.ignore_data_skip:
            logger.warning(
                "`ignore_data_skip` is forced to `True` for AsyncDistillation because the base Trainer's "
                "skip-and-replay loop does not apply to a live rollout queue."
            )
        self.args.ignore_data_skip = True

        # The metric sink. Values are floats, or `(numerator, denominator)` pairs for rates
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        # MOPD (multi-teacher on-policy distillation): a stable teacher_id -> index mapping so compute_loss can
        # break jsd/entropy/teacher_entropy down per teacher. Skipped (no per-teacher breakdown) with one teacher.
        self._teacher_ids = list(self.args.teacher_server_urls)
        self._teacher_id_to_idx = {tid: i for i, tid in enumerate(self._teacher_ids)}
        self._current_train_step_time = 0.0
        self._last_step_end_time = None
        self._rollout_dataset = None
        # Accumulated across one optimizer step's micro-batches, flushed by `_log_step_metrics`.
        self._step_forward_s = 0.0
        self._step_optimizer_s = 0.0
        self._step_microbatches = 0
        self._step_forward_tokens = 0.0
        self._step_trained_tokens = 0.0
        self._step_seq_len_weighted = 0.0
        self._step_samples = 0.0
        self.model_version = 0
        # Adapter-only vLLM sync is derived from a PEFT model plus a server started with `--enable-lora`, rather
        # than configured. Rank 0 probes and broadcasts the answer below.
        self._lora_sync = False
        self._lora_name = "trl-policy"
        # Absolute: the path is resolved by the *server's* process, which has its own working directory and may not
        # be on this machine. vLLM reads a path it cannot resolve as a Hub repo id, failing deep inside the engine.
        self._lora_dir = os.path.abspath(os.path.join(self.args.output_dir, ".vllm_lora"))
        # Captured once, so a trainer that later activates another adapter does not ship that one as the policy.
        self._adapter_name = model.active_adapters[0] if is_peft_model(model) else None
        # Weight sync and the token-budget query target the STUDENT's vLLM server. The teacher's server is never
        # written to (no weight transfer), so it has no analogous client here.
        self.vllm_client = (
            VLLMClient(self.args.vllm_server_base_url, self.args.vllm_server_timeout)
            if self.accelerator.is_main_process
            else None
        )
        # Rank 0 probes the server for the sync mode, which every rank must agree on: one arm runs a collective
        # adapter save, the other a collective parameter gather, and a split decision hangs both. A failed probe is
        # broadcast in its place and raised on every rank before rank 0 builds anything else, since raising on rank 0
        # alone would leave the others waiting in this collective.
        if is_peft_model(model):
            lora_sync = None
            if self.accelerator.is_main_process:
                try:
                    lora_sync = self._init_lora_sync(model)
                except Exception as error:
                    lora_sync = error
            lora_sync = broadcast_object_list([lora_sync], from_process=0)[0]
            if isinstance(lora_sync, Exception):
                raise lora_sync
            self._lora_sync = lora_sync
            # The merged sync sends vLLM the base weights with the LoRA deltas merged in, which other PEFT methods and
            # LoRA biases don't fit
            if not lora_sync and any(
                not isinstance(config, LoraConfig) or config.lora_bias for config in model.peft_config.values()
            ):
                raise ValueError(
                    "Syncing merged weights to vLLM supports LoRA adapters without `lora_bias` only: vLLM receives the "
                    "base weights with the LoRA deltas merged in."
                )
        # Create worker and queue on rank 0
        if self.accelerator.is_main_process:
            if self.train_dataset is None:
                raise ValueError("`train_dataset` is required for `AsyncDistillationTrainer`")

            if self._lora_sync:
                # The adapter reaches the server as a directory path over HTTP, so there is no NCCL transfer group to
                # build and no manifest to collect.
                self.weight_transfer = None
            else:
                # Collect weight metadata once, names/dtypes/shapes are fixed for the lifetime of training.
                # DTensor.shape returns the global shape without triggering any all-gather.
                weight_names, weight_dtype_names, weight_shapes = [], [], []
                base_model = model.get_base_model() if is_peft_model(model) else model
                for name, param in _iter_vllm_named_params(model):
                    # Reverted on the meta device, which gives the checkpoint names and shapes without gathering
                    meta = torch.empty(param.shape, dtype=param.dtype, device="meta")
                    for checkpoint_name, tensor in _revert_weight_conversion(base_model, name, meta):
                        weight_names.append(checkpoint_name)
                        weight_dtype_names.append(str(tensor.dtype).split(".")[-1])
                        weight_shapes.append(list(tensor.shape))
                self.weight_transfer = WeightTransferClient(
                    vllm_client=self.vllm_client,
                    weight_update_info={
                        "names": weight_names,
                        "dtype_names": weight_dtype_names,
                        "shapes": weight_shapes,
                    },
                )

            self.rollout_worker = AsyncRolloutWorker(
                model_name=get_config_model_id(model.config),
                lora_name=self._lora_name if self._lora_sync else None,
                dataset=train_dataset,
                processing_class=processing_class,
                eos_token_ids=self.eos_token_ids,
                max_concurrent_rollouts=self.args.max_concurrent_rollouts,
                vllm_server_url=self.args.vllm_server_base_url,
                teacher_server_urls=self.args.teacher_server_urls,
                teacher_top_k=self.args.teacher_top_k,
                teacher_temperature=self.args.teacher_temperature,
                distillation_method=self.args.distillation_method,
                teacher_tokenizers=self.args.teacher_tokenizers,
                teacher_chat_template_kwargs=self.args.teacher_chat_template_kwargs,
                csd_mismatch_weight=self.args.csd_mismatch_weight,
                trust_remote_code=self.args.trust_remote_code,
                max_tokens=self.args.max_completion_length,
                temperature=self.args.temperature,
                top_p=self.args.top_p,
                top_k=self.args.top_k,
                min_p=self.args.min_p,
                repetition_penalty=self.args.repetition_penalty,
                vllm_server_timeout=self.args.vllm_server_timeout,
                chat_template_kwargs=self.args.chat_template_kwargs,
                log_completions=self.args.log_completions,
                log_completions_steps=self.args.log_completions_steps,
                num_completions_to_print=self.args.num_completions_to_print,
            )
            self.rollout_queue = self.rollout_worker.rollout_buffer
        else:
            self.rollout_queue = None
            self.rollout_worker = None
            self.weight_transfer = None

        # Add callbacks. Cold weight sync + worker start on train begin, then periodic weight syncs.
        self.add_callback(_OptimizerTimeCallback(self))
        self.add_callback(_TrainBeginCallback(self))
        self.add_callback(StepIntervalCallback(self._sync_weight, self.args.weight_sync_steps))
        self.add_callback(_StepMetricsCallback(self))
        if self._epoch_stop_prompts is not None:
            self.add_callback(_EpochStopCallback(self, self._epoch_stop_prompts))

    def _init_lora_sync(self, model: "PeftModel") -> bool:
        """Probe the server and decide the sync mode. Main process only; the decision itself is [`select_adapter_sync`]."""
        self.vllm_client.wait_for_server_ready()
        lora_sync = select_adapter_sync(self.vllm_client.get_server_info(), model, self.args)
        if lora_sync:
            logger.info(
                f"Adapter-only vLLM sync enabled: syncs publish the '{self._adapter_name}' adapter as "
                f"'{self._lora_name}-v{{N}}' from {self._lora_dir}, which the vLLM server must be able to read."
            )
        return lora_sync

    def get_train_dataloader(self) -> DataLoader:
        num_processes = self.accelerator.num_processes
        if self.accelerator.is_main_process:
            dataset = RolloutQueueDataset(
                rollout_queue=self.rollout_queue,
                model_version_fn=lambda: self.model_version,
                check_health_fn=self.rollout_worker.check_health,
                stale_after_s=self.args.rollout_worker_timeout,
                metrics=self._metrics["train"],
                token_allowance=self.rollout_worker.token_allowance,
                max_staleness=self.args.max_staleness,
                report_to=self.args.report_to,
            )
            # Kept so `_log_step_metrics` can flush the queue wait at the optimizer-step boundary, which is the only
            # place that knows a step's worth of waiting is over.
            self._rollout_dataset = dataset
            # Default the token budget to the student vLLM server's max_model_len, so no rollout sample can exceed
            # it. Wait for the server like weight sync does, so a still-loading vLLM doesn't fail training here.
            if self.args.token_budget is None:
                self.vllm_client.wait_for_server_ready()
                self.args.token_budget = self.vllm_client.get_max_model_len()
                logger.info(f"token_budget unset; defaulting to vLLM max_model_len={self.args.token_budget}")
            self._rollout_dataset.lookahead_tokens = (
                max(self.args.max_staleness - 1, 1)
                * self.args.gradient_accumulation_steps
                * num_processes
                * self.args.token_budget
            )
            self.rollout_worker.token_allowance.value = self._rollout_dataset.lookahead_tokens
            dataset = TokenBudgetBatcher(dataset, num_processes, self.args.token_budget, self._metrics["train"])
        else:
            dataset = _EmptyIterableDataset()

        return self.accelerator.prepare(
            DataLoader(
                dataset,
                batch_size=1,
                collate_fn=DataCollatorForRollout(
                    self.processing_class.pad_token_id,
                    num_processes,
                    self._teacher_id_to_idx if len(self._teacher_ids) > 1 else None,
                    metrics=self._metrics["train"],
                    # `or 0` because only rank 0 fills an unset budget from the vLLM server above; the other ranks
                    # construct the collator (and never use it) while `token_budget` is still `None`.
                    token_budget=self.args.token_budget or 0,
                ),
                num_workers=0,
            )
        )

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batch_samples, _ = super().get_batch_samples(epoch_iterator, num_batches, device)
        # Each rank sees the global count for each micro-batch. Normalize over the whole accumulation window.
        count_key = "global_n_chunks" if self.args.distillation_method == "csd" else "global_n_tokens"
        num_items_in_batch = sum((batch[count_key][0] for batch in batch_samples), torch.tensor(0.0))
        return batch_samples, num_items_in_batch.to(device)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Route the whole loss (backbone + `lm_head` projection + JSD) through the DDP/FSDP wrapper via
        # `_forward_redirection`, so DDP.forward() fires `prepare_for_backward()` and FSDP keeps the student's
        # sharded parameters (including the `lm_head`) materialized for the projection. Mirrors
        # `DistillationTrainer.compute_loss`.
        unwrapped_model = self.accelerator.unwrap_model(model)
        loss = self._forward_redirection(
            model, unwrapped_model, self._compute_loss, unwrapped_model, inputs, num_items_in_batch
        )
        return (loss, None) if return_outputs else loss

    def _compute_loss(self, unwrapped_model, inputs, num_items_in_batch=None):
        # Padding-free: the collator already packed this rank's samples into a single row (real tokens concatenated,
        # `position_ids` resetting per sequence), then padded the row to the longest rank's length so
        # DataLoaderDispatcher could scatter rectangular rows. Strip that trailing inter-rank padding here.
        mask_bool = inputs["attention_mask"].bool()
        input_ids = inputs["input_ids"][mask_bool].unsqueeze(0)
        completion_mask = inputs["completion_mask"][mask_bool].unsqueeze(0)
        position_ids = inputs["position_ids"][mask_bool].unsqueeze(0)
        teacher_topk_ids = inputs["teacher_topk_ids"][mask_bool].unsqueeze(0)
        teacher_topk_logprobs = inputs["teacher_topk_logprobs"][mask_bool].unsqueeze(0)
        # MOPD (multi-teacher on-policy distillation): present only when multiple teachers are configured (see
        # AsyncDistillationConfig.teacher_server_urls), used below to break jsd/entropy/teacher_entropy down per
        # teacher; absent (None) with a single teacher, where every sample shares one teacher anyway.
        teacher_id_idx = inputs["teacher_id_idx"][mask_bool].unsqueeze(0) if "teacher_id_idx" in inputs else None

        # Next-token shift: position j predicts input_ids[:, j+1], so it is compared against the teacher candidates
        # recorded AT position j+1; teacher_topk_ids[i] holds the candidates for predicting input_ids[i] (it comes
        # from the teacher's `prompt_logprobs`, whose entry i conditions on the tokens before i).
        completion_mask = completion_mask[:, 1:]
        teacher_topk_ids = teacher_topk_ids[:, 1:, :]
        teacher_topk_logprobs = teacher_topk_logprobs[:, 1:, :]
        if teacher_id_idx is not None:
            teacher_id_idx = teacher_id_idx[:, 1:]

        # Memory-efficient path: get the student's backbone hidden states (skip `lm_head`, so this alone never
        # materializes a vocab-sized tensor), then project only the *valid* positions' hidden states through
        # `lm_head` in `_CHUNKED_LM_HEAD_CHUNK_SIZE`-sized chunks (see `_chunked_jsd_loss`), never materializing more
        # than one chunk's `(chunk_size, vocab_size)` logits at a time — mirrors
        # `DistillationTrainer._get_last_hidden_state` + `_chunked_divergence_loss`, adapted to one (student-only)
        # model and a sparse (already off-the-wire) teacher target instead of two locally-projected dense ones.
        # Calling `base_model` directly (instead of `model`) bypasses the mixed-precision autocast that Accelerate
        # attaches to the outer model's `forward` — `_forward_redirection` above preserves DDP/FSDP's own hooks, but
        # not this one, since it also reaches `base_model` around the patched `forward`. Re-applied explicitly here
        # (a no-op if bf16/fp16 aren't enabled) — otherwise FlashAttention (which requires fp16/bf16 inputs) sees
        # fp32 hidden states and errors. Under PEFT, `base_model` is the `LoraModel` tuner, whose forward runs the full
        # causal LM, so the backbone is reached through `get_base_model()`; its layers carry the adapters in place.
        causal_lm = unwrapped_model.get_base_model() if is_peft_model(unwrapped_model) else unwrapped_model
        # Pre-5.0 transformers VLMs set `base_model_prefix = ""` so `base_model is self` (re-runs `lm_head`).
        # Fall back to `.model` there.
        if self._is_vlm and Version(transformers.__version__) < Version("5.0.0"):
            backbone = causal_lm.model
        else:
            backbone = causal_lm.base_model
        forward_start = time.time()
        # Sequence boundaries of this packed row (each sample starts at position 0). Passing them explicitly avoids
        # per-layer D2H syncs in FlashAttention and prevents cross-sample leaks in models that don't forward
        # `position_ids` to attention (e.g., GraniteMoeHybrid) or in patched recurrent/conv layers.
        seq_starts = (position_ids[0] == 0).nonzero().flatten()
        cu_seq_lens = torch.cat([seq_starts, torch.tensor([position_ids.shape[1]], device=position_ids.device)]).to(
            torch.int32
        )
        seq_lengths = cu_seq_lens.diff()
        max_length = int(seq_lengths.max())
        pack_kwargs: dict[str, Any] = {
            "cu_seq_lens_q": cu_seq_lens,
            "cu_seq_lens_k": cu_seq_lens,
            "max_length_q": max_length,
            "max_length_k": max_length,
        }
        if self._uses_tree_ops:
            n_segments = seq_lengths.numel()
            pack_kwargs.update(
                tree_cu_seqlens_q=cu_seq_lens,
                tree_segment_parents=torch.full((n_segments,), -1, dtype=torch.int32, device=position_ids.device),
                tree_segment_depths=torch.zeros(n_segments, dtype=torch.int32, device=position_ids.device),
                tree_level_sizes=[n_segments],
                tree_n_chunks=int(((seq_lengths + 63) // 64).sum()),
            )
        # MoE models: request router logits so the load-balancing loss can be computed below
        router_kwargs = {"output_router_logits": True} if self.aux_loss_enabled else {}
        with self.accelerator.autocast():
            backbone_outputs = backbone(
                input_ids=input_ids, position_ids=position_ids, use_cache=False, **pack_kwargs, **router_kwargs
            )
        hidden_states = backbone_outputs.last_hidden_state
        self._last_forward_time_s = time.time() - forward_start
        hidden_states = hidden_states[:, :-1, :][0]  # (seq_len - 1, H), drop the unused last-position prediction

        lm_head = unwrapped_model.get_output_embeddings()
        lm_head_weight = lm_head.weight
        lm_head_bias = lm_head.bias
        # Under FSDP2, lm_head.weight is a DTensor (Shard(0) or Replicate). Gathering it once here (instead of once
        # per chunk) means only one all-gather happens, in `full_tensor()`'s own backward, not one per chunk.
        if isinstance(lm_head_weight, DTensor):
            lm_head_weight = lm_head_weight.full_tensor()
            if lm_head_bias is not None:
                lm_head_bias = lm_head_bias.full_tensor()
        # Supports Cohere2 models (mirrors `add_fused_lm_head`'s own handling).
        # On VLMs the logit post-processing lives on `text_config`, so read it through `get_text_config()`.
        config = unwrapped_model.config.get_text_config()
        # `logit_scale` is None on models that don't scale (e.g., MPT); read that as unscaled (1.0). A real 0.0 is kept
        # as-is and applied faithfully. Muse Glimmer applies the same pre-softcap multiplier under the name
        # `output_multiplier`.
        logit_scale = getattr(config, "logit_scale", None)
        if logit_scale is None:
            logit_scale = getattr(config, "output_multiplier", None)
        # Falcon-H1 multiplies the logits by `lm_head_multiplier`. Granite and MiniCPM3 divide them by
        # `logits_scaling`, while HyperCLOVA X multiplies them by it.
        if logit_scale is None:
            logit_scale = getattr(config, "lm_head_multiplier", None)
        if logit_scale is None and getattr(config, "logits_scaling", None) is not None:
            logits_scaling = config.logits_scaling
            logit_scale = logits_scaling if config.model_type == "hyperclovax" else 1 / logits_scaling
        # Inkling divides the hidden states by `logits_mup_width_multiplier` before the LM head (#8675)
        if logit_scale is None and getattr(config, "logits_mup_width_multiplier", None) is not None:
            logit_scale = 1 / config.logits_mup_width_multiplier
        logit_scale = 1.0 if logit_scale is None else logit_scale
        final_logit_softcapping = getattr(config, "final_logit_softcapping", None)
        # Inkling scores only the first `unpadded_vocab_size` rows of its padded LM head (#8675)
        vocab_size = getattr(config, "unpadded_vocab_size", None)
        lm_head_weight = lm_head_weight[:vocab_size]
        if lm_head_bias is not None:
            lm_head_bias = lm_head_bias[:vocab_size]

        num_teachers = len(self._teacher_ids)
        if isinstance(self.args.beta, dict):
            betas = [self.args.beta[tid] for tid in self._teacher_ids]
        else:
            betas = [self.args.beta]
        if self.args.distillation_method == "csd":
            csd_prefix_lengths = inputs["csd_prefix_lengths"][mask_bool][1:]
            csd_weights = inputs["csd_weights"][mask_bool][1:]

        # Each completion belongs to one teacher, so selecting its positions preserves whole CSD prefix chains.
        # A shared beta keeps the packed batch together. Normalize once across all teachers below.
        results = []
        local_count = hidden_states.new_zeros((), dtype=torch.float32)
        for idx, beta in enumerate(betas):
            positions = completion_mask[0].bool()
            if len(betas) > 1:
                positions = positions & (teacher_id_idx[0] == idx)
            positions = positions.nonzero(as_tuple=True)[0]
            target_ids = teacher_topk_ids[0][positions]
            teacher_target_logps = teacher_topk_logprobs[0][positions]
            actual_ids = input_ids[0, 1:][positions]
            if self.args.distillation_method == "csd":
                local_count += (csd_weights[positions] > 0).sum()
            else:
                valid_candidate_mask = target_ids != -1
                if beta != 0.0:
                    target_ids, teacher_target_logps, valid_candidate_mask = _narrow_top1_actual_support(
                        target_ids, teacher_target_logps, actual_ids, valid_candidate_mask, beta
                    )
                # Missing teacher scores would produce a synthetic all-tail distribution.
                valid = valid_candidate_mask.any(dim=-1)
                positions = positions[valid]
                target_ids = target_ids[valid]
                teacher_target_logps = teacher_target_logps[valid]
                valid_candidate_mask = valid_candidate_mask[valid]
                local_count += valid.sum()
            hidden_valid = hidden_states[positions]
            if hidden_valid.size(0) == 0:
                continue
            teacher_id_idx_valid = teacher_id_idx[0][positions] if teacher_id_idx is not None else None
            if self.args.distillation_method == "csd":
                result = _chunked_csd_loss(
                    hidden_valid,
                    lm_head_weight,
                    lm_head_bias,
                    logit_scale,
                    final_logit_softcapping,
                    target_ids,
                    teacher_target_logps,
                    actual_ids,
                    csd_prefix_lengths[positions],
                    csd_weights[positions],
                    beta,
                    self.args.teacher_temperature,
                    teacher_id_idx_valid,
                    num_teachers,
                    _CHUNKED_LM_HEAD_CHUNK_SIZE,
                )
            else:
                result = _chunked_jsd_loss(
                    hidden_valid,
                    lm_head_weight,
                    lm_head_bias,
                    logit_scale,
                    final_logit_softcapping,
                    target_ids,
                    teacher_target_logps,
                    valid_candidate_mask,
                    beta,
                    self.args.teacher_temperature,
                    self.args.add_tail_bucket,
                    teacher_id_idx_valid,
                    num_teachers,
                    _CHUNKED_LM_HEAD_CHUNK_SIZE,
                )

            results.append(result)

        if results:
            loss, local_jsd_sum, local_entropy_sum, local_teacher_entropy_sum, local_per_teacher_stats = (
                sum(values) for values in zip(*results, strict=True)
            )
        else:
            # Whole micro-batch has no usable teacher signal. Keep the loss connected to the autograd graph through
            # every trainable parameter (backbone via `hidden_states`, `lm_head` via `lm_head_weight`) so
            # `.backward()` succeeds and DDP/FSDP gradient sync doesn't hang on a "missing" parameter's grad.
            loss = (hidden_states.sum() + lm_head_weight.sum()) * 0.0
            if lm_head_bias is not None:
                loss = loss + lm_head_bias.sum() * 0.0
            local_jsd_sum = local_count.new_zeros(())
            local_entropy_sum = local_count.new_zeros(())
            local_teacher_entropy_sum = local_count.new_zeros(())
            local_per_teacher_stats = local_count.new_zeros(3 * num_teachers)
        # DDP/FSDP averages gradients across processes. A direct call on one micro-batch is its own window.
        if num_items_in_batch is None:
            count_key = "global_n_chunks" if self.args.distillation_method == "csd" else "global_n_tokens"
            num_items_in_batch = inputs[count_key][0]
        normalizer = num_items_in_batch.clamp(min=1.0) / self.accelerator.num_processes
        loss = loss / normalizer

        # The divergence loss above is scaled for gradient accumulation (HF auto-scaling is off here), so scale aux too
        if self.aux_loss_enabled:
            # Mixtral's load-balancing loss is the one every MoE family pulls in through the modular system.
            from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

            router_logits = backbone_outputs.router_logits
            if router_logits:
                if Version(transformers.__version__) < Version("5.0.0"):
                    num_experts_per_tok = causal_lm.num_experts_per_tok
                else:
                    num_experts_per_tok = config.num_experts_per_tok
                # Configs name the expert count `num_experts` or `num_local_experts`, so read it off the router logits
                num_experts = router_logits[0].shape[-1]
                # Padding-free packs all real tokens into a single row, so `attention_mask` is None and every token
                # counts.
                aux_loss = load_balancing_loss_func(router_logits, num_experts, num_experts_per_tok, None)
            else:
                # Some models return no router logits, e.g., granite-4.0-h-350m, which has no experts
                aux_loss = loss.new_zeros(())
            loss = loss + self.router_aux_loss_coef * aux_loss / self.current_gradient_accumulation_steps

        with torch.no_grad():
            stats = torch.stack([local_jsd_sum, local_entropy_sum, local_teacher_entropy_sum, local_count])
            stats = self.accelerator.reduce(stats, reduction="sum")
            global_jsd_sum, global_entropy_sum, global_teacher_entropy_sum, global_count = stats.unbind(0)
            # A micro-batch can have completion tokens but zero usable teacher signal across every rank (see
            # the token mask above), making `global_count` 0; NaN then marks the window as having no measurement
            # rather than reporting a divergence of zero, and `log` drops it before reducing.
            if global_count > 0:
                self._metrics["train"]["jsd"].append((global_jsd_sum / global_count).item())
                self._metrics["train"]["entropy"].append((global_entropy_sum / global_count).item())
                self._metrics["train"]["teacher_entropy"].append((global_teacher_entropy_sum / global_count).item())
            else:
                self._metrics["train"]["jsd"].append(float("nan"))
                self._metrics["train"]["entropy"].append(float("nan"))
                self._metrics["train"]["teacher_entropy"].append(float("nan"))

            # MOPD (multi-teacher on-policy distillation): break jsd/teacher_entropy down per teacher, since the
            # blended versions above conflate teachers that can behave very differently (e.g., a "math" and a "code"
            # teacher). Student entropy isn't broken down here: it's a property of the student's own policy, not of
            # which teacher scored the sample, so the blended `entropy` metric already covers it. Named
            # `teacher/{teacher_id}/jsd` (not `jsd/{teacher_id}`) so it doesn't collide with the flat `jsd` metric
            # above in dashboards that treat `/` as a grouping separator (e.g., wandb/trackio), and so the teacher id,
            # which the user chooses, isn't the last segment that `_reduce_metric` reads.
            # `teacher_id_idx` is either present on every rank or absent on every rank (it depends only on
            # `self.args.teacher_server_urls`, identical config on all ranks), so every rank takes this branch
            # together or skips it together — required for `accelerator.reduce` below to stay in sync across ranks.
            if teacher_id_idx is not None:
                per_teacher_stats = self.accelerator.reduce(local_per_teacher_stats, reduction="sum")
                if self.args.distillation_method == "csd":
                    token_counts = torch.stack(
                        [((teacher_id_idx == i) & completion_mask.bool()).sum() for i in range(num_teachers)]
                    )
                    token_counts = self.accelerator.reduce(token_counts, reduction="sum")
                for i, teacher_id in enumerate(self._teacher_ids):
                    t_count, t_jsd_sum, t_teacher_entropy_sum = per_teacher_stats[3 * i : 3 * i + 3]
                    # Logged as a `(numerator, denominator)` rate so the window reduces to the true share of tokens
                    # each teacher scored, rather than a mean of per-step shares that micro-batches of unequal size
                    # would skew. A teacher that scored nothing this step gets a real 0 share, not the NaN the
                    # averages below use, since zero tokens is itself the answer here.
                    if self.args.distillation_method == "csd":
                        self._metrics["train"][f"teacher/{teacher_id}/chunk_frac"].append(
                            (t_count.item(), global_count.item())
                        )
                        self._metrics["train"][f"teacher/{teacher_id}/token_frac"].append(
                            (token_counts[i].item(), inputs["global_n_tokens"][0].item())
                        )
                    else:
                        self._metrics["train"][f"teacher/{teacher_id}/token_frac"].append(
                            (t_count.item(), global_count.item())
                        )
                    if t_count > 0:
                        self._metrics["train"][f"teacher/{teacher_id}/jsd"].append((t_jsd_sum / t_count).item())
                        self._metrics["train"][f"teacher/{teacher_id}/entropy"].append(
                            (t_teacher_entropy_sum / t_count).item()
                        )
                    else:
                        self._metrics["train"][f"teacher/{teacher_id}/jsd"].append(float("nan"))
                        self._metrics["train"][f"teacher/{teacher_id}/entropy"].append(float("nan"))

            if self.aux_loss_enabled:
                gathered_aux = self.accelerator.reduce(aux_loss.detach().to(torch.float32), reduction="sum")
                self._metrics["train"]["aux_loss"].append((gathered_aux / self.accelerator.num_processes).item())

        # Per-step accounting, accumulated across the micro-batches of one optimizer step and flushed in
        # `_log_step_metrics`. The counts are batch-wide (the collator broadcasts one value per rank), so they are read
        # off rank-local inputs without a collective. Sample and packing metrics are NOT gathered here — rank 0 already
        # logged them in the collator.
        n_forward_tokens = float(inputs["global_n_forward_tokens"][0])
        mean_seq_len = float(inputs["mean_seq_len"][0])
        self._step_forward_tokens += n_forward_tokens
        self._step_trained_tokens += float(inputs["global_n_tokens"][0])
        self._step_seq_len_weighted += mean_seq_len * n_forward_tokens
        self._step_samples += n_forward_tokens / mean_seq_len
        self._step_forward_s += self._last_forward_time_s
        return loss

    def training_step(self, model, inputs, num_items_in_batch):
        time_before = time.perf_counter()
        output = super().training_step(model, inputs, num_items_in_batch)
        if self.accelerator.is_main_process:
            self._trained_prompts.update(inputs["global_prompt_ids"][0].tolist())
        self._step_microbatches += 1
        self._current_train_step_time += time.perf_counter() - time_before
        return output

    def _log_step_metrics(self) -> None:
        """Flush one optimizer step's worth of accounting: the time budget, what the batch held, and throughput.

        Called from `on_step_end`, i.e., after `optimizer.step()`, so `perf/optimizer_s` covers this step.
        """
        time_after = time.perf_counter()
        metrics = self._metrics["train"]
        fwd_bwd_s = self._current_train_step_time
        # The first step has no predecessor, so there is nothing to measure between yet.
        step_s = time_after - self._last_step_end_time if self._last_step_end_time is not None else None

        metrics["perf/fwd_bwd_s"].append(fwd_bwd_s)
        metrics["perf/fwd_s"].append(self._step_forward_s)
        metrics["perf/optimizer_s"].append(self._step_optimizer_s)
        metrics["batch/microbatches_per_step"].append(float(self._step_microbatches))
        metrics["batch/forwarded_tokens_per_step"].append(self._step_forward_tokens)
        metrics["batch/trained_tokens_per_step"].append(self._step_trained_tokens)
        metrics["batch/samples_per_step"].append(self._step_samples)
        if step_s is not None:
            metrics["perf/step_s"].append(step_s)
        self.state.num_input_tokens_seen += int(self._step_forward_tokens)
        metrics["num_tokens"] = [self.state.num_input_tokens_seen]

        if self.accelerator.is_main_process:
            metrics["perf/rollout_wait_s"].append(self._rollout_dataset.wait_s)
            self._rollout_dataset.wait_s = 0.0
            if self._rollout_dataset.step_tokens:
                self._rollout_dataset.lookahead_tokens = (
                    max(self.args.max_staleness - 1, 1) * self._rollout_dataset.step_tokens
                )
                self._rollout_dataset.token_allowance.value = (
                    self._rollout_dataset.consumed_tokens + self._rollout_dataset.lookahead_tokens
                )
            self._rollout_dataset.step_tokens = 0

        # Throughput and MFU are reported on TWO bases, because for async distillation one number cannot answer both
        # questions.
        ## `fwd_bwd_` divides by `perf/fwd_bwd_s`: the compute alone.
        ## `wall_clock_` divides by `perf/step_s`: the whole step, rollout waits included  and says what fraction of the allocation actually became training.
        if self._step_forward_tokens > 0:
            mean_seq_len = self._step_seq_len_weighted / self._step_forward_tokens
            flops_per_token = compute_flops_per_token(self.model, int(mean_seq_len))
            world_size = self.accelerator.num_processes
            metrics["perf/fwd_bwd_forwarded_tokens_per_s"].append((self._step_forward_tokens, fwd_bwd_s))
            if self._peak_flops_per_device is not None and flops_per_token is not None:
                metrics["perf/fwd_bwd_mfu"].append(
                    compute_mfu(
                        flops_per_token, self._step_forward_tokens / fwd_bwd_s, world_size, self._peak_flops_per_device
                    )
                )
            if step_s is not None:
                metrics["perf/wall_clock_forwarded_tokens_per_s"].append((self._step_forward_tokens, step_s))
                metrics["perf/wall_clock_trained_tokens_per_s"].append((self._step_trained_tokens, step_s))
                if self._peak_flops_per_device is not None and flops_per_token is not None:
                    metrics["perf/wall_clock_mfu"].append(
                        compute_mfu(
                            flops_per_token,
                            self._step_forward_tokens / step_s,
                            world_size,
                            self._peak_flops_per_device,
                        )
                    )

        self._last_step_end_time = time_after
        self._current_train_step_time = 0.0
        self._step_forward_s = 0.0
        self._step_optimizer_s = 0.0
        self._step_microbatches = 0
        self._step_forward_tokens = 0.0
        self._step_trained_tokens = 0.0
        self._step_seq_len_weighted = 0.0
        self._step_samples = 0.0

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        if self.accelerator.is_main_process and self.rollout_worker:
            while True:
                try:
                    for key, value in self.rollout_worker.metrics_queue.get_nowait().items():
                        # The worker only generates training rollouts, so its metrics always go to the train metrics
                        self._metrics["train"][key].append(value)
                except queue.Empty:
                    break

        metrics = {}
        for key, val in self._metrics[mode].items():
            valid = [v for v in val if isinstance(v, tuple) or not math.isnan(v)]
            metrics[key] = _reduce_metric(key, valid) if valid else None

        # This method can be called both in training and evaluation. When called from `Trainer.evaluate`, the keys in
        # `logs` start with its `metric_key_prefix` ("eval", or "eval_<name>" for each dataset of a dict `eval_dataset`):
        # read it from "<metric_key_prefix>_runtime", the shortest key ending in "_runtime", and add it to `metrics`.
        if mode == "eval":
            prefix = min(
                (key.removesuffix("_runtime") for key in logs if key.endswith("_runtime")), key=len, default="eval"
            )
            metrics = {f"{prefix}_{key}": val for key, val in metrics.items()}

        logs.update(metrics)
        super().log(logs, start_time)
        self._metrics[mode].clear()

    def _streaming_iter(self):
        # Iterate parameters one at a time. For FSDP2 (DTensor), full_tensor() all-gathers just this parameter across
        # FSDP ranks, then frees it once the generator advances — avoiding materializing the full model in memory.
        device = self.accelerator.device
        model = self.accelerator.unwrap_model(self.model)
        lora_layers = {}
        if is_peft_model(model):
            # The weight each LoRA layer adapts, which vLLM receives with the adapters merged in
            lora_layers = {
                module.get_param() if isinstance(module, ParamWrapper) else module.get_base_layer().weight: module
                for module in model.modules()
                if isinstance(module, LoraLayer)
            }
        base_model = model.get_base_model() if is_peft_model(model) else model
        for name, param in _iter_vllm_named_params(model):
            if param in lora_layers:
                # A model sharded at load time has DTensor base weights next to plain LoRA weights, so the delta
                # is treated as replicated. No-op without DTensors.
                with implicit_replication():
                    param = _merge_lora(lora_layers[param], param)
            # With `fsdp_offload_params`, the local shard lives on CPU; the all-gather needs it on device.
            if param.is_cpu:
                param = param.to(device)
            full = param.full_tensor() if isinstance(param, DTensor) else param.detach()
            yield from _revert_weight_conversion(base_model, name, full)

    def _sync_weight(self):
        """Publish the current policy to vLLM, then bump the version the rollout worker requests.

        Dispatches to the sync mode picked at init, logging `perf/weight_sync_*` for both here so they stay comparable.
        """
        t0 = time.time()
        if self._lora_sync:
            t_pause, t_barrier, t_transfer = self._sync_weight_lora(t0)
        else:
            t_pause, t_barrier, t_transfer = self._sync_weight_merged(t0)
        weight_sync_s = time.time() - t0
        # Total time and its three phases
        self._metrics["train"]["perf/weight_sync_s"].append(weight_sync_s)
        self._metrics["train"]["perf/weight_sync_pause_s"].append(t_pause - t0)
        self._metrics["train"]["perf/weight_sync_barrier_s"].append(t_barrier - t_pause)
        self._metrics["train"]["perf/weight_sync_transfer_s"].append(t_transfer - t_barrier)
        logger.info(f"Weight sync: done. Total {weight_sync_s:.1f}s")

    def _sync_weight_merged(self, t0: float) -> tuple[float, float, float]:
        """Stream every parameter to vLLM over NCCL, with the adapter, if any, merged into the base weights.

        Args:
            t0 (`float`):
                When the sync started, for the phase log lines.

        Returns:
            `tuple[float, float, float]`:
                The pause, barrier and transfer phase marks, which [`_sync_weight`] turns into metrics.
        """
        logger.info("Weight sync: pausing vLLM...")
        if self.accelerator.is_main_process:
            self.weight_transfer.pause()
            self.model_version += 1
            if self.rollout_worker:
                self.rollout_worker.update_model_version(self.model_version)
        t_pause = time.time()
        logger.info(f"Weight sync: pause took {t_pause - t0:.1f}s, waiting for all ranks...")

        self.accelerator.wait_for_everyone()
        t_barrier = time.time()

        logger.info(f"Weight sync: transferring weights... (barrier took {t_barrier - t_pause:.1f}s)")
        if self.accelerator.is_main_process:
            self.weight_transfer.send_weights(self._streaming_iter())
        else:
            # Non-rank-0 processes must still participate in full_tensor() collectives for FSDP2.
            for _ in self._streaming_iter():
                pass
        t_transfer = time.time()

        self.accelerator.wait_for_everyone()

        logger.info(f"Weight sync: resuming vLLM... (transfer took {t_transfer - t_barrier:.1f}s)")
        if self.accelerator.is_main_process:
            self.weight_transfer.resume()
        return t_pause, t_barrier, t_transfer

    def _sync_weight_lora(self, t0: float) -> tuple[float, float, float]:
        """Publish the trained adapter to vLLM under a fresh versioned name, moving no base weight.

        Each sync publishes `{lora_name}-v{N}` instead of overwriting the previous adapter in place, because
        `load_inplace=True` makes the server re-read the adapter from disk on every request
        (https://github.com/vllm-project/vllm/pull/41482) and vLLM keys its prefix cache on the adapter name alone
        (https://github.com/vllm-project/vllm/issues/42125), so an in-place swap would serve the previous policy's KV
        blocks. A new name is a fresh cache namespace, so no `reset_prefix_cache()` is needed.

        Args:
            t0 (`float`):
                When the sync started, for the phase log lines.

        Returns:
            `tuple[float, float, float]`:
                The pause, barrier and transfer phase marks, which [`_sync_weight`] turns into metrics.
        """
        version = self.model_version + 1
        adapter_dir = os.path.join(self._lora_dir, f"{self._lora_name}-v{version}")
        # Under DDP `self.model` is the wrapper, which does not expose `save_pretrained`.
        model = self.accelerator.unwrap_model(self.model)

        logger.info("Weight sync: pausing vLLM...")
        if self.accelerator.is_main_process:
            self.vllm_client.pause()
        t_pause = time.time()
        logger.info(f"Weight sync: pause took {t_pause - t0:.1f}s, waiting for all ranks...")

        self.accelerator.wait_for_everyone()
        t_barrier = time.time()

        logger.info(f"Weight sync: transferring adapter... (barrier took {t_barrier - t_pause:.1f}s)")
        # Every rank calls this, not just rank 0: materializing a sharded adapter parameter is a collective, even
        # though only the main process writes the files.
        save_lora_adapter(model, self.accelerator, self._adapter_name, adapter_dir)
        t_transfer = time.time()

        self.accelerator.wait_for_everyone()

        logger.info(f"Weight sync: resuming vLLM... (transfer took {t_transfer - t_barrier:.1f}s)")
        if self.accelerator.is_main_process:
            # The adapter has to exist on the server BEFORE the version moves below: the rollout worker derives the
            # adapter it requests from `model_version`, so bumping first would name one that is not loaded yet.
            self.vllm_client.load_lora_adapter(f"{self._lora_name}-v{version}", adapter_dir)
            self.vllm_client.resume()
            # Move new requests to the new adapter before retiring any: at `max_staleness=0` the version that falls
            # out of the window is the one the rollout worker names until it is told about the new one.
            self.model_version = version
            if self.rollout_worker:
                self.rollout_worker.update_model_version(self.model_version)
            stale_version = version - (self.args.max_staleness + 1)
            if stale_version > 0:
                self.vllm_client.unload_lora_adapter(f"{self._lora_name}-v{stale_version}")
            # The files outlive the unload by one sync: vLLM resolves `lora_path` lazily inside the engine, where
            # a missing directory is not a 404 but a fatal `HFValidationError`.
            if stale_version > 1:
                stale_dir = f"{self._lora_name}-v{stale_version - 1}"
                shutil.rmtree(os.path.join(self._lora_dir, stale_dir), ignore_errors=True)
        return t_pause, t_barrier, t_transfer

    def _save(self, output_dir=None, state_dict=None):
        if not self.is_fsdp_enabled or self.accelerator.mixed_precision not in ("bf16", "fp16"):
            return super()._save(output_dir, state_dict)
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[self.compute_dtype]
        for name, tensor in state_dict.items():
            if tensor.is_floating_point():
                state_dict[name] = tensor.to(dtype)
        super()._save(output_dir, state_dict)
        model = self.accelerator.unwrap_model(self.model)
        if not is_peft_model(model):
            config = copy.deepcopy(model.config)
            config.dtype = self.compute_dtype
            config.save_pretrained(output_dir)

    def _save_checkpoint(self, model, trial):
        if self.accelerator.is_main_process:
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
            checkpoint_dir = os.path.join(self._get_output_dir(trial=trial), checkpoint_folder)
            os.makedirs(checkpoint_dir, exist_ok=True)
            trained = self._trained_prompts
            first_untrained = next(p for p in itertools.count() if p not in trained)
            prompt_index = self.rollout_worker._loop_kwargs["dataset_start_index"] + first_untrained
            trained_prompts = sorted(p - first_untrained for p in trained if p > first_untrained)
            # `model_version` rides along so adapter names keep counting across a resume: restarting at v1 would
            # republish a different adapter under a name a still-running server already holds.
            rollout_state = {
                "prompt_index": prompt_index,
                "trained_prompts": trained_prompts,
                "model_version": self.model_version,
            }
            with open(os.path.join(checkpoint_dir, "rollout_state.json"), "w", encoding="utf-8") as f:
                json.dump(rollout_state, f)
        super()._save_checkpoint(model, trial)

    def _inner_training_loop(self, *args, **kwargs):
        # When resuming, pass the saved prompt position to the worker before _TrainBeginCallback fires.
        # Skipped for IterableDataset since len() isn't available on streaming datasets.
        # Always reset first so a stale value from a prior train() call is never carried over. The trained ids are
        # cleared too: the worker's `prompt_id` restarts at 0, so leftovers from an earlier run would collide with this
        # one's.
        self._trained_prompts.clear()
        if self.accelerator.is_main_process:
            self.rollout_worker._loop_kwargs["dataset_start_index"] = 0
            self.rollout_worker._loop_kwargs["trained_prompts"] = []
            self._prompts_before_resume = 0
            resume_from_checkpoint = kwargs.get("resume_from_checkpoint")
            if resume_from_checkpoint is not None:
                rollout_state_file = os.path.join(resume_from_checkpoint, "rollout_state.json")
                # IterableDataset is skipped deliberately: streaming datasets have no len() and can't be repositioned.
                if not os.path.isfile(rollout_state_file):
                    logger.warning(
                        "`rollout_state.json` not found in the checkpoint; "
                        "the rollout worker will restart from prompt 0."
                    )
                elif not isinstance(self.train_dataset, Dataset):
                    logger.warning(
                        "Resuming with an `IterableDataset`; the rollout worker will restart from prompt 0."
                    )
                else:
                    with open(rollout_state_file, encoding="utf-8") as f:
                        rollout_state = json.load(f)
                    self.rollout_worker._loop_kwargs["dataset_start_index"] = rollout_state["prompt_index"]
                    self.rollout_worker._loop_kwargs["trained_prompts"] = rollout_state.get("trained_prompts", [])
                    self._trained_prompts.update(rollout_state.get("trained_prompts", []))
                    self._prompts_before_resume = rollout_state["prompt_index"]
                    # Older checkpoints predate this field; resuming from one restarts numbering at v1, which is
                    # only safe against a freshly started server.
                    self.model_version = rollout_state.get("model_version", 0)
                    self.rollout_worker.update_model_version(self.model_version)
        try:
            return super()._inner_training_loop(*args, **kwargs)
        finally:
            if self.accelerator.is_main_process:
                if self.rollout_worker:
                    self.rollout_worker.stop()
                if self.weight_transfer:
                    self.weight_transfer.destroy()
