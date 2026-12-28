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

# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Common-support targets for HTTP teacher-forced distillation.

Adapted from NVIDIA-NeMo/RL PR #4680 at 83248b478, specifically `tools/csd/build_subtoks_table.py` and
`nemo_rl/algorithms/loss/csd.py`. TRL builds the tables once per tokenizer pair in the CPU rollout worker.
"""

import copy
import math
from collections import defaultdict

import numpy as np
import torch
from tokenizers.decoders import ByteLevel
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.pre_tokenizers import Sequence
from transformers import PreTrainedTokenizerFast

from ...chat_template_utils import get_chat_template_end_of_turn_token_id


def _expm1_minus_x(x):
    # Removing the linear term makes the divergence and its gradient vanish at
    # equality. The series also avoids cancellation in expm1(x) - x near zero.
    return torch.where(
        x.abs() < 1e-4,
        x.square() * (0.5 + x / 6 + x.square() / 24),
        x.expm1() - x,
    )


def csd_divergence(student_logps, teacher_logps, mask, beta):
    """Per-chunk divergence resistant to softmax cancellation.

    Implements the paired log-ratio idea from Barron et al. (https://jonbarron.info/softmaxfix/#sec:bug2) on CSD events
    plus REST. Normalized KL is evaluated as an f-divergence with its linear term removed, so equal event distributions
    have exactly zero loss and gradient. Only the small event support uses fp64; vocabulary projections remain fp32.
    This cannot recover precision already lost in the HTTP teacher's log-probabilities.

    Args:
        student_logps (`torch.Tensor`):
            Student event log-probabilities, without REST, of shape `(chunks, support)`.
        teacher_logps (`torch.Tensor`):
            Detached teacher log-probabilities of the corresponding events.
        mask (`torch.Tensor`):
            Boolean mask of real events; padding contributes neither mass nor gradient.
        beta (`float`):
            Forward KL at `0`, reverse KL at `1`, otherwise generalized JSD.

    Returns:
        `tuple` of per-chunk divergence and detached teacher entropy over events plus REST.
    """
    s = student_logps.double().masked_fill(~mask, -torch.inf)
    t = teacher_logps.detach().double().masked_fill(~mask, -torch.inf)
    # Avoid subtracting a rounded support mass from one. A tiny fp64 floor
    # covers rounding at complete support, rather than imposing a 1e-7 tail.
    s_rest = torch.log(-torch.expm1(torch.logsumexp(s, -1, keepdim=True).clamp(max=-torch.finfo(s.dtype).eps)))
    t_rest = torch.log(-torch.expm1(torch.logsumexp(t, -1, keepdim=True).clamp(max=-torch.finfo(t.dtype).eps)))
    valid = torch.cat([mask, torch.ones_like(mask[:, :1])], -1)
    s = torch.cat([s, s_rest], -1).masked_fill(~valid, 0.0)
    t = torch.cat([t, t_rest], -1).masked_fill(~valid, 0.0)
    q = torch.where(valid, s.exp(), 0.0)
    p = torch.where(valid, t.exp(), 0.0)
    delta = t - s
    if beta == 0:
        # KL(p || q) = sum p * (expm1(log(q/p)) - log(q/p)).
        terms = torch.where(delta.abs() < 1, p * _expm1_minus_x((-delta).clamp(-1, 1)), p * delta + q - p)
    elif beta == 1:
        terms = torch.where(delta.abs() < 1, q * _expm1_minus_x(delta.clamp(-1, 1)), -q * delta + p - q)
    else:
        # log(m/q) and log(m/p) from paired ratios, avoiding subtraction of
        # independently rounded probabilities or mixture log-probabilities.
        log_m_q = torch.where(
            delta.abs() < 1,
            torch.log1p(beta * delta.clamp(-1, 1).expm1()),
            torch.logaddexp(torch.full_like(delta, math.log1p(-beta)), delta + math.log(beta)),
        )
        log_m_p = torch.where(
            delta.abs() < 1,
            torch.log1p((1 - beta) * (-delta).clamp(-1, 1).expm1()),
            torch.logaddexp(torch.full_like(delta, math.log(beta)), -delta + math.log1p(-beta)),
        )
        mixture = (1 - beta) * q + beta * p
        kl_q = torch.where(log_m_q.abs() < 1, q * _expm1_minus_x(log_m_q.clamp(-1, 1)), -q * log_m_q + mixture - q)
        kl_p = torch.where(log_m_p.abs() < 1, p * _expm1_minus_x(log_m_p.clamp(-1, 1)), -p * log_m_p + mixture - p)
        terms = (1 - beta) * kl_q + beta * kl_p
    loss = terms.masked_fill(~valid, 0.0).sum(-1).to(student_logps.dtype)
    entropy = -(p * t).masked_fill(~valid, 0.0).sum(-1).to(student_logps.dtype)
    return loss, entropy


def special_roles(tokenizer: PreTrainedTokenizerFast) -> dict[str, int | None]:
    """Return semantic roles independently of their token spellings."""
    return {
        "bos": tokenizer.bos_token_id,
        "eos": tokenizer.eos_token_id,
        "pad": tokenizer.pad_token_id,
        "unk": tokenizer.unk_token_id,
        "sep": tokenizer.sep_token_id,
        "cls": tokenizer.cls_token_id,
        "mask": tokenizer.mask_token_id,
    }


def hard_special_ids(tokenizer: PreTrainedTokenizerFast) -> set[int]:
    """Include hard added specials without excluding ordinary added tokens."""
    return set(tokenizer.all_special_ids) | {
        token_id for token_id, token in tokenizer.added_tokens_decoder.items() if token.special
    }


def require_supported_tokenizer(tokenizer: PreTrainedTokenizerFast, *, label: str) -> None:
    """Reject decoders whose single-token text can change with context.

    Metaspace and WordPiece decoders can add or remove whitespace or word markers depending on token position. Isolated
    decoding cannot establish the complete events needed by a static table for those tokenizers.
    """
    backend = tokenizer.backend_tokenizer
    if not isinstance(backend.model, BPE) or not isinstance(backend.decoder, ByteLevel):
        raise ValueError(
            f"{label}: CSD table preparation and validation require a fast "
            "tokenizer with a BPE model and ByteLevel decoder. Other decoder "
            "families, including Metaspace and WordPiece, are unsupported "
            "because isolated token decoding can change events with context."
        )


def role_mapping(source: PreTrainedTokenizerFast, destination: PreTrainedTokenizerFast) -> dict[int, int]:
    """Map unambiguous shared special roles; never resolve aliases by order."""
    destination_roles = special_roles(destination)
    candidates: dict[int, set[int]] = {}
    for role, source_id in special_roles(source).items():
        destination_id = destination_roles[role]
        if source_id is not None and destination_id is not None:
            candidates.setdefault(source_id, set()).add(destination_id)
    unique = {source_id: next(iter(targets)) for source_id, targets in candidates.items() if len(targets) == 1}
    # Two source tokens can also claim one destination token, e.g., one that is both BOS and EOS. Map neither.
    claimed = list(unique.values())
    return {source_id: target for source_id, target in unique.items() if claimed.count(target) == 1}


def special_match_is_valid(
    source: PreTrainedTokenizerFast,
    destination: PreTrainedTokenizerFast,
    *,
    source_id: int,
    destination_id: int,
) -> bool:
    """Permit identical hard-special spellings only when roles do not conflict."""
    source_roles = {k for k, v in special_roles(source).items() if v == source_id}
    destination_roles = {k for k, v in special_roles(destination).items() if v == destination_id}
    return not (
        source_roles and destination_roles and source_roles.isdisjoint(destination_roles)
    ) and source.convert_ids_to_tokens(source_id) == destination.convert_ids_to_tokens(destination_id)


def _token_chains(source: PreTrainedTokenizerFast, destination: PreTrainedTokenizerFast):
    """Yield the destination token chain for each source ID, or an empty tuple for an unmapped event."""
    source_specials = hard_special_ids(source)
    destination_specials = hard_special_ids(destination)
    source_added = source.added_tokens_decoder
    destination_added = destination.added_tokens_decoder
    roles = role_mapping(source, destination)
    reserved = set(roles.values())  # a spelling match must not give these a second source token
    destination_vocab = destination.get_vocab()
    destination_bpe = destination.backend_tokenizer.model

    def matches(source_id, destination_ids):
        if not destination_ids:
            return False
        # Compare reversible byte surfaces, including incomplete UTF-8 fragments. Added tokens contain literal text.
        if source_id not in source_added and not any(i in destination_added for i in destination_ids):
            return source.convert_ids_to_tokens(source_id) == "".join(
                destination.convert_ids_to_tokens(destination_ids)
            )
        text = source.decode([source_id], clean_up_tokenization_spaces=False)
        return (
            bool(text)
            and "\ufffd" not in text
            and text == destination.decode(destination_ids, clean_up_tokenization_spaces=False)
        )

    for source_id in range(len(source)):
        surface = source.convert_ids_to_tokens(source_id)
        exact_id = destination_vocab.get(surface)
        destination_ids = []
        if source_id in source_specials:
            if source_id in roles:
                destination_ids = [roles[source_id]]
            elif (
                exact_id is not None
                and exact_id in destination_specials
                and exact_id not in reserved
                and special_match_is_valid(source, destination, source_id=source_id, destination_id=exact_id)
            ):
                destination_ids = [exact_id]
        elif exact_id is not None and exact_id not in destination_specials and matches(source_id, [exact_id]):
            destination_ids = [exact_id]
        else:
            text = source.decode([source_id], clean_up_tokenization_spaces=False)
            candidate = destination.encode(text, add_special_tokens=False)
            if source_id not in source_added and not matches(source_id, candidate):
                # Isolated decoding can replace incomplete bytes. Retry BPE on the reversible surface.
                candidate = [piece.id for piece in destination_bpe.tokenize(surface)]
            if not any(i in destination_specials for i in candidate) and matches(source_id, candidate):
                destination_ids = candidate
        # Match NeMo's maximum subtoken chain length.
        yield tuple(destination_ids) if len(destination_ids) <= 8 else ()


class CSDTargetBuilder:
    """Prepare sparse common-support events without changing generated student token IDs.

    Args:
        student_tokenizer (`PreTrainedTokenizerFast`):
            Tokenizer used by the student generator and trainer.
        teacher_tokenizer (`PreTrainedTokenizerFast`):
            Tokenizer used by the routed teacher server.
        top_k (`int`):
            Maximum event support, including the realized pair and excluding REST.
    """

    def __init__(self, student_tokenizer, teacher_tokenizer, top_k):
        self.student_tokenizer = student_tokenizer
        self.teacher_tokenizer = teacher_tokenizer
        self.top_k = top_k
        require_supported_tokenizer(student_tokenizer, label="student tokenizer")
        require_supported_tokenizer(teacher_tokenizer, label="teacher tokenizer")
        # A completion continues the rendered prompt. Only the prompt may need an automatic leading space.
        self.completion_tokenizer = teacher_tokenizer
        pre = teacher_tokenizer.backend_tokenizer.pre_tokenizer
        for i, step in enumerate(pre if isinstance(pre, Sequence) else [pre]):
            if isinstance(step, ByteLevelPreTokenizer) and step.add_prefix_space:
                self.completion_tokenizer = copy.deepcopy(teacher_tokenizer)
                cloned = self.completion_tokenizer.backend_tokenizer.pre_tokenizer
                byte_level = cloned[i] if isinstance(cloned, Sequence) else cloned
                byte_level.add_prefix_space = False
                break
        self.reverse = list(_token_chains(teacher_tokenizer, student_tokenizer))
        self.common = {}
        self.prefix = defaultdict(list)
        for sid, chain in enumerate(_token_chains(student_tokenizer, teacher_tokenizer)):
            if len(chain) == 1:
                self.common[chain[0]] = sid
            elif chain:
                self.prefix[chain[:-1]].append((sid, chain[-1]))

        # Chat templates can end an assistant turn with a different token from the tokenizer's EOS.
        self.student_end_of_turn_id = self.teacher_end_of_turn_id = None
        if student_tokenizer.chat_template and teacher_tokenizer.chat_template:
            self.student_end_of_turn_id = get_chat_template_end_of_turn_token_id(student_tokenizer)
            self.teacher_end_of_turn_id = get_chat_template_end_of_turn_token_id(teacher_tokenizer)
            if self.student_end_of_turn_id is not None and self.teacher_end_of_turn_id is not None:
                self.common[self.teacher_end_of_turn_id] = self.student_end_of_turn_id

        # ByteLevel's alphabet is reversible even for tokens that contain only
        # part of a UTF-8 character. Added tokens instead contain literal text.
        byte_values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        remaining = [i for i in range(256) if i not in byte_values]
        alphabet = byte_values + remaining
        characters = byte_values + list(range(256, 256 + len(remaining)))
        self.byte_decoder = dict(zip(map(chr, characters), alphabet, strict=True))
        self.student_surfaces = self._surfaces(student_tokenizer)
        self.teacher_surfaces = self._surfaces(teacher_tokenizer)

    def _surfaces(self, tokenizer):
        added = tokenizer.added_tokens_decoder
        return [
            added[i].content.encode("utf-8")
            if i in added
            else bytes(self.byte_decoder[c] for c in tokenizer.convert_ids_to_tokens(i))
            for i in range(len(tokenizer))
        ]

    def prepare_completion(self, student_ids, eos_token_ids):
        """Retokenize the generated content and pair the terminal token separately from the byte alignment."""
        has_stop = bool(student_ids) and student_ids[-1] in eos_token_ids
        content_ids = student_ids[:-1] if has_stop else student_ids
        # Decoding silently drops padded lm_head IDs and could merge text across the gap.
        for i, token_id in enumerate(content_ids):
            if token_id >= len(self.student_surfaces):
                content_ids = content_ids[:i]
                has_stop = False
                break
        content = self.student_tokenizer.decode(
            content_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        teacher_ids = self.completion_tokenizer.encode(content, add_special_tokens=False)
        chunks = self.align(content_ids, teacher_ids)
        # A stop after mismatched content would be scored under a different teacher prefix.
        aligned = (chunks[-1][1], chunks[-1][3]) if chunks else (0, 0)
        if has_stop and aligned == (len(content_ids), len(teacher_ids)):
            stop_id = self.teacher_tokenizer.eos_token_id
            if student_ids[-1] == self.student_end_of_turn_id and self.teacher_end_of_turn_id is not None:
                stop_id = self.teacher_end_of_turn_id
            if stop_id is not None:
                chunks.append((len(content_ids), len(student_ids), len(teacher_ids), len(teacher_ids) + 1))
                teacher_ids.append(stop_id)
        return teacher_ids, chunks

    def align(self, student_ids, teacher_ids):
        """Return half-open token spans covering identical byte strings.

        The inputs contain assistant content only. Terminal special tokens are paired separately by the caller. A byte
        mismatch invalidates that chunk and all later chunks, which would have different conditioning prefixes.
        """
        s_parts = [self.student_surfaces[i] for i in student_ids]
        t_parts = [self.teacher_surfaces[i] for i in teacher_ids]
        s_ends = np.cumsum([len(part) for part in s_parts])
        t_ends = np.cumsum([len(part) for part in t_parts])
        s_start = t_start = s = t = 0
        chunks = []
        while s < len(s_ends) and t < len(t_ends):
            if s_ends[s] < t_ends[t]:
                s += 1
            elif s_ends[s] > t_ends[t]:
                t += 1
            else:
                if b"".join(s_parts[s_start : s + 1]) != b"".join(t_parts[t_start : t + 1]):
                    break
                chunks.append((s_start, s + 1, t_start, t + 1))
                s += 1
                t += 1
                s_start, t_start = s, t
        return chunks

    def build(self, student_ids, teacher_ids, chunks, topk_ids, topk_logprobs, mismatch_weight, *, prompt_length=0):
        """Map teacher rows to student events and fold in observed teacher prefixes.

        Args:
            student_ids (`list[int]`):
                Original student completion token IDs.
            teacher_ids (`list[int]`):
                Teacher completion token IDs for the same content.
            chunks (`list[tuple[int, int, int, int]]`):
                Half-open student and teacher spans, relative to their completions.
            topk_ids (`list[list[int]]`):
                Teacher candidates at each teacher completion label position.
            topk_logprobs (`list[list[float]]`):
                Full-vocabulary-normalized teacher log-probabilities at those positions.
            mismatch_weight (`float`):
                Relative loss weight of a chunk spanning multiple tokens on either side.
            prompt_length (`int`, *optional*, defaults to `0`):
                Number of masked student prompt positions to reserve before the completion.

        Returns:
            `tuple` containing student candidate IDs, teacher event log-probabilities, student prefix lengths, and
            chunk weights, all on the student token axis.
        """
        length = prompt_length + len(student_ids)
        candidates = np.full((length, self.top_k + 1), -1, dtype=np.int64)
        logprobs = np.full(candidates.shape, -np.inf, dtype=np.float32)
        prefix_lengths = np.zeros(length, dtype=np.int64)
        weights = np.zeros(length, dtype=np.float32)
        # A padded teacher head can report IDs outside the tokenizer. Leave unmappable and nonfinite scores out
        # of the explicit support. If the realized score is missing, skip the chunk below.
        rows = [
            {
                tid: lp
                for tid, lp in zip(ids, lps, strict=True)
                if 0 <= tid < len(self.teacher_surfaces) and math.isfinite(lp)
            }
            for ids, lps in zip(topk_ids, topk_logprobs, strict=True)
        ]
        for position, row in enumerate(rows):
            if len(row) <= self.top_k:
                continue
            # Match the reference's K-wide sparse rows: inserting a realized
            # label outside top-k replaces the lowest-ranked alternative
            # before mapping to common events, rather than widening support.
            selected = sorted(row, key=row.__getitem__, reverse=True)[: self.top_k]
            actual = teacher_ids[position]
            if actual in row and actual not in selected:
                selected[-1] = actual
            rows[position] = {token: row[token] for token in selected}
        for s0, s1, t0, t1 in chunks:
            anchor = prompt_length + s1 - 1
            s_chain, t_chain = student_ids[s0:s1], teacher_ids[t0:t1]
            if any(tid not in rows[pos] for pos, tid in enumerate(t_chain, start=t0)):
                continue
            teacher_prefix = sum(rows[pos][tid] for pos, tid in enumerate(t_chain[:-1], start=t0))
            possible = []
            if len(s_chain) == len(t_chain) == 1:
                possible = [(self.common[tid], tid) for tid in rows[t1 - 1] if tid in self.common]
            elif len(s_chain) == 1:
                possible = self.prefix.get(tuple(t_chain[:-1]), ())
            elif len(t_chain) == 1:
                student_prefix = tuple(s_chain[:-1])
                for tid in rows[t1 - 1]:
                    chain = self.reverse[tid]
                    if len(chain) == len(s_chain) and chain[:-1] == student_prefix:
                        possible.append((chain[-1], tid))
            # Prefix alternatives use exactly the observed prefix. No model
            # forward on a hypothetical continuation is needed on either side.
            alternatives = [
                (sid, tid)
                for sid, tid in possible
                if sid != s_chain[-1] and tid != t_chain[-1] and tid in rows[t1 - 1]
            ]
            alternatives.sort(key=lambda pair: rows[t1 - 1][pair[1]], reverse=True)
            # A 1:1 observed pair is retained only when it is a common event.
            # Equal spellings do not make an ordinary token and a hard special
            # token equivalent. Mismatch chunks retain their observed chains.
            common_chunk = len(s_chain) == len(t_chain) == 1
            keep_realized = not common_chunk or self.common.get(t_chain[-1]) == s_chain[-1]
            pairs = [(s_chain[-1], t_chain[-1])] if keep_realized else []
            alternative_budget = self.top_k - 1
            seen_s, seen_t = {s_chain[-1]}, {t_chain[-1]}
            for sid, tid in alternatives:
                if alternative_budget == 0:
                    break
                if sid not in seen_s and tid not in seen_t:
                    pairs.append((sid, tid))
                    alternative_budget -= 1
                    seen_s.add(sid)
                    seen_t.add(tid)
            if not pairs:
                # The reference counts aligned 1:1 chunks even when sparse
                # support contains no common event; both REST buckets are 1.
                if common_chunk:
                    weights[anchor] = 1.0
                continue
            for k, (sid, tid) in enumerate(pairs):
                candidates[anchor, k] = sid
                logprobs[anchor, k] = teacher_prefix + rows[t1 - 1][tid]
            prefix_lengths[anchor] = len(s_chain) - 1
            weights[anchor] = 1.0 if len(s_chain) == len(t_chain) == 1 else mismatch_weight
        return candidates, logprobs, prefix_lengths, weights
