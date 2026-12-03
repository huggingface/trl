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

import math
from functools import cache, cached_property, wraps

import torch
import torch.nn.functional as F
import transformers
from packaging.version import Version

from .tree_paths import tree_path_sources


class Qwen4ExpTree:
    """A tree-packed row's paths, built once per forward and shared by every layer."""

    def __init__(self, cu_q, parents, kv_index, cu_k):
        self.cu_q, self.parents, self.kv_index, self.cu_k = cu_q.long(), parents, kv_index, cu_k
        self.n_tokens = int(self.cu_q[-1])
        self._sources = {}

    def sources(self, width):
        """`(n_tokens, width)`: column `k` is the token `k` steps back on each token's own path, or `-1` past its root."""
        if width not in self._sources:
            self._sources[width] = tree_path_sources(self.cu_q, self.parents, self.n_tokens, width)
        return self._sources[width]

    @cached_property
    def visible(self):
        """`visible[i, j]`: whether `j` is on the path of `i`, at or before `i`."""
        visible = torch.zeros(self.n_tokens, self.n_tokens, dtype=torch.bool, device=self.cu_q.device)
        paths = self.kv_index.long().split(self.cu_k.diff().tolist())
        for start, end, path in zip(self.cu_q[:-1].tolist(), self.cu_q[1:].tolist(), paths, strict=True):
            positions = torch.arange(start, end, device=visible.device)
            visible[start:end, path] = path <= positions[:, None]
        return visible

    @cached_property
    def depth(self):
        """Each token's position in its own sample."""
        return self.visible.sum(dim=1) - 1

    def ngram_shift_right(self, token_ids, shift, eos_token_id):
        """
        The model's `_shift_right_ignore_eos` along paths: the token `shift` steps back on each token's path, or EOS
        where the walk passes the root or meets an EOS. `token_ids` is `(batch, context + n_tokens)`, the context
        columns being EOS.
        """
        if shift == 0:
            return token_ids
        tokens = token_ids[:, -self.n_tokens :]
        sources = self.sources(shift + 1)[:, 1:]  # 1 to `shift` steps back
        walked = tokens[:, sources.clamp_min(0)]  # (batch, n_tokens, shift)
        valid = ((sources >= 0) & (walked != eos_token_id)).all(dim=-1)
        output = torch.full_like(token_ids, eos_token_id)
        output[:, -self.n_tokens :] = torch.where(valid, walked[..., -1], eos_token_id)
        return output

    def ple_short_conv(self, hidden_states, conv1d):
        """
        `silu(conv1d(hidden_states))` along paths, for the model's dilated depthwise `conv1d`: a tap past the root
        reads zeros. `hidden_states` is `(batch, channels, n_tokens)`.
        """
        weight = conv1d.weight[:, 0, :]
        taps, dilation = weight.shape[-1], conv1d.dilation[0]
        sources = self.sources(dilation * (taps - 1) + 1)[:, ::dilation]  # column k: k taps back
        output = torch.zeros_like(hidden_states)
        for k in range(taps):
            tap_input = hidden_states[..., sources[:, k].clamp_min(0)].masked_fill(sources[:, k] < 0, 0)
            output += tap_input * weight[:, taps - 1 - k].view(1, -1, 1)
        if conv1d.bias is not None:
            output += conv1d.bias.view(1, -1, 1)
        return F.silu(output)

    def qsa_select_tokens(self, q, raw_keys, cos, sin, k_layernorm, num_blocks, compress_ratio):
        """
        The model's indexer selection along paths, as the selected key positions `(n, num_blocks * compress_ratio +
        compress_ratio - 1)`, `-1` for none: each query keeps the `num_blocks` best blocks of `compress_ratio`
        consecutive depths on its path, and the tail after its last full block. A block is named by its last token,
        which fixes its path, so a block shared by several paths is scored once.
        """
        from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb

        n, visible, depth = self.n_tokens, self.visible, self.depth
        # The blocks, as (num_blocks, compress_ratio) tokens by increasing depth
        block_last = torch.nonzero(depth % compress_ratio == compress_ratio - 1).flatten()
        members = self.sources(compress_ratio)[block_last].flip(1)

        # One key per block, as the model builds it: the mean of its raw keys, normalized, rotated at its first token
        pooled = raw_keys[0][members].float().mean(dim=1).to(raw_keys.dtype)
        block_keys = apply_rotary_pos_emb(
            k_layernorm(pooled).unsqueeze(1), cos=cos[0][members[:, 0]], sin=sin[0][members[:, 0]]
        ).squeeze(1)

        queries = q[0].float()  # (n, heads, head_dim)
        num_picked = min(num_blocks, len(block_last))
        picked = torch.full((n, num_picked, compress_ratio), -1, dtype=torch.long, device=q.device)
        chunk = max(1, 2**24 // max(len(block_last) * queries.shape[1], 1))  # bounds the (chunk, blocks, heads) scores
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            scores = torch.einsum("qhd,bd->qbh", queries[start:stop], block_keys.float())
            scores = scores.relu().sum(dim=-1) / math.sqrt(q.shape[-1])
            scores = scores.masked_fill(~visible[start:stop, block_last], float("-inf"))  # only blocks on its path

            top = scores.topk(num_picked, dim=-1)
            # A query that sees fewer than `num_picked` blocks gets -inf picks: they select nothing
            picked[start:stop] = members[top.indices].masked_fill(top.values.unsqueeze(-1) == float("-inf"), -1)

        # The tail: the tokens after the last full block, up to the query itself (column k: k steps back)
        tail = self.sources(compress_ratio)[:, : compress_ratio - 1]
        tail_length = (depth + 1) % compress_ratio
        tail = tail.masked_fill(torch.arange(compress_ratio - 1, device=q.device) >= tail_length.unsqueeze(1), -1)
        return torch.cat((picked.flatten(1), tail), dim=1)


def patch_tree_qwen4_exp(model) -> bool:
    """
    Make Qwen4-Exp's n-gram shift, PLE short convolution and indexer token selection follow the tree of a tree-packed
    forward. Given the tree of [`~packing.TreeRow.pack`], they read each token's own path; otherwise they run
    unchanged.

    Args:
        model ([`~transformers.PreTrainedModel`]):
            Model to patch.

    Returns:
        `bool`: whether the model is a Qwen4-Exp model.
    """
    if model.config.get_text_config().model_type != "qwen4_exp_text":
        return False
    _patch_modeling()
    return True


@cache
def _patch_modeling():
    from transformers.models.qwen4_exp import modeling_qwen4_exp as modeling

    text_model, ngram = modeling.Qwen4ExpTextModel, modeling.Qwen4ExpTextNGramEmbedding
    ple, indexer = modeling.Qwen4ExpTextPLELayer, modeling.Qwen4ExpTextQSAIndexer
    model_forward, shift_right = text_model.forward, ngram._shift_right_ignore_eos
    short_conv = ple._short_conv

    @wraps(model_forward)
    def tree_forward(self, *args, **kwargs):
        if "tree_kv_index" in kwargs:
            kwargs["tree_qwen4_exp"] = Qwen4ExpTree(
                kwargs["tree_cu_seqlens_q"],
                kwargs["tree_segment_parents"],
                kwargs["tree_kv_index"],
                kwargs["tree_cu_seqlens_k"],
            )
        return model_forward(self, *args, **kwargs)

    @wraps(shift_right)
    def tree_shift_right(self, token_ids, shift, tree_qwen4_exp=None, **kwargs):
        if tree_qwen4_exp is None:
            return shift_right(self, token_ids, shift, **kwargs)
        return tree_qwen4_exp.ngram_shift_right(token_ids, shift, self.eos_token_id)

    @wraps(short_conv)
    def tree_short_conv(self, hidden_states, cache, tree_qwen4_exp=None, **kwargs):
        if tree_qwen4_exp is None:
            return short_conv(self, hidden_states, cache, **kwargs)
        return tree_qwen4_exp.ple_short_conv(hidden_states.transpose(1, 2), self.conv1d).transpose(1, 2)

    text_model.forward = tree_forward
    ngram._shift_right_ignore_eos = tree_shift_right
    ple._short_conv = tree_short_conv

    if Version(transformers.__version__) >= Version("5.26.0"):
        indexer_forward = indexer.forward

        @wraps(indexer_forward)
        def tree_indexer_forward(
            self, hidden_states, position_embeddings, attention_mask, cache=None, tree_qwen4_exp=None, **kwargs
        ):
            if tree_qwen4_exp is None:
                return indexer_forward(self, hidden_states, position_embeddings, attention_mask, cache, **kwargs)
            # The model's indexer queries and raw keys, then the selection along paths
            hidden_shape = (*hidden_states.shape[:-1], -1, self.index_head_dim)
            q, k = self.index_qk_proj(hidden_states).split(
                [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1
            )
            cos, sin = position_embeddings
            q = modeling.apply_rotary_pos_emb(
                self.q_layernorm(q.reshape(hidden_shape)), cos=cos, sin=sin, unsqueeze_dim=2
            )
            selected = tree_qwen4_exp.qsa_select_tokens(
                q,
                k.reshape(hidden_shape).squeeze(2),
                cos,
                sin,
                self.k_layernorm,
                self.token_budget // self.compress_ratio,
                self.compress_ratio,
            )
            return selected.unsqueeze(0)

        indexer.forward = tree_indexer_forward
    else:
        select_tokens = indexer._select_tokens

        @wraps(select_tokens)
        def tree_select_tokens(
            self, hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, tree_qwen4_exp=None, **kwargs
        ):
            if tree_qwen4_exp is None:
                return select_tokens(self, hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, **kwargs)
            selected = tree_qwen4_exp.qsa_select_tokens(
                q, raw_keys, full_cos, full_sin, self.k_layernorm, self.block_topk, self.compress_ratio
            )
            # As a bool mask `(1, 1, n, n)`; column n is a bin for the -1 entries, dropped at the end
            n = tree_qwen4_exp.n_tokens
            mask = torch.zeros(n, n + 1, dtype=torch.bool, device=selected.device)
            mask.scatter_(1, selected.masked_fill(selected < 0, n), True)
            return mask[:, :n].contiguous().view(1, 1, n, n)

        indexer._select_tokens = tree_select_tokens
