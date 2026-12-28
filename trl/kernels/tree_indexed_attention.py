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

from functools import cached_property

import torch
from torch.nn.attention.flex_attention import and_masks, create_block_mask

from .tree_paths import tree_path_sources, tree_reach


_compiled_create_block_mask = torch.compile(create_block_mask)


class TreePaths:
    """A tree-packed row's paths, built once per forward when a layer first needs them, and shared by every layer."""

    def __init__(self, cu_q, parents, depths, cu_k):
        self.cu_q, self.parents, self.depths, self.cu_k = cu_q.long(), parents, depths, cu_k
        self.n_tokens = int(self.cu_q[-1])
        self._sources, self._groups, self._block_masks = {}, {}, {}

    def sources(self, width):
        """`(n_tokens, width)`: column `k` is the token `k` steps back on each token's own path, or `-1` past its root."""
        if width not in self._sources:
            self._sources[width] = tree_path_sources(self.cu_q, self.parents, self.n_tokens, width)
        return self._sources[width]

    def block_mask(self, sliding_window):
        """
        FlexAttention's block mask of the tree, built once per window and shared by every layer with it: the queries
        that see a key run from it to its reach.
        """
        if sliding_window not in self._block_masks:
            position, reach = self.depth, self.reach

            def tree(b, h, q_idx, kv_idx):
                return (kv_idx <= q_idx) & (q_idx < reach[kv_idx])

            def window(b, h, q_idx, kv_idx):
                return position[q_idx] - position[kv_idx] < sliding_window

            mask_mod = tree if sliding_window is None else and_masks(tree, window)
            self._block_masks[sliding_window] = _compiled_create_block_mask(
                mask_mod, None, None, self.n_tokens, self.n_tokens, device=self.cu_q.device
            )
        return self._block_masks[sliding_window]

    @cached_property
    def reach(self):
        """Each token's reach: the queries `i` that see the key `j` are `j <= i < reach[j]` (see [`tree_reach`])."""
        return tree_reach(self.cu_q, self.depths, self.n_tokens)

    def sees(self, queries, keys):
        """`(len(queries), len(keys))`: whether each key is on each query's path, at or before it."""
        queries, keys = queries.unsqueeze(1), keys.unsqueeze(0)
        return (keys <= queries) & (queries < self.reach[keys])

    @cached_property
    def depth(self):
        """Each token's position in its own sample."""
        tokens = torch.arange(self.n_tokens, device=self.cu_q.device)
        segment = torch.arange(len(self.parents), device=tokens.device).repeat_interleave(
            self.cu_q.diff(), output_size=self.n_tokens
        )
        return self.cu_k.long().diff()[segment] - (self.cu_q[segment + 1] - tokens)

    def groups(self, group_size):
        """
        The compression groups: `group_size` consecutive depths on a path, as their last token `(groups,)` and their
        tokens by increasing depth `(groups, group_size)`. A group is named by its last token, which fixes its path, so
        a group shared by several paths is built once.
        """
        if group_size not in self._groups:
            last = torch.nonzero(self.depth % group_size == group_size - 1).flatten()
            self._groups[group_size] = last, self.sources(group_size)[last].flip(1)
        return self._groups[group_size]


def tree_shift_right_ignore_eos(op, token_ids, shift, eos_token_id, **tree):
    """
    Tree version of the n-gram embedding's `_shift_right_ignore_eos` (`op`, unused): the token `shift` steps back on
    each token's path, or EOS where the walk passes the root or meets an EOS. The context columns of `token_ids`
    `(batch, context + n_tokens)` are EOS.
    """
    if shift == 0:
        return token_ids
    paths = tree["tree_paths"]
    tokens = token_ids[:, -paths.n_tokens :]
    sources = paths.sources(shift + 1)[:, 1:]  # 1 to `shift` steps back
    walked = tokens[:, sources.clamp_min(0)]  # (batch, n_tokens, shift)
    valid = ((sources >= 0) & (walked != eos_token_id)).all(dim=-1)
    output = torch.full_like(token_ids, eos_token_id)
    output[:, -paths.n_tokens :] = torch.where(valid, walked[..., -1], eos_token_id)
    return output


def tree_prepare_compression_groups(op, states, attention_mask, group_size, tail=None, **tree):
    """
    Tree version of transformers' `prepare_compression_groups` (`op`, unused). The indexer's states are gathered into
    the groups of [`TreePaths.groups`]: `(1, n_tokens, dim)` becomes `(1, groups, group_size, dim)`. Training keeps no
    cache, so the tail is empty.
    """
    _, members = tree["tree_paths"].groups(group_size)
    return states[:, members], states.new_zeros(states.shape[0], group_size, states.shape[-1])


def tree_select_compression_indices(
    op, scores, attention_mask, budget, group_size, include_tail=True, tree_queries=None, **tree
):
    """
    Tree version of transformers' `select_compression_indices` (`op`, unused): each query keeps the `budget //
    group_size` best groups on its path, scored `(1, queries, groups)`, and the tail after its last full group, as key
    positions `(1, queries, selected)`, `-1` for none. The queries are the tokens at `tree_queries`, all of them by
    default.
    """
    paths = tree["tree_paths"]
    last, members = paths.groups(group_size)
    queries = torch.arange(paths.n_tokens, device=scores.device) if tree_queries is None else tree_queries
    scores = scores.masked_fill(~paths.sees(queries, last), float("-inf"))  # only complete groups on its path
    top = scores.topk(min(budget // group_size, len(last)), dim=-1)
    # A query that sees fewer groups gets -inf picks: they select nothing
    indices = members[top.indices].masked_fill(top.values.unsqueeze(-1) == float("-inf"), -1).flatten(-2)
    if include_tail:
        # The tokens after the last full group, up to the query itself (column k: k steps back)
        tail = paths.sources(group_size)[queries, : group_size - 1]
        tail_length = (paths.depth[queries] + 1) % group_size
        tail = tail.masked_fill(torch.arange(group_size - 1, device=tail.device) >= tail_length.unsqueeze(1), -1)
        indices = torch.cat((indices, tail.unsqueeze(0)), dim=-1)
    return indices


def tree_prepare_indexer_keys(op, keys, attention_mask, **tree):
    """Tree version of transformers' `prepare_indexer_keys` (`op`, unused): a packed row has no padding to remove."""
    return keys


def tree_select_indexer_tokens(op, scores, attention_mask, budget, tree_queries=None, **tree):
    """
    Tree version of transformers' `select_indexer_tokens` (`op`, unused): [`tree_select_compression_indices`] with
    groups of one token.
    """
    return tree_select_compression_indices(
        op, scores, attention_mask, budget, group_size=1, include_tail=False, tree_queries=tree_queries, **tree
    )


_SCORES_PER_CHUNK = 2**26  # 256 MiB of fp32 scores


@torch.no_grad()  # the selection is an index: no gradient flows through the scores
def tree_indexer_selector(op, module, q, k, *args, **tree):
    """
    Tree version of calling transformers' indexer selector layers (`op`, unused), which score the queries `(1,
    n_tokens, heads, head_dim)` against the groups' keys `(1, groups, head_dim)` and select through
    [`tree_select_compression_indices`]. A chunk of queries goes through the layer at a time, so the `(n_tokens, heads,
    groups)` scores never exist whole. `args` are the hidden states the scores are weighted with, in the families that
    have them, and the attention mask.
    """
    *hidden_states, attention_mask = args
    forward = type(module).forward  # `module.forward` can be a Hub kernel, which selects without the tree
    chunk_size = max(1, _SCORES_PER_CHUNK // max(1, q.shape[2] * k.shape[1]))
    indices = []
    for chunk in torch.arange(q.shape[1], device=q.device).split(chunk_size):
        weighted = [states[:, chunk] for states in hidden_states]
        indices.append(forward(module, q[:, chunk], k, *weighted, attention_mask, tree_queries=chunk, **tree))
    return torch.cat(indices, dim=1)
