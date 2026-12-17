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

from functools import cache

import torch
from transformers.integrations.flex_attention import compile_friendly_flex_attention, get_flex_attention_lse_kwargs
from transformers.utils import is_torch_greater_or_equal


# On Blackwell (B200, B300), FlexAttention's default backward tiles for Inkling 2's head dim (128) with the
# relative-bias `score_mod` need 233,536 bytes of shared memory per block, over the 232,448 these GPUs allow: the
# backward fails with "No valid triton configs ... out of resource". These smaller tiles fit; they keep
# BLOCK_N1 % BLOCK_M1 == BLOCK_M2 % BLOCK_N2 == 0 and divide FlexAttention's 128-token mask blocks. Other GPUs keep
# torch's defaults.
_BLACKWELL_BACKWARD_TILES = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}


@cache
def _kernel_options(device: torch.device) -> dict[str, int] | None:
    """FlexAttention kernel options for `device`: smaller backward tiles on Blackwell, torch's defaults elsewhere."""
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10:
        return dict(_BLACKWELL_BACKWARD_TILES)
    return None


def tree_relative_distance(op, inputs_embeds, cache, is_sliding, rel_extent, sliding_window, tree_paths, **tree):
    """
    Tree version of Inkling 2's `get_relative_distance` (`op`, unused): every query gets the distances `0, 1, ...,
    extent - 1`, so the relative position bias returns each token's bias profile over the distances `(batch, heads,
    tokens, extent)`, which [`tree_flex_attention`] reads at each pair's distance along its path.
    """
    # Build the tree's block mask here, outside the checkpointed layers, so that their recomputation reuses it
    tree_paths.block_mask(sliding_window if is_sliding else None)
    # The sliding layers' bias spans their window
    extent = sliding_window if is_sliding else rel_extent
    distances = torch.arange(extent, device=inputs_embeds.device)
    return distances.expand(inputs_embeds.shape[1], extent)


def tree_flex_attention(module, query, key, value, scaling, position_bias, sinks, sliding_window, tree_paths):
    """
    Attention with a relative bias and sinks (Inkling 2) over a packed tree in one FlexAttention call: the bias is a
    `score_mod` reading the `(batch, heads, tokens, extent)` profiles of [`tree_relative_distance`] at each pair's
    distance along its path, and the sinks rescale the output by the mass they leave to the keys.
    """
    position, extent = tree_paths.depth, position_bias.size(-1)

    def relative_bias(score, b, h, q_idx, kv_idx):
        distance = position[q_idx] - position[kv_idx]
        bias = position_bias[b, h, q_idx, distance.clamp(0, extent - 1)]
        return score + torch.where(distance < extent, bias, 0)

    # FlexAttention's kernels need a head dim of at least 16: zero columns change neither the scores nor the output
    head_dim = value.size(-1)
    pad = max(16 - head_dim, 0)
    query, key, value = (torch.nn.functional.pad(x, (0, pad)) for x in (query, key, value))
    output, aux = compile_friendly_flex_attention(
        query,
        key,
        value,
        training=module.training,
        score_mod=relative_bias,
        block_mask=tree_paths.block_mask(sliding_window),
        scale=scaling,
        enable_gqa=True,
        kernel_options=_kernel_options(query.device),
        **get_flex_attention_lse_kwargs(True),
    )
    lse = aux.lse if is_torch_greater_or_equal("2.9.0") else aux
    output = output[..., :head_dim] * torch.sigmoid(lse - sinks.squeeze(-1)).unsqueeze(-1).to(output.dtype)
    return output.transpose(1, 2), None
