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
import triton
import triton.language as tl

from .utils import device_ctx, supports_tf32


def sparse_attention(query, key, value, indices, scaling):
    """
    Attention where each query attends to its own keys, given by index: grouped-query attention over the `(1, keys)`
    positions of `indices` for each query, `-1` for none, as transformers' indexed attention selects them.

    Args:
        query (`torch.Tensor`):
            `(1, query_heads, tokens, head_dim)`.
        key (`torch.Tensor`):
            `(1, key_value_heads, tokens, head_dim)`.
        value (`torch.Tensor`):
            `(1, key_value_heads, tokens, value_head_dim)`, with `value_head_dim <= head_dim`.
        indices (`torch.Tensor`):
            `(1, tokens, keys)`: the key positions each query attends to, `-1` for none.
        scaling (`float`):
            Softmax scale.

    Returns:
        `torch.Tensor`: `(1, tokens, query_heads, value_head_dim)`, as transformers' attention functions return it.
    """
    if query.shape[0] != 1:
        raise ValueError(f"`sparse_attention` takes a single packed row, but got a batch of {query.shape[0]}.")
    value_head_dim = value.shape[-1]
    if value_head_dim > query.shape[-1]:
        raise ValueError(
            f"`sparse_attention` takes a value head dim up to the query head dim ({query.shape[-1]}), but got "
            f"{value_head_dim}."
        )
    # The kernels take a single head dim
    value = torch.nn.functional.pad(value, (0, query.shape[-1] - value_head_dim))
    q, k, v = (x[0].transpose(0, 1).contiguous() for x in (query, key, value))
    # Padded to whole key tiles, so the kernels load them unmasked (a masked load fails to compile in Triton 3.2)
    indices = torch.nn.functional.pad(indices[0].to(torch.int32), (0, -indices.shape[-1] % 64), value=-1)
    return SparseAttention.apply(q, k, v, indices.contiguous(), scaling)[..., :value_head_dim].unsqueeze(0)


@cache
def _shared_memory(device_index):
    return triton.runtime.driver.active.utils.get_device_properties(device_index)["max_shared_mem"]


def _key_tile(x, max_keys, share):
    # Keys per tile, 16 to `max_keys`, so each K and V tile takes at most 1/`share` of the GPU's shared memory: from
    # 228 KiB on H100 down to 64 KiB on MI300
    keys = _shared_memory(x.device.index) // share // (x.shape[-1] * x.element_size())
    return max(16, min(max_keys, triton.next_power_of_2(keys + 1) // 2))


def _precision(x):
    # Triton multiplies fp32 in TF32 by default, which is off by about 1e-3
    return "ieee" if x.dtype == torch.float32 or not supports_tf32() else "tf32"


class SparseAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, indices, scaling):
        tokens, query_heads, head_dim = q.shape
        key_value_heads = k.shape[1]
        group = query_heads // key_value_heads
        out = torch.empty_like(q)
        lse = torch.empty(tokens, query_heads, device=q.device, dtype=torch.float32)
        # Disable FP fusion, as Triton 3.10 does by default (see #8136)
        with device_ctx(q.device):
            sparse_attention_fwd_kernel[(tokens, key_value_heads)](
                q, k, v, indices, out, lse, indices.shape[1], scaling, query_heads, key_value_heads, G=group,
                GP=max(16, triton.next_power_of_2(group)), D=head_dim, BK=_key_tile(q, 64, 3), PREC=_precision(q),
                enable_fp_fusion=False,
            )  # fmt: skip
        ctx.save_for_backward(q, k, v, indices, out, lse)
        ctx.scaling = scaling
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, indices, out, lse = ctx.saved_tensors
        tokens, query_heads, head_dim = q.shape
        key_value_heads = k.shape[1]
        group = query_heads // key_value_heads
        dout = dout.contiguous()
        dq = torch.empty_like(q)
        # Several queries select the same key: their contributions add up, in fp32
        dk = torch.zeros(k.shape, device=k.device, dtype=torch.float32)
        dv = torch.zeros(v.shape, device=v.device, dtype=torch.float32)
        # Disable FP fusion, as Triton 3.10 does by default (see #8136)
        sparse_attention_bwd_kernel[(tokens, key_value_heads)](
            q, k, v, indices, out, dout, lse, dq, dk, dv, indices.shape[1], ctx.scaling, query_heads,
            key_value_heads, G=group, GP=max(16, triton.next_power_of_2(group)), D=head_dim, BK=_key_tile(q, 32, 6),
            PREC=_precision(q), enable_fp_fusion=False,
        )  # fmt: skip
        return dq, dk.to(k.dtype), dv.to(v.dtype), None, None


@triton.jit(do_not_specialize=["n_idx"])
def sparse_attention_fwd_kernel(
    q, k, v, idx, o, lse, n_idx, scale, HQ, HKV, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
    BK: tl.constexpr, PREC: tl.constexpr,
):  # fmt: skip
    i, h = tl.program_id(0), tl.program_id(1)
    o_g, o_d = tl.arange(0, GP), tl.arange(0, D)
    m_g = o_g < G
    heads = h * G + o_g
    p_q = q + (i.to(tl.int64) * HQ + heads)[:, None] * D + o_d[None, :]
    b_q = tl.load(p_q, mask=m_g[:, None], other=0.0)
    b_m = tl.full([GP], float("-inf"), dtype=tl.float32)
    b_l = tl.zeros([GP], dtype=tl.float32)
    b_acc = tl.zeros([GP, D], dtype=tl.float32)
    for k0 in range(0, n_idx, BK):
        o_k = k0 + tl.arange(0, BK)
        b_idx = tl.load(idx + i.to(tl.int64) * n_idx + o_k)
        m_k = b_idx >= 0
        p_kv = (tl.where(m_k, b_idx, 0).to(tl.int64) * HKV + h)[:, None] * D + o_d[None, :]
        b_k = tl.load(k + p_kv, mask=m_k[:, None], other=0.0)
        b_s = tl.dot(b_q, tl.trans(b_k), input_precision=PREC) * scale
        b_s = tl.where(m_k[None, :], b_s, float("-inf"))
        b_m_new = tl.maximum(b_m, tl.max(b_s, 1))
        b_m_safe = tl.where(b_m_new == float("-inf"), 0.0, b_m_new)  # no key yet: keep everything at zero
        b_alpha = tl.exp(b_m - b_m_safe)
        b_p = tl.exp(b_s - b_m_safe[:, None])
        b_l = b_l * b_alpha + tl.sum(b_p, 1)
        b_v = tl.load(v + p_kv, mask=m_k[:, None], other=0.0)
        b_acc = b_acc * b_alpha[:, None] + tl.dot(b_p.to(b_v.dtype), b_v, input_precision=PREC)
        b_m = b_m_new
    b_l_safe = tl.where(b_l == 0, 1.0, b_l)
    p_o = o + (i.to(tl.int64) * HQ + heads)[:, None] * D + o_d[None, :]
    tl.store(p_o, (b_acc / b_l_safe[:, None]).to(o.dtype.element_ty), mask=m_g[:, None])
    # A query with no key outputs zeros and gets no gradient: its log-sum-exp is +inf, so every probability is 0
    b_lse = tl.where(b_l == 0, float("inf"), b_m + tl.log(b_l_safe))
    tl.store(lse + i.to(tl.int64) * HQ + heads, b_lse, mask=m_g)


@triton.jit(do_not_specialize=["n_idx"])
def sparse_attention_bwd_kernel(
    q, k, v, idx, o, do, lse, dq, dk, dv, n_idx, scale, HQ, HKV, G: tl.constexpr, GP: tl.constexpr,
    D: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr,
):  # fmt: skip
    i, h = tl.program_id(0), tl.program_id(1)
    o_g, o_d = tl.arange(0, GP), tl.arange(0, D)
    m_g = o_g < G
    heads = h * G + o_g
    p_q = (i.to(tl.int64) * HQ + heads)[:, None] * D + o_d[None, :]
    b_q = tl.load(q + p_q, mask=m_g[:, None], other=0.0)
    b_do = tl.load(do + p_q, mask=m_g[:, None], other=0.0)
    b_lse = tl.load(lse + i.to(tl.int64) * HQ + heads, mask=m_g, other=float("inf"))
    # The softmax backward's row term, from the output and its gradient
    b_delta = tl.sum(tl.load(o + p_q, mask=m_g[:, None], other=0.0).to(tl.float32) * b_do.to(tl.float32), 1)
    b_dq = tl.zeros([GP, D], dtype=tl.float32)
    for k0 in range(0, n_idx, BK):
        o_k = k0 + tl.arange(0, BK)
        b_idx = tl.load(idx + i.to(tl.int64) * n_idx + o_k)
        m_k = b_idx >= 0
        p_kv = (tl.where(m_k, b_idx, 0).to(tl.int64) * HKV + h)[:, None] * D + o_d[None, :]
        b_k = tl.load(k + p_kv, mask=m_k[:, None], other=0.0)
        b_v = tl.load(v + p_kv, mask=m_k[:, None], other=0.0)
        b_s = tl.dot(b_q, tl.trans(b_k), input_precision=PREC) * scale
        b_p = tl.where(m_k[None, :], tl.exp(b_s - b_lse[:, None]), 0.0)
        b_dp = tl.dot(b_do, tl.trans(b_v), input_precision=PREC)
        b_ds = b_p * (b_dp - b_delta[:, None])
        b_dq += tl.dot(b_ds.to(b_k.dtype), b_k, input_precision=PREC)
        tl.atomic_add(
            dk + p_kv,
            tl.dot(tl.trans(b_ds.to(b_q.dtype)), b_q, input_precision=PREC) * scale,
            mask=m_k[:, None],
            sem="relaxed",
        )
        tl.atomic_add(
            dv + p_kv,
            tl.dot(tl.trans(b_p.to(b_do.dtype)), b_do, input_precision=PREC),
            mask=m_k[:, None],
            sem="relaxed",
        )
    tl.store(dq + p_q, (b_dq * scale).to(dq.dtype.element_ty), mask=m_g[:, None])
