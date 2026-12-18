# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Adapted from flash-linear-attention: Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

"""
Chunk-based output computation (Forward only).

This module provides functions for computing the final output in chunk mode.
"""

import functools

import torch
import triton
import triton.language as tl

from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.device_info import get_num_xcds

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl

    _GLUON_OK = True
except ImportError:  # Triton without Gluon: the Triton kernels serve every case
    _GLUON_OK = False

from ..gated_delta_rule_utils import (
    IS_NVIDIA_HOPPER,
    autotune_cache_kwargs,
    check_shared_mem,
    gated_delta_rule_autotune_configs,
)
from ..utils import (
    GatedDeltaRulePrefillMetadata,
    prepare_chunk_indices,
    prepare_rebased_cu_seqlens,
)
from ..utils.op import exp

BKV_LIST = [64, 128] if check_shared_mem() else [32, 64]
NUM_WARPS = [2, 4] if IS_NVIDIA_HOPPER else [2, 4, 8]


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_G_GAMMA": lambda args: args["g_gamma"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=gated_delta_rule_autotune_configs(
        [
            triton.Config({"BK": 128, "BV": 128}, num_warps=8, num_stages=3),
            triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=3),
            triton.Config({"BK": 32, "BV": 32}, num_warps=2, num_stages=3),
        ]
    ),
    key=["H", "K", "V", "BT"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    g_gamma,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * K * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(
            q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k, (K, T), (1, H * K), (i_k * BK, i_t * BT), (BK, BT), (0, 1)
        )
        p_h = tl.make_block_ptr(
            h, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0)
        )
        # [BT, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1))
        # [BK, BT]
        b_k = tl.load(p_k, boundary_check=(0, 1))
        # [BK, BV]
        b_h = tl.load(p_h, boundary_check=(0, 1))

        # [BT, BK] @ [BK, BV] -> [BT, BV]
        b_o = tl.dot(b_q, b_h, acc=b_o)
        # [BT, BK] @ [BK, BT] -> [BT, BT]
        b_A = tl.dot(b_q, b_k, acc=b_A)

    if USE_G:
        g += bos * H + i_h
        p_g = tl.make_block_ptr(g, (T,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,))
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    p_v = tl.make_block_ptr(
        v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
    )
    p_o = tl.make_block_ptr(
        o, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
    )

    b_v = tl.load(p_v, boundary_check=(0, 1))
    # to fix mma -> mma layout conversion
    # already solved by triton v3.2 or higher
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_G_GAMMA": lambda args: args["g_gamma"] is not None,
        "USE_DW": lambda args: args["dw"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=gated_delta_rule_autotune_configs(
        [
            triton.Config({}, num_warps=num_warps, num_stages=num_stages)
            for num_warps in NUM_WARPS
            for num_stages in [2, 3, 4]
        ]
    ),
    key=["H", "K", "V", "BT", "BK", "BV", "USE_G", "USE_G_GAMMA", "USE_DW"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_bwd_kernel_dqkwg(
    q,
    k,
    v,
    g,
    g_gamma,
    h,
    do,
    dh,
    dq,
    dk,
    dw,
    dv,
    dg,
    cu_seqlens,
    chunk_indices,
    scale,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_DW: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_k, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    all = B * T
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    v += (bos * H + i_h) * V
    do += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * K * V
    dh += (i_tg * H + i_h).to(tl.int64) * K * V
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K

    # for delta rule only
    if USE_DW:
        dw += (bos * H + i_h) * K
        dv += (bos * H + i_h) * V

    if USE_G:
        dg += i_k * all * H
        b_dg_last = tl.zeros([1], dtype=tl.float32) if USE_G else None
    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)
        b_g_last = b_gamma * min(BT, T - i_t * BT)
    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    b_dw = tl.zeros([BT, BK], dtype=tl.float32) if USE_DW else None

    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(
            v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        p_do = tl.make_block_ptr(
            do, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        p_h = tl.make_block_ptr(
            h, (V, K), (1, V), (i_v * BV, i_k * BK), (BV, BK), (0, 1)
        )
        p_dh = tl.make_block_ptr(
            dh, (V, K), (1, V), (i_v * BV, i_k * BK), (BV, BK), (0, 1)
        )
        # [BT, BV]
        b_v = tl.load(p_v, boundary_check=(0, 1))
        b_do = tl.load(p_do, boundary_check=(0, 1))
        # [BV, BK]
        b_h = tl.load(p_h, boundary_check=(0, 1))
        b_dh = tl.load(p_dh, boundary_check=(0, 1))
        if USE_G:
            b_dg_last += tl.sum(b_h * b_dh)
        # [BT, BV] @ [BV, BT] -> [BT, BT]
        b_ds = tl.dot(b_do, tl.trans(b_v), acc=b_ds)
        # [BT, BV] @ [BV, BK] -> [BT, BK]
        b_dq = tl.dot(b_do, b_h.to(b_do.dtype), acc=b_dq)
        # [BT, BV] @ [BV, BK] -> [BT, BK]
        b_dk = tl.dot(b_v, b_dh.to(b_v.dtype), acc=b_dk)
        if USE_DW:
            p_dv = tl.make_block_ptr(
                dv, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
            )
            b_dv = tl.load(p_dv, boundary_check=(0, 1))
            b_dw = tl.dot(b_dv.to(b_v.dtype), b_h.to(b_v.dtype), acc=b_dw)

    if USE_DW:
        p_dw = tl.make_block_ptr(
            dw, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        tl.store(p_dw, -b_dw.to(p_dw.dtype.element_ty), boundary_check=(0, 1))

    tl.debug_barrier()
    p_q = tl.make_block_ptr(
        q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
    )
    p_k = tl.make_block_ptr(
        k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
    )
    b_q = tl.load(p_q, boundary_check=(0, 1))
    b_k = tl.load(p_k, boundary_check=(0, 1))

    p_dq = tl.make_block_ptr(
        dq, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
    )
    p_dk = tl.make_block_ptr(
        dk, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
    )

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    if USE_G:
        b_dg = tl.zeros([BT], dtype=tl.float32)
        g += bos * H + i_h
        dg += bos * H + i_h
        p_g = tl.make_block_ptr(g, (T,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,))
        b_g_last = tl.load(g + (min(i_t * BT + BT, T) - 1) * H)
        b_dg_last *= exp(b_g_last)

        b_dq = b_dq * exp(b_g)[:, None] * scale
        b_dg += tl.sum(b_dq * b_q, axis=1)

        b_dk = b_dk * tl.where(m_t, exp(-b_g + b_g_last), 0)[:, None]
        b_dg -= tl.sum(b_k * b_dk, axis=1)
        b_dg_last += tl.sum(b_dk * b_k)

        b_ds = tl.where(m_A, b_ds * exp(b_g[:, None] - b_g[None, :]), 0) * scale
        b_ds2 = b_ds * tl.dot(b_q, tl.trans(b_k))
        b_dg += tl.sum(b_ds2, axis=1)
        b_dg -= tl.sum(b_ds2, axis=0)

        b_ds = b_ds.to(b_k.dtype)
        # [BT, BK]
        b_dq = tl.dot(b_ds, b_k, acc=b_dq)
        b_dk = tl.dot(tl.trans(b_ds), b_q, acc=b_dk)
        p_dg = tl.make_block_ptr(dg, (T,), (H,), (i_t * BT,), (BT,), (0,))
        # (SY 09/21) revcumsum in a separate kernel due to strange triton compiler issue
        # b_dg = tl.dot(tl.where(o_t[:, None] <= o_t[None, :], 1., 0.), b_dg, allow_tf32=False) + b_dg_last)
        b_dg = tl.where(o_t < min(i_t * BT + BT, T) - 1, b_dg, b_dg + b_dg_last)
        tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), boundary_check=(0, 1))
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))
        tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), boundary_check=(0,))

    elif USE_G_GAMMA:
        b_dq = b_dq * exp(b_g)[:, None] * scale
        b_dk = b_dk * tl.where(m_t, exp(-b_g + b_g_last), 0)[:, None]
        b_ds = tl.where(m_A, b_ds * exp(b_g[:, None] - b_g[None, :]), 0) * scale
        b_ds = b_ds.to(b_k.dtype)
        # [BT, BK]
        b_dq = tl.dot(b_ds, b_k, acc=b_dq)
        b_dk = tl.dot(tl.trans(b_ds), b_q, acc=b_dk)
        tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), boundary_check=(0, 1))
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))

    else:
        b_ds = tl.where(m_A, b_ds, 0)
        b_ds = b_ds.to(b_k.dtype)
        b_dq = tl.dot(b_ds, b_k, acc=b_dq)
        b_dk += tl.dot(tl.trans(b_ds), b_q) * scale
        b_dq *= scale
        tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), boundary_check=(0, 1))
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_G_GAMMA": lambda args: args["g_gamma"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=gated_delta_rule_autotune_configs(
        [
            triton.Config({}, num_warps=num_warps, num_stages=num_stages)
            for num_warps in NUM_WARPS
            for num_stages in [2, 3, 4]
        ]
    ),
    key=["H", "K", "V", "BT", "BK", "BV", "USE_G", "USE_G_GAMMA"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_bwd_kernel_dv(
    q,
    k,
    g,
    g_gamma,
    do,
    dv,
    dh,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    b_dv = tl.zeros([BT, BV], dtype=tl.float32)

    # offset calculation
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    do += (bos * H + i_h) * V
    dv += (bos * H + i_h) * V
    dh += (i_tg * H + i_h).to(tl.int64) * K * V

    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(
            k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_q = tl.make_block_ptr(
            q, (K, T), (1, H * K), (i_k * BK, i_t * BT), (BK, BT), (0, 1)
        )
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_A = tl.dot(b_k, b_q, acc=b_A)
        p_dh = tl.make_block_ptr(
            dh, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0)
        )
        b_dh = tl.load(p_dh, boundary_check=(0, 1))
        b_dv = tl.dot(b_k, b_dh.to(b_k.dtype), acc=b_dv)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    if USE_G:
        g += bos * H + i_h
        p_g = tl.make_block_ptr(g, (T,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,))
        b_g_last = tl.load(g + (min(i_t * BT + BT, T) - 1) * H)
    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)
        b_g_last = b_gamma * min(BT, T - i_t * BT)

    m_A = (o_t[:, None] <= o_t[None, :]) & (m_t[:, None] & m_t)
    if USE_G or USE_G_GAMMA:
        b_A = tl.where(m_A, b_A * exp(b_g[None, :] - b_g[:, None]) * scale, 0).to(
            do.dtype.element_ty
        )
        b_dv *= tl.where(m_t, exp(-b_g + b_g_last), 0)[:, None]
    else:
        b_A = tl.where(m_A, b_A * scale, 0).to(do.dtype.element_ty)
    p_do = tl.make_block_ptr(
        do, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
    )
    p_dv = tl.make_block_ptr(
        dv, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
    )
    b_do = tl.load(p_do, boundary_check=(0, 1))
    b_dv = tl.dot(b_A.to(b_do.dtype), b_do, acc=b_dv)
    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_G_GAMMA": lambda args: args["g_gamma"] is not None,
        "USE_A": lambda args: args["A"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=gated_delta_rule_autotune_configs(
        [
            triton.Config({}, num_warps=num_warps, num_stages=num_stages)
            for num_warps in NUM_WARPS
            for num_stages in [2, 3, 4]
        ]
    ),
    key=["H", "K", "V", "BT", "BK", "BV", "USE_G"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_bwd_kernel_dv_local(
    q,
    k,
    g,
    g_gamma,
    A,
    do,
    dv,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_A: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    do += (bos * H + i_h) * V
    dv += (bos * H + i_h) * V

    if USE_A:
        p_A = tl.make_block_ptr(
            A + (bos * H + i_h) * BT,
            (BT, T),
            (1, H * BT),
            (0, i_t * BT),
            (BT, BT),
            (0, 1),
        )
        b_A = tl.load(p_A, boundary_check=(0, 1))
    else:
        if USE_G:
            g += bos * H + i_h
            p_g = tl.make_block_ptr(g, (T,), (H,), (i_t * BT,), (BT,), (0,))
            b_g = tl.load(p_g, boundary_check=(0,))
        if USE_G_GAMMA:
            b_gamma = tl.load(g_gamma + i_h)
            b_g = b_gamma * (tl.arange(0, BT) + 1)

        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            p_k = tl.make_block_ptr(
                k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_q = tl.make_block_ptr(
                q, (K, T), (1, H * K), (i_k * BK, i_t * BT), (BK, BT), (0, 1)
            )

            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_A += tl.dot(b_k, b_q) * scale
        if USE_G or USE_G_GAMMA:
            b_A *= exp(b_g[None, :] - b_g[:, None])

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_A = (o_t[:, None] <= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0).to(do.dtype.element_ty)

    for i_v in range(tl.cdiv(V, BV)):
        p_do = tl.make_block_ptr(
            do, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        p_dv = tl.make_block_ptr(
            dv, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        b_do = tl.load(p_do, boundary_check=(0, 1))
        b_dv = tl.dot(b_A.to(b_do.dtype), b_do)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    B, T, H, K, V = *q.shape, v.shape[-1]
    BT = chunk_size
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    o = torch.empty_like(v)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    chunk_fwd_kernel_o[grid](
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        g_gamma=g_gamma,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
    )
    return o


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=gated_delta_rule_autotune_configs(
        [
            triton.Config(
                {"BK": BK, "BV": BV}, num_warps=num_warps, num_stages=num_stages
            )
            for BK in BKV_LIST
            for BV in BKV_LIST
            for num_warps in NUM_WARPS
            for num_stages in [2, 3, 4]
        ]
    ),
    key=["H", "K", "V", "BT", "IS_VARLEN"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T", "T_flat"])
def chunk_fwd_kernel_o_opt(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    T_flat,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    if IS_VARLEN:
        v += ((i_h * T_flat + bos) * V).to(tl.int64)
        o += ((bos * H + i_h) * V).to(tl.int64)
    else:
        v += (((i_b * H + i_h) * T_flat) * V).to(tl.int64)
        o += ((i_b * T * H + i_h) * V).to(tl.int64)
    h += (i_tg * H + i_h).to(tl.int64) * K * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(
            q, (T, K), (Hg * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k, (K, T), (1, Hg * K), (i_k * BK, i_t * BT), (BK, BT), (0, 1)
        )
        p_h = tl.make_block_ptr(
            h, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0)
        )
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_h = tl.load(p_h, boundary_check=(0, 1))

        b_o = tl.dot(b_q, b_h, acc=b_o)
        b_A = tl.dot(b_q, b_k, acc=b_A)

    if USE_G:
        g += bos * H + i_h
        p_g = tl.make_block_ptr(g, (T,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,))
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    p_v = tl.make_block_ptr(v, (T, V), (V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    p_o = tl.make_block_ptr(
        o, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
    )
    b_v = tl.load(p_v, boundary_check=(0, 1))

    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


def chunk_fwd_o_opt(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Optimized output forward with transposed v layout and Hg-aware q/k strides.

    Args:
        q: [B, T, Hg, K]
        k: [B, T, Hg, K]
        v: [B, H, T, V]
        h: [B, NT, H, K, V]
        g: [B*T, H] FP32
        scale: float
        cu_seqlens: [N+1]
        chunk_size: int

    Returns:
        o: [B, T, H, V]
    """
    B, T, Hg, K = q.shape
    H = v.shape[1]
    T_flat = v.shape[2]
    V = v.shape[-1]
    BT = chunk_size
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    o = v.new_empty(B, T, H, V)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    chunk_fwd_kernel_o_opt[grid](
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        T_flat=T_flat,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
    )
    return o


# =====================================================================
# opt_vk variant: h layout [V, K] (transposed from opt's [K, V])
# All other layouts identical to opt.
# =====================================================================


_IS_GFX942 = arch_info.get_arch() == "gfx942"
# gfx942 has no f32->bf16 instruction; _f32_to_bf16_rne hand-packs the RNE result.
_BF16_RNE_ASM = tl.constexpr(_IS_GFX942)


def _chunk_fwd_o_opt_vk_configs():
    if _IS_GFX942:
        # Pinned full-V tiles (autotune picks were noisy on shared GPUs). For bf16,
        # 16x16x16 MFMAs keep the k order of 32x32x8 (bit-identical) and need ~120
        # instead of 142 VGPRs (4 instead of 3 waves per SIMD).
        return [
            triton.Config(
                {"BK": 64, "BV": 128, "matrix_instr_nonkdim": nonkdim},
                num_warps=4,
                num_stages=1,
            )
            for nonkdim in (16, 32)
        ]
    return [
        triton.Config(
            {"BK": BK, "BV": BV}, num_warps=num_warps, num_stages=num_stages
        )
        for BK in BKV_LIST
        for BV in BKV_LIST
        for num_warps in NUM_WARPS
        for num_stages in [2, 3, 4]
    ]


def _chunk_fwd_o_opt_vk_prune(configs, named_args, **kwargs):
    nonkdims = {c.kwargs.get("matrix_instr_nonkdim") for c in configs}
    if nonkdims != {16, 32}:
        return configs
    # fp16 keeps the 32x32x8 tile: LLVM fuses f16 downcasts into v_fma_mix differently
    # per tile shape, which would change the rounding of a few elements.
    q = named_args["q"] if "q" in named_args else kwargs["q"]
    want = 16 if q.dtype == torch.bfloat16 else 32
    return [c for c in configs if c.kwargs.get("matrix_instr_nonkdim") == want]


@triton.jit
def _f32_to_bf16_rne(x):
    # Bit-identical to x.to(tl.bfloat16) (RNE, NaN -> 0x7FFF). Per pair of elements:
    # bfe/add3 round, cmp_o/cndmask NaN fix, one v_perm packing both high halves
    # (LLVM shifts each element down and packs the low halves instead). The s_nop
    # covers the VALU->MFMA operand hazard, which LLVM does not track through asm.
    c_7fff = tl.full(x.shape, 0x7FFF, tl.uint32)
    c_sel = tl.full(x.shape, 0x07060302, tl.uint32)
    c_nan = tl.full(x.shape, 0x7FFF0000, tl.uint32)
    y, _ = tl.inline_asm_elementwise(
        asm="""
        v_bfe_u32 $1, $3, 16, 1
        v_bfe_u32 $2, $4, 16, 1
        v_add3_u32 $1, $3, $1, $5
        v_add3_u32 $2, $4, $2, $5
        v_cmp_o_f32 vcc, $3, $3
        v_cndmask_b32 $1, $9, $1, vcc
        v_cmp_o_f32 vcc, $4, $4
        v_cndmask_b32 $2, $9, $2, vcc
        v_perm_b32 $0, $2, $1, $7
        s_nop 1
        """,
        constraints="=v,=&v,=&v,v,v,s,s,s,s,v,v,~{vcc}",
        args=[x, c_7fff, c_sel, c_nan],
        dtype=(tl.bfloat16, tl.uint32),
        is_pure=True,
        pack=2,
    )
    return y


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=_chunk_fwd_o_opt_vk_configs(),
    key=["H", "K", "V", "BT", "IS_VARLEN"],
    prune_configs_by={"early_config_prune": _chunk_fwd_o_opt_vk_prune},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T", "T_flat"])
def chunk_fwd_kernel_o_opt_vk(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    sequence_ids,
    chunk_ids,
    scale,
    T,
    T_flat,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    H_IS_FP32: tl.constexpr,
    USE_EXP2: tl.constexpr = False,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(sequence_ids + i_t * INDEX_STRIDE).to(tl.int32),
            tl.load(chunk_ids + i_t * INDEX_STRIDE).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    if IS_VARLEN:
        v += ((i_h * T_flat + bos) * V).to(tl.int64)
        o += ((bos * H + i_h) * V).to(tl.int64)
    else:
        v += (((i_b * H + i_h) * T_flat) * V).to(tl.int64)
        o += ((i_b * T * H + i_h) * V).to(tl.int64)
    h += (i_tg * H + i_h).to(tl.int64) * V * K

    if USE_G:
        if IS_VARLEN:
            g += (i_h * T_flat + bos).to(tl.int64)
        else:
            g += ((i_b * H + i_h) * T_flat).to(tl.int64)

    o_i = tl.arange(0, BT)
    o_t = i_t * BT + o_i
    m_t = o_t < T
    # Rows past the sequence end only reach causally masked or unstored outputs, so
    # q/k/g read a clamped in-sequence row (no masks) instead of a bounds-checked
    # zero; v keeps the zero fill (0 * v must stay exact).
    o_r = tl.minimum(o_t, T - 1)
    # The chunk's first row goes into the 64-bit base pointers of q/k (and v/o below),
    # like the block pointers' 64-bit offsets, so the int32 element offsets stay
    # chunk-local for any sequence length.
    q += (i_t * BT).to(tl.int64) * (Hg * K)
    k += (i_t * BT).to(tl.int64) * (Hg * K)
    o_rc = o_r - i_t * BT
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        p_q = q + o_rc[:, None] * (Hg * K) + o_k[None, :]
        p_k = k + o_k[:, None] + o_rc[None, :] * (Hg * K)
        p_h = h + o_v[:, None] * K + o_k[None, :]
        if K % BK == 0:
            b_q = tl.load(p_q)
            b_k = tl.load(p_k)
            if V % BV == 0:
                b_h = tl.load(p_h)
            else:
                b_h = tl.load(p_h, mask=m_v[:, None], other=0)
        else:
            m_k = o_k < K
            b_q = tl.load(p_q, mask=m_k[None, :], other=0)
            b_k = tl.load(p_k, mask=m_k[:, None], other=0)
            b_h = tl.load(p_h, mask=m_v[:, None] & m_k[None, :], other=0)

        # K6 requires matching tl.dot operand dtypes. This handles every
        # supported input/snapshot combination (FP16/BF16 input with
        # BF16/FP32 snapshots); same-dtype casts are eliminated by Triton.
        b_h = b_h.to(b_q.dtype)
        b_o = tl.dot(b_q, tl.trans(b_h), acc=b_o)
        b_A = tl.dot(b_q, b_k, acc=b_A)

    if USE_G:
        b_g = tl.load(g + o_r)
        if USE_EXP2:
            b_o = b_o * tl.math.exp2(b_g)[:, None]
            b_A = b_A * tl.math.exp2(b_g[:, None] - b_g[None, :])
        else:
            b_o = b_o * exp(b_g)[:, None]
            b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    # For stored rows (o_t < T) the causal test alone implies the column is in range.
    b_A = tl.where(o_i[:, None] >= o_i[None, :], b_A, 0)

    v += (i_t * BT).to(tl.int64) * V
    o += (i_t * BT).to(tl.int64) * (H * V)
    p_v = v + o_i[:, None] * V + o_v[None, :]
    p_o = o + o_i[:, None] * (H * V) + o_v[None, :]
    if V % BV == 0:
        m_o = m_t[:, None]
    else:
        m_o = m_t[:, None] & m_v[None, :]
    b_v = tl.load(p_v, mask=m_o, other=0)

    if _BF16_RNE_ASM and b_v.dtype == tl.bfloat16:
        b_p = _f32_to_bf16_rne(b_A)
    else:
        b_p = b_A.to(b_v.dtype)
    # Explicit fma: the contraction LLVM picked for `b_o * scale + dot * scale`.
    b_o = tl.fma(b_o, scale, tl.dot(b_p, b_v) * scale)
    tl.store(p_o, b_o.to(o.dtype.element_ty), mask=m_o)


# gfx942 Gluon version of chunk_fwd_kernel_o_opt_vk for the bf16 varlen K=V=128 BT=64 case.
# Same MFMA (16x16x16 bf16, k_width 4, k order 0..127) and elementwise ops as the Triton
# kernel above, so the output is bit-identical; the explicit layouts let q feed both dots
# from one LDS round trip, store o as full rows (dwordx4) and fit 4 waves per SIMD.
if _GLUON_OK:

    @gluon.jit
    def _bf16_rne_gl(x):
        c_7fff = gl.full(x.shape, 0x7FFF, gl.uint32, x.type.layout)
        c_sel = gl.full(x.shape, 0x07060302, gl.uint32, x.type.layout)
        c_nan = gl.full(x.shape, 0x7FFF0000, gl.uint32, x.type.layout)
        y, _ = gl.inline_asm_elementwise(
            asm="""
            v_bfe_u32 $1, $3, 16, 1
            v_bfe_u32 $2, $4, 16, 1
            v_add3_u32 $1, $3, $1, $5
            v_add3_u32 $2, $4, $2, $5
            v_cmp_o_f32 vcc, $3, $3
            v_cndmask_b32 $1, $9, $1, vcc
            v_cmp_o_f32 vcc, $4, $4
            v_cndmask_b32 $2, $9, $2, vcc
            v_perm_b32 $0, $2, $1, $7
            s_nop 1
            """,
            constraints="=v,=&v,=&v,v,v,s,s,s,s,v,v,~{vcc}",
            args=[x, c_7fff, c_sel, c_nan],
            dtype=(gl.bfloat16, gl.uint32),
            is_pure=True,
            pack=2,
        )
        return y

    @gluon.jit(do_not_specialize=["n_tg"])
    def chunk_fwd_kernel_o_opt_vk_gfx942(
        q,
        k,
        v,
        h,
        g,
        o,
        cu_seqlens,
        sequence_ids,
        chunk_ids,
        scale,
        T_flat,
        n_tg,
        H: gl.constexpr,
        Hg: gl.constexpr,
        INDEX_STRIDE: gl.constexpr,
        NUM_XCDS: gl.constexpr,
        num_warps: gl.constexpr,
    ):
        K: gl.constexpr = 128
        V: gl.constexpr = 128
        BT: gl.constexpr = 64
        BK: gl.constexpr = 64
        blk_q: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])
        blk_k: gl.constexpr = gl.BlockedLayout([8, 1], [8, 8], [1, 4], [0, 1])
        blk_v: gl.constexpr = gl.BlockedLayout([4, 8], [4, 16], [4, 1], [1, 0])
        blk_o: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [4, 1], [1, 0])
        # One MFMA layout (warps along V) for q h^T, q k^T and P v: q feeds both K-loop
        # dots from the same operand registers.
        mma: gl.constexpr = gl.amd.AMDMFMALayout(
            version=3, instr_shape=[16, 16, 16], transposed=True, warps_per_cta=[1, 4]
        )
        a_op: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=4)
        b_op: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=4)

        # WG pid runs on XCD pid % NUM_XCDS: give each XCD a contiguous range of the
        # (chunk, head) list, heads minor, so the GQA heads sharing q/k meet in one L2.
        pid = gl.program_id(0)
        n = n_tg * H
        per_xcd = (n + NUM_XCDS - 1) // NUM_XCDS
        tall = (n - 1) % NUM_XCDS + 1
        xcd = pid % NUM_XCDS
        w = xcd * per_xcd + pid // NUM_XCDS - gl.maximum(xcd - tall, 0)
        i_tg = w // H
        i_h = w % H
        i_n = gl.load(sequence_ids + i_tg * INDEX_STRIDE).to(gl.int32)
        i_t = gl.load(chunk_ids + i_tg * INDEX_STRIDE).to(gl.int32)
        bos = gl.load(cu_seqlens + i_n).to(gl.int32)
        eos = gl.load(cu_seqlens + i_n + 1).to(gl.int32)
        T = eos - bos
        t0 = i_t * BT
        t0_64 = t0.to(gl.int64)

        q_base = q + ((bos * Hg + i_h // (H // Hg)) * K) + t0_64 * (Hg * K)
        k_base = k + ((bos * Hg + i_h // (H // Hg)) * K) + t0_64 * (Hg * K)
        v_base = v + ((i_h * T_flat + bos) * V).to(gl.int64) + t0_64 * V
        o_base = o + ((bos * H + i_h) * V).to(gl.int64) + t0_64 * (H * V)
        h_base = h + (i_tg * H + i_h).to(gl.int64) * (V * K)
        g_base = g + (i_h * T_flat + bos).to(gl.int64)

        # Rows past the sequence end read a clamped in-sequence row for q/k/g (they only
        # reach masked or unstored outputs); v keeps the zero fill.
        rq = gl.arange(0, BT, layout=gl.SliceLayout(1, blk_q))
        cq = gl.arange(0, BK, layout=gl.SliceLayout(0, blk_q))
        rq = gl.minimum(t0 + rq, T - 1) - t0
        rk = gl.arange(0, BK, layout=gl.SliceLayout(1, blk_k))
        ck = gl.arange(0, BT, layout=gl.SliceLayout(0, blk_k))
        ck = gl.minimum(t0 + ck, T - 1) - t0
        rh = gl.arange(0, V, layout=gl.SliceLayout(1, blk_q))
        rv = gl.arange(0, BT, layout=gl.SliceLayout(1, blk_v))
        cv = gl.arange(0, V, layout=gl.SliceLayout(0, blk_v))

        b_o = gl.zeros([BT, V], gl.float32, mma)
        b_A = gl.zeros([BT, BT], gl.float32, mma)
        for i_k in range(K // BK):
            b_q = gl.amd.cdna3.buffer_load(
                q_base, rq[:, None] * (Hg * K) + (i_k * BK + cq)[None, :]
            )
            b_k = gl.amd.cdna3.buffer_load(
                k_base, (i_k * BK + rk)[:, None] + ck[None, :] * (Hg * K)
            )
            b_h = gl.amd.cdna3.buffer_load(h_base, rh[:, None] * K + (i_k * BK + cq)[None, :])
            h_b = gl.convert_layout(gl.permute(b_h, (1, 0)), b_op)
            q_a = gl.convert_layout(b_q, a_op)
            b_o = gl.amd.cdna3.mfma(q_a, h_b, b_o)
            b_A = gl.amd.cdna3.mfma(q_a, gl.convert_layout(b_k, b_op), b_A)

        ro = gl.arange(0, BT, layout=gl.SliceLayout(1, mma))
        co = gl.arange(0, BT, layout=gl.SliceLayout(0, mma))
        g_r = gl.amd.cdna3.buffer_load(g_base, gl.minimum(t0 + ro, T - 1))
        g_c = gl.amd.cdna3.buffer_load(g_base, gl.minimum(t0 + co, T - 1))
        b_o = b_o * gl.exp2(g_r)[:, None]
        b_A = b_A * gl.exp2(g_r[:, None] - g_c[None, :])
        # For stored rows (o_t < T) the causal test alone implies the column is in range.
        b_A = gl.where(ro[:, None] >= co[None, :], b_A, 0.0)

        b_v = gl.amd.cdna3.buffer_load(
            v_base, rv[:, None] * V + cv[None, :], mask=(t0 + rv < T)[:, None], other=0.0
        )
        p_a = gl.convert_layout(_bf16_rne_gl(b_A), a_op)
        b_pv = gl.amd.cdna3.mfma(
            p_a, gl.convert_layout(b_v, b_op), gl.zeros([BT, V], gl.float32, mma)
        )
        b_o = gl.fma(b_o, scale, b_pv * scale)

        out = gl.convert_layout(_bf16_rne_gl(b_o), blk_o)
        ro2 = gl.arange(0, BT, layout=gl.SliceLayout(1, blk_o))
        co2 = gl.arange(0, V, layout=gl.SliceLayout(0, blk_o))
        gl.amd.cdna3.buffer_store(
            out, o_base, ro2[:, None] * (H * V) + co2[None, :], mask=(t0 + ro2 < T)[:, None]
        )


def _use_gfx942_o(q, k, v, o, h, g, cu_seqlens, chunk_size, use_exp2):
    """Shapes served by the gfx942 FlyDSL / Gluon output kernels."""
    return (
        _IS_GFX942
        and cu_seqlens is not None
        and g is not None
        and use_exp2
        and chunk_size == 64
        and q.shape[0] == 1
        and q.shape[-1] == 128
        and v.shape[-1] == 128
        and v.shape[1] % q.shape[2] == 0
        and all(t.dtype == torch.bfloat16 for t in (q, k, v, o, h))
        and g.dtype == torch.float32
        and all(t.is_contiguous() for t in (q, k, v, o, h, g))
    )


@functools.cache
def _flydsl_chunk_o():
    """The FlyDSL gfx942 output launcher, or None without FlyDSL."""
    try:
        from aiter.ops.flydsl.linear_attention_prefill_kernels import (
            gdn_chunk_o_fwd_flydsl,
        )
    except ImportError:
        return None
    return gdn_chunk_o_fwd_flydsl


def chunk_fwd_o_opt_vk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    use_exp2: bool = True,
    num_decodes: int = 0,
    num_decode_tokens: int = 0,
    prefill_metadata: GatedDeltaRulePrefillMetadata | None = None,
) -> torch.Tensor:
    """
    Optimized output forward with h layout [V, K].

    Args:
        q: [B, T, Hg, K]
        k: [B, T, Hg, K]
        v: [B, H, T, V]  (token-major from opt_vk)
        h: [B, NT, H, V, K]  (h layout [V, K])
        g: [B, H, T] FP32 cumulative gate tensor
        scale: float
        cu_seqlens: [N+1]
        chunk_size: int
        use_exp2: when True, interpret g in log2 space

    Returns:
        o: [B, T, H, V]
    """
    B, T, Hg, K = q.shape
    H = v.shape[1]
    T_flat = v.shape[2]
    V = v.shape[-1]
    BT = chunk_size
    # Chunk indices from the ORIGINAL (cache-stable) cu_seqlens + decode ints
    # (cached, no per-forward D2H); the kernel walks pre-sliced prefill data
    # via the rebased cu_seqlens.
    if cu_seqlens is not None:
        if prefill_metadata is not None:
            prefill_metadata.validate(
                cu_seqlens=cu_seqlens,
                chunk_size=BT,
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
                total_prefill_tokens=T,
                num_sequences=len(cu_seqlens) - 1,
            )
            schedule = prefill_metadata.get_chunk_schedule(
                BT,
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
            )
            sequence_ids = schedule.sequence_ids
            chunk_ids = schedule.chunk_ids
            kernel_cu_seqlens = schedule.kernel_cu_seqlens
            index_stride = 1
        else:
            chunk_indices = prepare_chunk_indices(
                cu_seqlens, BT, num_decodes, num_decode_tokens
            )
            flat_chunk_indices = chunk_indices.reshape(-1)
            sequence_ids = flat_chunk_indices
            chunk_ids = flat_chunk_indices[1:]
            kernel_cu_seqlens = prepare_rebased_cu_seqlens(
                cu_seqlens, num_decodes, num_decode_tokens
            )
            index_stride = 2
    else:
        sequence_ids = None
        chunk_ids = None
        kernel_cu_seqlens = None
        index_stride = 1
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(sequence_ids) // index_stride
    if scale is None:
        scale = k.shape[-1] ** -0.5

    # o = v.new_empty(B, T, H, V)

    if _use_gfx942_o(q, k, v, o, h, g, cu_seqlens, chunk_size, use_exp2):
        flydsl_o = _flydsl_chunk_o()
        if flydsl_o is not None:
            # Same bits as chunk_fwd_kernel_o_opt_vk_gfx942, 1.03-1.3x faster.
            return flydsl_o(
                q,
                k,
                v,
                o,
                h,
                g,
                scale,
                kernel_cu_seqlens,
                sequence_ids,
                chunk_ids,
                index_stride,
                NT,
            )
        if _GLUON_OK:
            chunk_fwd_kernel_o_opt_vk_gfx942[(NT * H,)](
                q,
                k,
                v,
                h,
                g,
                o,
                kernel_cu_seqlens,
                sequence_ids,
                chunk_ids,
                scale,
                T_flat,
                NT,
                H=H,
                Hg=Hg,
                INDEX_STRIDE=index_stride,
                NUM_XCDS=get_num_xcds(),
                num_warps=4,
                waves_per_eu=4,
            )
            return o

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    chunk_fwd_kernel_o_opt_vk[grid](
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        o=o,
        cu_seqlens=kernel_cu_seqlens,
        sequence_ids=sequence_ids,
        chunk_ids=chunk_ids,
        scale=scale,
        T=T,
        T_flat=T_flat,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        INDEX_STRIDE=index_stride,
        H_IS_FP32=h.dtype == torch.float32,
        USE_EXP2=use_exp2,
    )
    return o


def chunk_bwd_dv(
    q: torch.Tensor,
    k: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    B, T, H, K, V = *k.shape, do.shape[-1]
    BT = chunk_size
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    # H100 can have larger block size
    if check_shared_mem("hopper", k.device.index):
        CONST_TILING = 128
    elif check_shared_mem():
        CONST_TILING = 64
    else:
        CONST_TILING = 32
    BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
    BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NV = triton.cdiv(V, BV)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    dv = torch.empty_like(do)
    grid = (NV, NT, B * H)
    chunk_bwd_kernel_dv[grid](
        q=q,
        k=k,
        g=g,
        g_gamma=g_gamma,
        do=do,
        dv=dv,
        dh=dh,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )
    return dv


def chunk_bwd_dv_local(
    q: torch.Tensor,
    k: torch.Tensor,
    do: torch.Tensor,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    A: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    B, T, H, K, V = *k.shape, do.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    # H100 can have larger block size
    if check_shared_mem("hopper", k.device.index):
        CONST_TILING = 128
    elif check_shared_mem():
        CONST_TILING = 64
    else:
        CONST_TILING = 32
    BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
    BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dv = torch.empty_like(do)
    grid = (NT, B * H)
    chunk_bwd_kernel_dv_local[grid](
        q=q,
        k=k,
        g=g,
        g_gamma=g_gamma,
        A=A,
        do=do,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )
    return dv


def chunk_bwd_dqkwg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    CONST_TILING = 64 if check_shared_mem() else 32
    BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
    BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)
    NK = triton.cdiv(K, BK)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dg = (
        torch.empty(NK, *g.shape, dtype=torch.float32, device=g.device)
        if g is not None
        else None
    )
    dw = torch.empty_like(w) if w is not None else None

    grid = (NK, NT, B * H)
    chunk_bwd_kernel_dqkwg[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        g_gamma=g_gamma,
        h=h,
        do=do,
        dh=dh,
        dw=dw,
        dq=dq,
        dk=dk,
        dv=dv,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        B=B,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )

    if dg is not None:
        dg = dg.sum(0)
    return dq, dk, dw, dg
