# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Gated Delta Net K5 hidden-state recurrence kernel (@flyc.kernel API).

Serially over the NT chunks of one (sequence, head, BV-wide V block): store the
h snapshot for K6, v_new = u - w @ h, then
h = h * exp(g_last) + k^T @ (v_new * exp(g_last - g_cumsum)).

8 waves per workgroup in two sets of four; wave wt of either set owns token
group wt (GEMM1) / K-row group wt (GEMM2). Every MFMA operand comes from LDS:
  * set 0 runs GEMM1 transposed (b_v^T = h^T w^T, its V tiles permuted so a
    lane's u / v_new columns of a token are contiguous: one 16-byte vector per
    32 V columns, 8 bytes at BV=16), the gate and the gated-v_new scatter, and
    loads u / g one chunk ahead;
  * set 1 stages the k / w panels (loaded one chunk ahead) and copies the bf16
    snapshot out of the h panel as whole [V][K] rows;
  * both run GEMM2 (h += k^T @ gated) for their own 64-K block and write h back
    to the GEMM1 operand panel.
Each SIMD thus pairs an MFMA-heavy wave with a staging wave, and a chunk needs
two barriers. On gfx942 the fp32 -> bf16 RNE runs as integer ops behind a NaN
probe that replays the reference conversion (bit-exact, ``_make_bf16_emitter``).
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _mlir_arith
from flydsl._mlir.dialects import scf as _scf
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.runtime.device import get_rocm_arch

_LOG2E = math.log2(math.e)


def _gview(tensor, base, shape, stride, num_records_bytes=None):
    """Buffer-resource view of ``tensor`` rooted at ELEMENT offset ``base``
    (None = origin), replacing the slot's own memref layout. The innermost mode
    is one vector access: slicing it off with ``None`` gives the copy tile.
    ``num_records_bytes`` (from the tensor origin) makes the hardware drop
    accesses past it instead of using the max-size descriptor."""
    if num_records_bytes is None:
        buf = fx.rocdl.make_buffer_tensor(tensor, max_size=True)
    else:
        buf = fx.rocdl.make_buffer_tensor(tensor, num_records_bytes=num_records_bytes)
    it = fx.get_iter(buf)
    if base is not None:
        it = fx.add_offset(it, base)
    return fx.Tensor(fx.make_view(it, fx.make_layout(shape, stride)))


def _load_vec(atom, tile, width, numeric):
    """Load ``width`` elements from ``tile``; ``atom`` picks buffer_load (global)
    or ds_read (LDS). fly-promote-regmem-to-vectorssa folds the fragment away."""
    frag = fx.make_rmem_tensor(width, numeric)
    fx.copy(atom, tile, frag)
    vec = frag.load()
    return vec[0] if width == 1 else vec


def _store_vec(atom, tile, value, width, numeric):
    """Inverse of ``_load_vec``: store ``value`` into the coordinate ``tile``."""
    frag = fx.make_rmem_tensor(width, numeric)
    frag.store(fx.Vector.from_elements([value], dtype=numeric) if width == 1 else value)
    fx.copy(atom, frag, tile)


def _make_fast_exp(g_is_log2_scaled: bool):
    """``exp(x)`` via ``exp2``, dropping ``* LOG2E`` when ``g`` is already
    log2(e)-prescaled. Raw ``rocdl.exp2`` (untyped, hence the ir_value hop)
    avoids the denormal rescale guard ``fx.exp2``'s math lowering adds."""
    if g_is_log2_scaled:
        return lambda x: fx.Float32(rocdl.exp2(T.f32, x.ir_value()))
    return lambda x: fx.Float32(rocdl.exp2(T.f32, (x * _LOG2E).ir_value()))


# Truncation keeps outputs bit-identical to the HIP/C++ K5 kernel; RNE is closer
# to the fp32 reference but does NOT bit-match HIP.
_BF16_CONVERT_TRUNC_DEFAULT = True


def _make_bf16_converter(trunc: bool):
    """fp32x4 -> bf16x4 converter: ``trunc=True`` keeps the high 16 bits (HIP
    ``float_to_bf16``), else RNE (``v_cvt_pk_bf16_f32`` on gfx950)."""
    if trunc:
        return lambda v: (
            (v.bitcast(fx.Uint32) >> 16).to(fx.Uint16).bitcast(fx.BFloat16)
        )
    return lambda v: v.to(fx.BFloat16)


# v_perm_b32 selector packing the high halves of (src_lo, src_hi) into one word.
_PACK_HI16_SEL = 0x07060302


def _bf16x4_rne_bits(v):
    """RNE fp32x4 -> bf16x4 as integer ops: per element v_bfe + v_add3, one
    v_perm per pair. Exact for finite values and +-inf, NOT for NaN."""
    u = v.bitcast(fx.Uint32)
    r = u + ((u >> 16) & 1) + 0x7FFF
    words = [rocdl.perm_b32(r[i + 1], r[i], _PACK_HI16_SEL) for i in (0, 2)]
    return fx.Vector.from_elements(words, dtype=fx.Uint32).bitcast(fx.BFloat16)


def _make_bf16_emitter(trunc: bool):
    """``emit(vecs, consume, probe=None)`` converts a list of fp32x4 to bf16x4
    exactly like ``_make_bf16_converter`` and hands the result to ``consume``
    (stores only, safe to replay).

    gfx942 has no v_cvt_pk_bf16_f32 and LLVM's RNE expansion costs 5 VALU per
    element for its NaN quieting. Here the integer RNE runs and is consumed
    unconditionally; a v_pk_fma chain over ``probe`` (default ``vecs``; any
    vector whose NaN-freeness implies theirs) flags NaN (inf*0 / inf-inf only add
    false positives), and only waves holding one replay ``consume`` with the
    reference conversion. No branch splits the fast path, so it schedules
    freely against the surrounding MFMAs."""
    one = _make_bf16_converter(trunc)
    if trunc or get_rocm_arch().startswith("gfx95"):

        def emit_plain(vecs, consume, probe=None):
            consume([one(v) for v in vecs])

        return emit_plain

    def emit(vecs, consume, probe=None):
        consume([_bf16x4_rne_bits(v) for v in vecs])
        probe = vecs if probe is None else probe
        acc = probe[0].shuffle(probe[0], [0, 1]) + probe[0].shuffle(probe[0], [2, 3])
        for v in probe[1:]:
            acc = fx.fma(v.shuffle(v, [0, 1]), v.shuffle(v, [2, 3]), acc)
        has_nan = _mlir_arith.cmpf(
            _mlir_arith.CmpFPredicate.UNO, acc[0].ir_value(), acc[1].ir_value()
        )
        if_op = _scf.IfOp(has_nan, [], has_else=False)
        with ir.InsertionPoint(if_op.then_block):
            consume([one(v) for v in vecs])
            _scf.YieldOp([])

    return emit


def _make_bf16_values(trunc: bool):
    """``cvt(vecs) -> bf16x4 list`` for values that stay in registers: the
    integer RNE, or -- when any lane of the wave probes NaN -- the reference
    conversion for the whole wave (both agree on every non-NaN element), behind
    a wave-uniform branch so the fast path carries only the probe (a per-lane
    replay of a short store gets if-converted into selects that always run)."""
    one = _make_bf16_converter(trunc)
    if trunc or get_rocm_arch().startswith("gfx95"):
        return lambda vecs: [one(v) for v in vecs]

    def cvt(vecs):
        fast = _concat([_bf16x4_rne_bits(v) for v in vecs])
        acc = vecs[0].shuffle(vecs[0], [0, 1]) + vecs[0].shuffle(vecs[0], [2, 3])
        for v in vecs[1:]:
            acc = fx.fma(v.shuffle(v, [0, 1]), v.shuffle(v, [2, 3]), acc)
        has_nan = _mlir_arith.cmpf(
            _mlir_arith.CmpFPredicate.UNO, acc[0].ir_value(), acc[1].ir_value()
        )
        mask = rocdl.ballot(T.i64, has_nan)
        any_nan = _mlir_arith.cmpi(
            _mlir_arith.CmpIPredicate.ne, mask, fx.Int64(0).ir_value()
        )
        if_op = _scf.IfOp(any_nan, [fast.ir_value().type], has_else=True)
        with ir.InsertionPoint(if_op.then_block):
            _scf.YieldOp([_concat([one(v) for v in vecs]).ir_value()])
        with ir.InsertionPoint(if_op.else_block):
            _scf.YieldOp([fast.ir_value()])
        res = fx.Vector(if_op.results[0], (4 * len(vecs),), fx.BFloat16)
        return _split(res, 4)

    return cvt


def _concat(vecs):
    """Concatenate 1-D vectors of one dtype (scf.for state is one value each)."""
    out = vecs[0]
    for v in vecs[1:]:
        out = out.shuffle(v, list(range(out.numel + v.numel)))
    return out


def _split(vec, width):
    """Inverse of ``_concat`` for equal ``width`` parts."""
    return [
        vec.shuffle(vec, list(range(i, i + width))) for i in range(0, vec.numel, width)
    ]


def compile_chunk_gated_delta_h_opt(
    *,
    K: int,
    V: int,
    BT: int = 64,
    BV: int = 32,
    H: int,
    Hg: int,
    USE_G: bool = True,
    USE_GK: bool = False,
    USE_INITIAL_STATE: bool = True,
    STORE_FINAL_STATE: bool = True,
    SAVE_NEW_VALUE: bool = True,
    IS_VARLEN: bool = True,
    WU_CONTIGUOUS: bool = True,
    STATE_DTYPE_BF16: bool = False,
    SNAPSHOT_DTYPE_BF16: bool = True,
    G_IS_LOG2_SCALED: bool = False,
    USE_STATE_INDICES: bool = False,
    SCHED_GFX942: bool = False,
    G_HEAD_MAJOR: bool = False,
    BF16_CONVERT_TRUNC: bool = _BF16_CONVERT_TRUNC_DEFAULT,
):
    """Compile the GDN K5 kernel into the @flyc.jit launcher below.

    ``STATE_DTYPE_BF16`` puts ``h0`` / ``ht`` in bf16 (promote on load, demote
    on store); the f32 accumulator and the LDS layouts are unchanged.

    ``SNAPSHOT_DTYPE_BF16=False`` stores the f32 accumulator as the snapshot.
    """
    # BT=64 is baked into the wave mapping (4 waves x 16 tokens / K rows) and
    # the LDS layouts are validated at K=V=128.
    assert BT == 64, f"chunk_gated_delta_h_opt only supports BT=64, got BT={BT}"
    assert K == 128, f"chunk_gated_delta_h_opt only supports K=128, got K={K}"
    assert BV % 16 == 0, f"BV must be a multiple of the MFMA N of 16, got BV={BV}"
    NUM_K_BLOCKS = K // 64
    K_TILES = K // 16  # GEMM1 contraction tiles
    BT_TILES = BT // 16  # GEMM2 contraction tiles

    # ``_gview`` re-describes shape/stride, so only the memref ELEMENT TYPE
    # comes from the tensor: placeholders for unused slots must match dtypes.

    _fast_exp = _make_fast_exp(G_IS_LOG2_SCALED)
    _emit_bf16 = _make_bf16_emitter(BF16_CONVERT_TRUNC)
    _bf16_values = _make_bf16_values(BF16_CONVERT_TRUNC)

    WARP_SIZE = 64
    N_REPEAT = BV // 16
    NUM_WARPS = 8  # two sets of 4 waves; set s runs GEMM2 for 64-K block s
    # k panel row-bit-4..5 swizzle and k staging form, picked per BV (layout
    # only -- outputs do not depend on them): S<2,3,7> keeps the b32 pair store
    # and the b64 quad store conflict free; at BV=16 HIP's S<2,2,8> measured
    # faster, at BV=32 the quad store.
    KP_SWZ_HI = (2, 3, 7) if BV >= 32 else (2, 2, 8)
    QUAD_K_STORES = BV == 32
    BLOCK_THREADS = NUM_WARPS * WARP_SIZE

    # k panels, one [64 K-rows][BT tokens] per 64-K block: b128 loads + b16x2
    # pair (or, at BV=32, b64 4-token) scatter, so GEMM2's A frag is a b64.
    LDS_KP_PANEL_ELEMS = 64 * BT
    LDS_KP_ELEMS = NUM_K_BLOCKS * LDS_KP_PANEL_ELEMS
    # h_state as GEMM1's A operand: cell (k_group G, v) = 4 consecutive K of one
    # V column, at G*BV + (v ^ (((v >> 4) & 3) << 2) ^ ((G >> 1) & 15)); the
    # XORs keep the (V-permuted) MFMA operand read, the accumulator write and
    # the [V][K] snapshot copy-out (16 lanes of one V row over 16 k_group
    # pairs) all bank-conflict free. The 16-block XOR is the identity at BV=16.
    HP_CELLS = (K // 4) * BV
    # gated v_new as GEMM2's B operand: cell (token_group, v) = 4 consecutive
    # tokens of one V column; v is XORed with token_group & 3 and with its
    # 16-block index (bits 2..3) so the 2-byte scatter from GEMM1's
    # token-per-lane layout spreads over all banks.
    GV_CELLS = (BT // 4) * BV

    # w as GEMM1's B operand, one [16 tokens][K] panel per token group (only
    # that group's waves touch it): cell (token r, k_group G) at
    # r*(K/4) + (G ^ r), so the 16 tokens of one fragment read hit 16 banks.
    WP_CELLS = 4 * 16 * (K // 4)

    @fx.struct
    class SharedStorage:
        kp: fx.Array[fx.BFloat16, LDS_KP_ELEMS, 16]
        wp: fx.Array[fx.BFloat16, WP_CELLS * 4, 16]
        hp: fx.Array[fx.BFloat16, HP_CELLS * 4, 16]
        gv: fx.Array[fx.BFloat16, GV_CELLS * 4, 16]

    LOAD_VEC_WIDTH = 8  # 8 bf16 = 16 bytes = buffer_load_dwordx4

    @flyc.kernel(name="chunk_gdn_fwd_h_flydsl_opt")
    def gdn_h_kernel(
        k_tensor: fx.Tensor,
        v_tensor: fx.Tensor,
        w_tensor: fx.Tensor,
        v_new_tensor: fx.Tensor,
        g_tensor: fx.Tensor,
        gk_tensor: fx.Tensor,
        h_tensor: fx.Tensor,
        h0_tensor: fx.Tensor,
        ht_tensor: fx.Tensor,
        cu_seqlens_tensor: fx.Tensor,
        chunk_offsets_tensor: fx.Tensor,
        state_indices_tensor: fx.Tensor,
        T_val: fx.Int32,
        T_flat: fx.Int32,
        # Only bounds the cu_seqlens / chunk_offsets / state_indices views; the
        # sequence count itself is carried by the grid.y extent.
        N_val: fx.Int32,
    ):
        i_v = fx.block_idx.x
        i_nh = fx.block_idx.y
        i_n = i_nh // H
        i_h = i_nh % H

        cp_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        cp_f32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        cp_bf16x4 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.BFloat16)
        cp_bf16x8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)

        # State-pool gather: the slot is ``state_indices[i_n]`` into a
        # [pool_size, H, V, K] pool. Only h0 / ht use it; the snapshot is dense.
        if const_expr(USE_STATE_INDICES):
            si_view = _gview(state_indices_tensor, None, (N_val, 1), (1, 1))
            state_n = _load_vec(cp_i32, fx.slice(si_view, (i_n, None)), 1, fx.Int32)
        else:
            state_n = i_n
        state_nh = state_n * H + i_h

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        wt = wid % 4  # token / K-row group
        ws = wid // 4  # wave set
        lane = tid % WARP_SIZE
        # MFMA lane split: lane_n is the 16-wide row/col index, lane_q the
        # 4-deep k-group (A/B operands) or row-group (C) index.
        lane_n = lane % 16
        lane_q = lane // 16

        # h0/ht element type follows the compile-time flag. The accesses are 4
        # contiguous K, so the copy atom is sized to match (b64 bf16, b128 f32).
        state_num = fx.BFloat16 if STATE_DTYPE_BF16 else fx.Float32
        cp_state_x4 = fx.make_copy_atom(
            fx.rocdl.BufferCopy64b() if STATE_DTYPE_BF16 else fx.rocdl.BufferCopy128b(),
            state_num,
        )
        snap_num = fx.BFloat16 if SNAPSHOT_DTYPE_BF16 else fx.Float32
        cp_snapshot_x4 = fx.make_copy_atom(
            (
                fx.rocdl.BufferCopy64b()
                if SNAPSHOT_DTYPE_BF16
                else fx.rocdl.BufferCopy128b()
            ),
            snap_num,
        )

        if const_expr(IS_VARLEN):
            cu_view = _gview(cu_seqlens_tensor, None, (N_val + 1, 1), (1, 1))
            co_view = _gview(chunk_offsets_tensor, None, (N_val, 1), (1, 1))

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        sHP = lds.hp.view(fx.make_layout((HP_CELLS, 4), (4, 1)))
        sWP = lds.wp.view(fx.make_layout((WP_CELLS, 4), (4, 1)))
        sGV4 = lds.gv.view(fx.make_layout((GV_CELLS, 4), (4, 1)))
        sGV1 = lds.gv.view(fx.make_layout((GV_CELLS * 4, 1), (1, 1)))

        # GEMM2 A -- k panels as (64, BT), one panel being k^T of a 64-K block:
        # [64][BT] row-major + KP_SWZ_HI + S<4,2,4>. Two swizzles because the
        # k store (K-row bits 3..5 vary across a wave) and the MFMA A read
        # (bits 0..3) must both stay conflict-free: S<4,2,4> spreads row bits
        # 0..3 over the 4-token groups, S<2,3,7> row bits 4..5 over group bits
        # 1..2 (HIP's rotating pair S<2,2,8> leaves the b32 pair store 2-way
        # and the b64 quad store 4-way conflicted).
        def _k_panel_view(kb, group):
            """k panel ``kb`` as (64, (group, BT/group)): same addresses either
            way -- group=4 is the MFMA A operand, group=2 the store pair."""
            return fx.make_view(
                lds.kp.ptr + kb * LDS_KP_PANEL_ELEMS,
                fx.make_composed_layout(
                    fx.static(fx.SwizzleType.get(4, 2, 4)),
                    fx.make_composed_layout(
                        fx.static(fx.SwizzleType.get(*KP_SWZ_HI)),
                        fx.make_layout((64, (group, BT // group)), (BT, (1, group))),
                    ),
                ),
            )

        cp_lds_x4 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)
        cp_lds_x2 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.BFloat16)
        cp_lds_x1 = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)

        def _lds_read_x4(tile):
            return _load_vec(cp_lds_x4, tile, 4, fx.BFloat16)

        def _lds_write_x4(tile, vec4):
            _store_vec(cp_lds_x4, tile, vec4, 4, fx.BFloat16)

        # 16x16x16 bf16 MFMA, lane l: A[l%16][(l//16)*4 + i], B[l%16][(l//16)*4
        # + i] (B indexed (N, K)), C[(l//16)*4 + i][l%16].
        def _mfma(a_bf16x4, b_bf16x4, c_f32x4):
            return fx.Vector(
                rocdl.mfma_f32_16x16x16bf16_1k(
                    T.f32x4,
                    [
                        a_bf16x4.bitcast(fx.Int16),
                        b_bf16x4.bitcast(fx.Int16),
                        c_f32x4,
                        0,
                        0,
                        0,
                    ],
                )
            )

        if const_expr(IS_VARLEN):
            bos = _load_vec(cp_i32, fx.slice(cu_view, (i_n, None)), 1, fx.Int32)
            eos = _load_vec(cp_i32, fx.slice(cu_view, (i_n + 1, None)), 1, fx.Int32)
            T_local = eos - bos
            NT = (T_local + (BT - 1)) // BT
            boh = _load_vec(cp_i32, fx.slice(co_view, (i_n, None)), 1, fx.Int32)
        else:
            bos = i_n * T_val
            T_local = T_val
            NT = (T_local + (BT - 1)) // BT
            boh = i_n * NT

        # Rows past the sequence end clamp to 0 rather than being masked -- with
        # max_size descriptors that is what keeps w / k / u in range.
        def _clamp_row(row):
            return (row < T_local).select(row, 0)

        # -- Global tensor views -- bases stay i64 (snapshot tensors can exceed
        # 2^31 elements); the per-chunk coordinates fit in i32.
        i_n64 = fx.Int64(i_n)
        i_h64 = fx.Int64(i_h)
        bos64 = fx.Int64(bos)
        boh64 = fx.Int64(boh)
        t_flat64 = fx.Int64(T_flat)

        VEC = LOAD_VEC_WIDTH

        # h: [B, NT, H, V, K] (VK) -- base = (boh*H + i_h) * V * K; one access is
        # the 4 consecutive K a GEMM2 accumulator lane holds.
        h_view = _gview(
            h_tensor,
            (boh64 * H + i_h64) * (V * K),
            (NT, V, K // 4, 4),
            (H * V * K, K, 4, 1),
        )
        h8_view = _gview(
            h_tensor,
            (boh64 * H + i_h64) * (V * K),
            (NT, V, K // 8, 8),
            (H * V * K, K, 8, 1),
        )

        # k: [B, T, Hg, K] -- base = (bos*Hg + i_h//(H//Hg)) * K
        gqa_ratio = H // Hg
        k_view = _gview(
            k_tensor,
            (bos64 * Hg + fx.Int64(i_h // gqa_ratio)) * K,
            (T_local, K // VEC, VEC),
            (Hg * K, VEC, 1),
        )

        if const_expr(WU_CONTIGUOUS):
            if const_expr(IS_VARLEN):
                v_base = (i_h64 * t_flat64 + bos64) * V
                w_base = (i_h64 * t_flat64 + bos64) * K
            else:
                v_base = ((i_n64 * H + i_h64) * t_flat64) * V
                w_base = ((i_n64 * H + i_h64) * t_flat64) * K
            stride_v = V
            stride_w = K
        else:
            v_base = (bos64 * H + i_h64) * V
            w_base = (bos64 * H + i_h64) * K
            stride_v = H * V
            stride_w = H * K
        # w / u / v_new are accessed as the 4 consecutive K (w) or V (u, v_new)
        # of one token that a GEMM1 fragment / accumulator lane holds.
        w_view = _gview(w_tensor, w_base, (T_local, K // VEC, VEC), (stride_w, VEC, 1))
        u_view = _gview(v_tensor, v_base, (T_local, V // 4, 4), (stride_v, 4, 1))
        u8_view = _gview(v_tensor, v_base, (T_local, V // 8, 8), (stride_v, 8, 1))

        if const_expr(IS_VARLEN):
            vn_base = (i_h64 * t_flat64 + bos64) * V
        else:
            vn_base = ((i_n64 * H + i_h64) * t_flat64) * V
        # Bounded at this sequence's last token: padded-token stores are dropped
        # by the buffer range check instead of an exec-mask branch.
        vn_view = _gview(
            v_new_tensor,
            vn_base,
            (T_local, V // 4, 4),
            (V, 4, 1),
            num_records_bytes=(vn_base + fx.Int64(T_local) * V) * 2,
        )
        vn8_view = _gview(
            v_new_tensor,
            vn_base,
            (T_local, V // 8, 8),
            (V, 8, 1),
            num_records_bytes=(vn_base + fx.Int64(T_local) * V) * 2,
        )

        # h0/ht: the [V, K] state slot for this (state, head), K split into the
        # 4 contiguous elements of one state vector access.
        state_slot_base = fx.Int64(state_nh) * (V * K)
        if const_expr(USE_INITIAL_STATE):
            h0_view = _gview(h0_tensor, state_slot_base, (V, K // 4, 4), (K, 4, 1))
        if const_expr(STORE_FINAL_STATE):
            ht_view = _gview(ht_tensor, state_slot_base, (V, K // 4, 4), (K, 4, 1))

        # g strides (g_stride_h, g_stride_t): head-major [B, H, T_flat] is
        # (T_flat, 1), token-major [B, T_flat, H] is (1, H). varlen flattens to
        # B==1 with a global token, so bos folds into the base.
        if const_expr(USE_G):
            if const_expr(G_HEAD_MAJOR):
                g_stride_h = t_flat64
                g_stride_t = 1
            else:
                g_stride_h = 1
                g_stride_t = H
            if const_expr(IS_VARLEN):
                g_sh_base = i_h64 * g_stride_h + bos64 * g_stride_t
            else:
                g_sh_base = i_n64 * H * t_flat64 + i_h64 * g_stride_h
            g_view = _gview(g_tensor, g_sh_base, (T_local, 1), (g_stride_t, 1))

        # gk: [B, T, H, K] token-major; the last token is a coordinate, so the
        # view hoists out of the chunk loop.
        if const_expr(USE_GK):
            gk_view = _gview(
                gk_tensor,
                bos64 * (H * K) + i_h64 * K,
                (T_local, K, 1),
                (H * K, 1, 1),
            )

        # Per-lane coordinates. GEMM1 runs transposed (b_v^T = h^T w^T): lane
        # (q, n) of token group wt owns token wt*16+n and, in V tile mt, V
        # columns q*VW + 4*mt + [0,4) with VW = BV/4, i.e. VW contiguous columns
        # per token -- u / v_new move as BV/32 dwordx4 (one dwordx2 at BV=16)
        # instead of BV/16 dwordx2. Tile row r (A operand lane n = r) is V
        # column (r // 4)*VW + 4*mt + r % 4. The permutation only regroups the
        # independent output columns, every accumulator keeps its K order.
        # GEMM2 keeps K rows split across groups: lane (q, n) owns K = kb*64 +
        # wt*16 + 4q + [0,4) of V column nr*16 + n.
        tok_loc = wt * 16 + lane_n
        kgrp = wt * 4 + lane_q  # this lane's k_group inside a 64-K block
        VW = 4 * N_REPEAT
        uv_grp = i_v * (BV // 4) + lane_q  # BV=16: the lane's 4-wide V group
        uv8_grp = i_v * (BV // 8) + lane_q * (VW // 8)  # BV>=32: first 8-wide group
        g1_v = (lane_n // 4) * VW + lane_n % 4  # + 4*mt: GEMM1 A row's V column
        # w panel of this token group; GEMM1 B read of token lane_n.
        wp_base = wt * 16 * (K // 4)
        wp_r_cell = [
            wp_base + lane_n * (K // 4) + ((kt * 4 + lane_q) ^ lane_n)
            for kt in range(K_TILES)
        ]
        # gv cell (token group tg, V column v) at tg*BV + (v ^ (tg & 3) ^
        # (((v >> 4) & 3) << 2)); GEMM2's B read of V column nr*16 + n.
        gv_r_cells = [
            lane_q * BV + nr * 16 + ((lane_n ^ lane_q) ^ (4 * (nr & 3)))
            for nr in range(N_REPEAT)
        ]  # + kt*4*BV
        gv_tg = wt * 4 + lane_n // 4
        k_vec_group_pf = lane & 7
        k_row_base_pf = k_vec_group_pf * 8
        k_pair_col_pf = wt * 8 + (lane >> 3)
        k_t0_pf = k_pair_col_pf * 2
        k_t1_pf = k_t0_pf + 1
        # Quad k staging (QUAD_K_STORES): wave wt owns 64-K block wt // 2 and
        # token quads (wt % 2)*8 + lane // 8 (tokens 4*quad + [0,4)); lane % 8
        # picks the 8-K group, so every dwordx4 load row is 128 contiguous bytes
        # and every K row of the quad goes out as one b64 4-token group.
        kq_oct = lane & 7
        kq_quad = (wt % 2) * 8 + (lane >> 3)
        kq_row0 = (wt // 2) * 64 + kq_oct * 8
        kq_col = (wt // 2) * 8 + kq_oct
        H_ACC_ELEMS = N_REPEAT * 4

        # The [V, K] state cell shared by the h0 load and the ht store.
        def _state_coord(kb, slot):
            return i_v * BV + slot * 16 + lane_n, kb * 16 + kgrp

        # One chunk loop per wave set; ``role`` is the set and also the 64-K
        # block this wave accumulates in GEMM2.
        def _run(role):
            gemm1 = role == 0
            kb = role
            sK = _k_panel_view(kb, 4)
            sKw = [_k_panel_view(j, 2) for j in range(NUM_K_BLOCKS)]
            # Both 64-K panels as one (K, (4, BT/4)) view for the quad store:
            # panel kb holds K rows kb*64 + [0,64) (the swizzles only touch row
            # bits 0..5).
            sKq = fx.make_view(
                lds.kp.ptr,
                fx.make_composed_layout(
                    fx.static(fx.SwizzleType.get(4, 2, 4)),
                    fx.make_composed_layout(
                        fx.static(fx.SwizzleType.get(*KP_SWZ_HI)),
                        fx.make_layout((K, (4, BT // 4)), (BT, (1, 4))),
                    ),
                ),
            )
            # hp cells (G, v) (layout at HP_CELLS): write G = kb*16 + kgrp, read
            # G = kt*4 + lane_q; (G >> 1) & 15 folds to per-lane constants.
            def _hp_v(v):
                return v ^ (((v >> 4) & 3) << 2)

            hp_w_cells = [
                (kb * 16 + kgrp) * BV
                + nr * 16
                + ((lane_n ^ ((kb * 8 + kgrp // 2) & 15)) ^ (4 * (nr & 3)))
                for nr in range(N_REPEAT)
            ]
            hp_r_cells = [
                [
                    (kt * 4 + lane_q) * BV
                    + (_hp_v(g1_v + 4 * mt) ^ ((kt * 2 + lane_q // 2) & 15))
                    for mt in range(N_REPEAT)
                ]
                for kt in range(K_TILES)
            ]

            # Gated-v_new scatter: element (token, V column q*VW + 4*mt + j).
            def _gv_w_cell(mt, j):
                v = lane_q * VW + 4 * mt + j
                vs = (v ^ (lane_n // 4)) ^ (((v >> 4) & 3) << 2)
                return (gv_tg * BV + vs) * 4 + lane_n % 4

            gv_w_cells = [
                [_gv_w_cell(mt, j) for j in range(4)] for mt in range(N_REPEAT)
            ]
            # w loads: token 4j + lane_q of the group, 8 K at 8*lane_n.
            w_tok = [j * 4 + lane_q for j in range(4)]
            wp_w_cell = [
                [
                    wp_base + w_tok[j] * (K // 4) + ((2 * lane_n + h) ^ w_tok[j])
                    for h in range(2)
                ]
                for j in range(4)
            ]
            # Snapshot copy-out: lane (row, 8 K at 8*lane_n) reads k_groups
            # 2*lane_n, 2*lane_n + 1 of that V row; 16 rows per pass.
            snap_row = [s * 16 + wt * 4 + lane // 16 for s in range(N_REPEAT)]
            snap_cell = [
                [
                    (2 * lane_n + h) * BV + ((snap_row[s] ^ (4 * (s & 3))) ^ lane_n)
                    for h in range(2)
                ]
                for s in range(N_REPEAT)
            ]

            # Scatter the token pair (2*pc, 2*pc+1) of K-row ``row`` into panel
            # ``j``, through the swizzled layout the GEMM2 A read uses.
            def _k_panel_store_pair(j, row, pc, v0, v1):
                _store_vec(
                    cp_lds_x2,
                    fx.slice(sKw[j], (row, (None, pc))),
                    fx.Vector.from_elements([v0, v1], dtype=fx.BFloat16),
                    2,
                    fx.BFloat16,
                )

            h_acc = [fx.Vector.filled((4,), 0.0, fx.Float32) for _ in range(N_REPEAT)]
            # h0 is [V, K], so 4 consecutive K are one buffer_load_dwordx4.
            if const_expr(USE_INITIAL_STATE):
                for nr in range_constexpr(N_REPEAT):
                    h0_col, h0_kgroup = _state_coord(kb, nr)
                    loaded_vec = _load_vec(
                        cp_state_x4,
                        fx.slice(h0_view, (h0_col, h0_kgroup, None)),
                        4,
                        state_num,
                    )
                    if const_expr(STATE_DTYPE_BF16):
                        loaded_vec = loaded_vec.to(fx.Float32)
                    h_acc[nr] = h_acc[nr] + loaded_vec

            # -- Per-chunk operand loads. Each is issued one chunk ahead and
            # rides the loop-carried state, so a whole chunk-step hides it.
            def _load_k_pair(chunk_i32):
                """Token pair (t0, t1) x 8 K per 64-K block, for the kp scatter."""
                safe_t0 = _clamp_row(chunk_i32 * BT + k_t0_pf)
                safe_t1 = _clamp_row(chunk_i32 * BT + k_t1_pf)
                parts = []
                for j in range_constexpr(NUM_K_BLOCKS):
                    k_vec_col = j * 8 + k_vec_group_pf
                    parts.append(
                        _load_vec(
                            cp_bf16x8,
                            fx.slice(k_view, (safe_t0, k_vec_col, None)),
                            VEC,
                            fx.BFloat16,
                        )
                    )
                    parts.append(
                        _load_vec(
                            cp_bf16x8,
                            fx.slice(k_view, (safe_t1, k_vec_col, None)),
                            VEC,
                            fx.BFloat16,
                        )
                    )
                return _concat(parts)

            def _load_k_quad(chunk_i32):
                """Tokens 4*quad + [0,4) x the lane's 8 K, for the quad store."""
                return _concat(
                    [
                        _load_vec(
                            cp_bf16x8,
                            fx.slice(
                                k_view,
                                (_clamp_row(chunk_i32 * BT + kq_quad * 4 + d), kq_col, None),
                            ),
                            VEC,
                            fx.BFloat16,
                        )
                        for d in range(4)
                    ]
                )

            def _store_k_quad(k_vec):
                parts = _split(k_vec, VEC)
                for i in range_constexpr(VEC):
                    _lds_write_x4(
                        fx.slice(sKq, (kq_row0 + i, (None, kq_quad))),
                        fx.Vector.from_elements(
                            [parts[d][i] for d in range(4)], dtype=fx.BFloat16
                        ),
                    )

            def _store_k_pair(k_vec):
                parts = _split(k_vec, VEC)
                for j in range_constexpr(NUM_K_BLOCKS):
                    kvec_t0, kvec_t1 = parts[2 * j], parts[2 * j + 1]
                    for i in range_constexpr(VEC):
                        _k_panel_store_pair(
                            j, k_row_base_pf + i, k_pair_col_pf, kvec_t0[i], kvec_t1[i]
                        )

            _load_k = _load_k_quad if QUAD_K_STORES else _load_k_pair
            _store_k = _store_k_quad if QUAD_K_STORES else _store_k_pair

            def _load_w(chunk_i32):
                """The token group's w rows, 4 rows x 256 B per dwordx4."""
                parts = []
                for j in range_constexpr(4):
                    row = _clamp_row(chunk_i32 * BT + wt * 16 + w_tok[j])
                    parts.append(
                        _load_vec(
                            cp_bf16x8,
                            fx.slice(w_view, (row, lane_n, None)),
                            VEC,
                            fx.BFloat16,
                        )
                    )
                return _concat(parts)

            def _store_w(w_vec):
                parts = _split(w_vec, VEC)
                for j in range_constexpr(4):
                    for h in range_constexpr(2):
                        _lds_write_x4(
                            fx.slice(sWP, (wp_w_cell[j][h], None)),
                            parts[j].shuffle(
                                parts[j], [4 * h, 4 * h + 1, 4 * h + 2, 4 * h + 3]
                            ),
                        )

            # u for set 0 (dummy for set 1); g = (g[token], g[last token]),
            # set 1 only needs the latter for the decay.
            def _load_ug(chunk_i32):
                row = _clamp_row(chunk_i32 * BT + tok_loc)
                if const_expr(gemm1 and N_REPEAT == 1):
                    u_vec = _load_vec(
                        cp_bf16x4, fx.slice(u_view, (row, uv_grp, None)), 4, fx.BFloat16
                    )
                elif const_expr(gemm1):
                    u_vec = _concat(
                        [
                            _load_vec(
                                cp_bf16x8,
                                fx.slice(u8_view, (row, uv8_grp + c, None)),
                                8,
                                fx.BFloat16,
                            )
                            for c in range_constexpr(VW // 8)
                        ]
                    )
                else:
                    u_vec = fx.Vector.filled((2,), 0.0, fx.BFloat16)
                if const_expr(USE_G):
                    chunk_end = (chunk_i32 + 1) * BT
                    last_row = (chunk_end < T_local).select(chunk_end, T_local) - 1
                    g_last_v = _load_vec(
                        cp_f32, fx.slice(g_view, (last_row, None)), 1, fx.Float32
                    )
                    if const_expr(gemm1):
                        g_tok_v = _load_vec(
                            cp_f32, fx.slice(g_view, (row, None)), 1, fx.Float32
                        )
                    else:
                        g_tok_v = g_last_v
                    g_vec = fx.Vector.from_elements(
                        [g_tok_v, g_last_v], dtype=fx.Float32
                    )
                else:
                    g_vec = fx.Vector.filled((2,), 0.0, fx.Float32)
                return u_vec, g_vec

            def _store_hp(h_bf16):
                for nr in range_constexpr(N_REPEAT):
                    _lds_write_x4(
                        fx.slice(sHP, (hp_w_cells[nr], None)), h_bf16[nr]
                    )

            # h -> GEMM1 operand panel, every wave its own K rows. At BV=16 the
            # per-lane replay of the 4-value store is short enough to be
            # if-converted into always-run selects, so it takes the wave-
            # uniform branch instead (which costs a probe/ballot round trip at
            # larger BV, where the per-lane replay is a real skip branch).
            def _stage_h():
                if const_expr(N_REPEAT == 1):
                    _store_hp(_bf16_values(list(h_acc)))
                else:
                    _emit_bf16(list(h_acc), _store_hp)

            c_zero = fx.Int64(0)
            c_one = fx.Int64(1)
            nt_idx = fx.Int64(NT)

            # PROLOGUE: chunk 0's operands under a block-uniform NT>0 guard --
            # an empty varlen sequence has bos == T_flat, so its clamped
            # addresses would run past the input, and the loop runs 0 times.
            has_work = NT > 0
            k_n = 2 if gemm1 else NUM_K_BLOCKS * 2 * VEC
            u_n = N_REPEAT * 4 if gemm1 else 2
            k_pf = fx.Vector.filled((k_n,), 0.0, fx.BFloat16)
            u_pf = fx.Vector.filled((u_n,), 0.0, fx.BFloat16)
            g_pf = fx.Vector.filled((2,), 0.0, fx.Float32)
            if has_work:
                if const_expr(not gemm1):
                    _store_w(_load_w(fx.Int32(0)))
                    k_pf = _load_k(fx.Int32(0))
                u_pf, g_pf = _load_ug(fx.Int32(0))
            _stage_h()

            # Loop-carried state: scf.for wants plain values, so the
            # accumulators enter and leave the body as one flat vector.
            # Iteration i finds h_i and w_i staged in LDS and k_i / u_i / g_i in
            # registers, and stages h_{i+1} / w_{i+1} right behind its GEMM2.
            for i_t, state in range(
                c_zero, nt_idx, c_one, init=[_concat(h_acc), k_pf, u_pf, g_pf]
            ):
                h_in = _split(fx.Vector(state[0], (H_ACC_ELEMS,), fx.Float32), 4)
                for nr in range_constexpr(N_REPEAT):
                    h_acc[nr] = h_in[nr]
                k_cur = fx.Vector(state[1], (k_n,), fx.BFloat16)
                u_cur = _split(fx.Vector(state[2], (u_n,), fx.BFloat16), 4)
                g_cur = fx.Vector(state[3], (2,), fx.Float32)
                # ``i_t`` is the raw scf.for induction variable (untyped i64)
                # and must be wrapped before any arithmetic.
                i_t_i32 = fx.Int32(i_t)
                next_i_t = i_t_i32 + 1

                # RAW: GEMM1 reads every wave's h rows and the w panel. Also the
                # WAR fence for kp / gv: all waves are past the previous GEMM2.
                gpu.barrier()

                # Loads before stores: the in-order vmcnt makes any later wait
                # on a load also wait on the stores issued ahead of it.
                if const_expr(not gemm1):
                    w_nx = _load_w(next_i_t)
                    _store_k(k_cur)
                    k_nx = _load_k(next_i_t)
                    if const_expr(SNAPSHOT_DTYPE_BF16):
                        # Whole [V][K] rows out of the h panel, 1 KB per dwordx4.
                        for sn in range_constexpr(N_REPEAT):
                            lo = _lds_read_x4(fx.slice(sHP, (snap_cell[sn][0], None)))
                            hi = _lds_read_x4(fx.slice(sHP, (snap_cell[sn][1], None)))
                            _store_vec(
                                cp_bf16x8,
                                fx.slice(
                                    h8_view,
                                    (i_t_i32, i_v * BV + snap_row[sn], lane_n, None),
                                ),
                                lo.shuffle(hi, [0, 1, 2, 3, 4, 5, 6, 7]),
                                VEC,
                                fx.BFloat16,
                            )
                else:
                    k_nx = k_cur
                if const_expr(not SNAPSHOT_DTYPE_BF16):
                    for nr in range_constexpr(N_REPEAT):
                        _store_vec(
                            cp_snapshot_x4,
                            fx.slice(
                                h_view,
                                (
                                    i_t_i32,
                                    i_v * BV + nr * 16 + lane_n,
                                    kb * 16 + kgrp,
                                    None,
                                ),
                            ),
                            h_acc[nr],
                            4,
                            snap_num,
                        )

                if const_expr(USE_G):
                    g_last = g_cur[1]
                    exp_g_last = _fast_exp(g_last)

                if const_expr(gemm1):
                    # -- GEMM1^T: b_v^T[v, t] = sum_k h[k, v] w[t, k], K tiles in
                    # the reference order so every accumulator rounds the same;
                    # K-tile-major so the V tiles' chains interleave in the pipe.
                    b_frags = [
                        _lds_read_x4(fx.slice(sWP, (wp_r_cell[kt], None)))
                        for kt in range(K_TILES)
                    ]
                    bv = [
                        fx.Vector.filled((4,), 0.0, fx.Float32) for _ in range(N_REPEAT)
                    ]
                    for kt in range_constexpr(K_TILES):
                        for mt in range_constexpr(N_REPEAT):
                            a_frag = _lds_read_x4(
                                fx.slice(sHP, (hp_r_cells[kt][mt], None))
                            )
                            bv[mt] = _mfma(a_frag, b_frags[kt], bv[mt])

                    tok_abs = i_t_i32 * BT + tok_loc
                    in_bounds = tok_abs < T_local
                    if const_expr(USE_G):
                        gate = in_bounds.select(
                            _fast_exp(g_last - g_cur[0]), fx.Float32(0.0)
                        )
                    else:
                        # Padding rows must be masked or their v_new reaches
                        # GEMM2 and corrupts the state; USE_G gets this via gate=0.
                        gate = in_bounds.select(fx.Float32(1.0), fx.Float32(0.0))

                    vn_vals = [
                        u_cur[mt].to(fx.Float32) - bv[mt] for mt in range(N_REPEAT)
                    ]
                    gated_vals = [vn * gate for vn in vn_vals]

                    def _store_vn_gv(cvt, tok_abs=tok_abs):
                        if const_expr(SAVE_NEW_VALUE and N_REPEAT == 1):
                            _store_vec(
                                cp_bf16x4,
                                fx.slice(vn_view, (tok_abs, uv_grp, None)),
                                cvt[1],
                                4,
                                fx.BFloat16,
                            )
                        elif const_expr(SAVE_NEW_VALUE):
                            vn_all = _concat(cvt[N_REPEAT:])
                            for c in range_constexpr(VW // 8):
                                _store_vec(
                                    cp_bf16x8,
                                    fx.slice(vn8_view, (tok_abs, uv8_grp + c, None)),
                                    vn_all.shuffle(vn_all, list(range(8 * c, 8 * c + 8))),
                                    8,
                                    fx.BFloat16,
                                )
                        for mt in range_constexpr(N_REPEAT):
                            for j in range_constexpr(4):
                                _store_vec(
                                    cp_lds_x1,
                                    fx.slice(sGV1, (gv_w_cells[mt][j], None)),
                                    cvt[mt][j],
                                    1,
                                    fx.BFloat16,
                                )

                    # gated = v_new * gate carries every NaN of v_new: the probe.
                    if const_expr(SAVE_NEW_VALUE):
                        _emit_bf16(gated_vals + vn_vals, _store_vn_gv, probe=gated_vals)
                    else:
                        _emit_bf16(gated_vals, _store_vn_gv)

                # RAW: GEMM2 reads every wave's gated tokens and the k panels.
                gpu.barrier()

                if const_expr(USE_G):
                    for nr in range_constexpr(N_REPEAT):
                        h_acc[nr] = h_acc[nr] * exp_g_last

                # Per-K decay: h[v, k] *= exp(gk_last[k]) at chunk end.
                if const_expr(USE_GK):
                    next_chunk_end = (i_t_i32 + 1) * BT
                    last_idx_raw = (next_chunk_end < T_local).select(
                        next_chunk_end, T_local
                    ) - 1
                    gk_elems = []
                    for elem_i in range_constexpr(4):
                        global_k = kb * 64 + wt * 16 + lane_q * 4 + elem_i
                        gk_raw = _load_vec(
                            cp_f32,
                            fx.slice(gk_view, (last_idx_raw, global_k, None)),
                            1,
                            fx.Float32,
                        )
                        gk_elems.append(_fast_exp(gk_raw))
                    gk_vec = fx.Vector.from_elements(gk_elems, dtype=fx.Float32)
                    for nr in range_constexpr(N_REPEAT):
                        h_acc[nr] = h_acc[nr] * gk_vec
                # The last reads of this chunk's u / g (incl. exp(g_last), sunk
                # to the decay) must precede the next chunk's loads, else the
                # loop-carried copy drains vmcnt every step.
                rocdl.sched_barrier(0)
                u_nx, g_nx = _load_ug(next_i_t)

                # -- GEMM2: h += k^T @ v_new_gated over this wave's 64-K block.
                a_frags = [
                    _lds_read_x4(
                        fx.slice(sK, (wt * 16 + lane_n, (None, kt * 4 + lane_q)))
                    )
                    for kt in range(BT_TILES)
                ]
                for nr in range_constexpr(N_REPEAT):
                    for kt in range_constexpr(BT_TILES):
                        b_frag = _lds_read_x4(
                            fx.slice(sGV4, (gv_r_cells[nr] + kt * 4 * BV, None))
                        )
                        h_acc[nr] = _mfma(a_frags[kt], b_frag, h_acc[nr])

                # Stage chunk i+1 (WAR on hp / wp: every wave is past barrier B,
                # hence past its GEMM1 and snapshot reads).
                _stage_h()
                if const_expr(not gemm1):
                    _store_w(w_nx)

                results = yield [_concat(h_acc), k_nx, u_nx, g_nx]

            h_out = _split(fx.Vector(results[0], (H_ACC_ELEMS,), fx.Float32), 4)

            # -- Epilogue -- acc_val is already f32x4 with element i at K offset
            # i, so the final state stores as one buffer_store_dwordx4.
            if const_expr(STORE_FINAL_STATE):

                def _store_fs(out_vecs):
                    for nr in range_constexpr(N_REPEAT):
                        ht_col, ht_kgroup = _state_coord(kb, nr)
                        _store_vec(
                            cp_state_x4,
                            fx.slice(ht_view, (ht_col, ht_kgroup, None)),
                            out_vecs[nr],
                            4,
                            state_num,
                        )

                if const_expr(STATE_DTYPE_BF16):
                    _emit_bf16(h_out, _store_fs)
                else:
                    _store_fs(h_out)

        # The wave set is wave-uniform; readfirstlane makes the branch scalar.
        set1 = fx.Int32(rocdl.readfirstlane(T.i32, ws.ir_value())) == 1
        if set1:
            _run(1)
        else:
            _run(0)

    # -- Host launcher ------------------------------------------------------
    @flyc.jit
    def launch_gdn_h(
        k_tensor: fx.Tensor,
        v_tensor: fx.Tensor,
        w_tensor: fx.Tensor,
        v_new_tensor: fx.Tensor,
        g_tensor: fx.Tensor,
        gk_tensor: fx.Tensor,
        h_tensor: fx.Tensor,
        h0_tensor: fx.Tensor,
        ht_tensor: fx.Tensor,
        cu_seqlens_tensor: fx.Tensor,
        chunk_offsets_tensor: fx.Tensor,
        state_indices_tensor: fx.Tensor,
        T_val: fx.Int32,
        T_flat: fx.Int32,
        N_val: fx.Int32,
        grid_v: fx.Int32,
        grid_nh: fx.Int32,
        stream: fx.Stream,
    ):
        launcher = gdn_h_kernel(
            k_tensor,
            v_tensor,
            w_tensor,
            v_new_tensor,
            g_tensor,
            gk_tensor,
            h_tensor,
            h0_tensor,
            ht_tensor,
            cu_seqlens_tensor,
            chunk_offsets_tensor,
            state_indices_tensor,
            T_val,
            T_flat,
            N_val,
        )
        launcher.launch(
            grid=(grid_v, grid_nh, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_gdn_h


# NOTE: the host wrapper, BV autotune and kernel cache live in
# ``aiter.ops.flydsl.linear_attention_prefill_kernels`` (no torch/triton here).


__all__ = [
    "compile_chunk_gated_delta_h_opt",
]
