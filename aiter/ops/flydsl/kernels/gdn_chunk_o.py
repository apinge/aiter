# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL GDN prefill output kernel (chunk_o) for gfx942, BT = 64, K = V = 128.

    o = (q h^T) * exp2(g_t) * scale + (tril(q k^T * exp2(g_t - g_s)) v_new) * scale

bf16 varlen inputs, g in log2 space, q / k [T, Hg, K], h snapshots [NT, H, V, K],
v_new [H, T_flat, V], o [T, H, V]. Bit-identical to chunk_fwd_kernel_o_opt_vk_gfx942:
every MFMA (16x16x16 bf16) sees the reference's products in its k order (16-wide k steps
in order, 4 consecutive k per lane), the gates are raw v_exp_f32, P and o are
RNE-converted with NaN -> 0x7FFF, and o = fma(o_inter * exp2(g_t), scale, pv * scale).

One workgroup of 4 waves per (chunk, v head); 21 KB of LDS and <= 168 VGPRs, so 3 fit
per CU:
  * Phase A: q / k move as 16-byte row loads and become MFMA fragments through a
    swizzled LDS staging buffer, one 64-k half at a time. Every wave keeps all q
    fragments and computes 2-3 of the 10 lower-triangular S^T = k q^T tiles (the
    masked tiles are where()'d to 0 by the reference), gates them and writes P to LDS.
  * Phase B: wave w owns o columns 32 w .. 32 w + 31 of all 64 tokens. Its h rows are
    staged through a wave-private 4 KB LDS region for O_inter = h q^T; v_new rows are
    loaded as dwordx4 and transposed through the same region. P v runs over all four
    s tiles from a zero accumulator, zero P tiles included like the reference (an inf /
    NaN v_new row still poisons the sum). o is re-rowed through the region and stored as
    dwordx4.
All LDS layouts are swizzled so that fragment reads and row writes are conflict-free.
The h / v_new loads are issued right behind q / k / g, so they land during phase A.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as mlir_arith
from flydsl._mlir.dialects import llvm, scf
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.tensor_shim import GTensor, _to_raw

BT = 64
D = 128
_PACK_HI16_SEL = 0x07060302
# Lower-triangular 16x16 S^T tiles (s tile sj <= t tile ti): P slot ti(ti+1)/2 + sj.
_N_TILES = 10
# (sj, ti) of the S^T tiles of each wave; waves 2 and 3 leave the third slot empty.
_SLOTS = (
    ((0, 0), (0, 1), (0, 2)),
    ((0, 3), (1, 1), (1, 2)),
    ((1, 3), (2, 2)),
    ((2, 3), (3, 3)),
)
_STG_BYTES = 16384  # q / k 64-k halves (8 KB each), later 4 x 4 KB wave-private regions
_P_BYTES = _N_TILES * 512


def _sload_i32(mem, elem_idx):
    addr = GTensor.get_llvm_ptr(None, mem, fx.Int64(elem_idx) * fx.Int64(4))
    p = llvm.IntToPtrOp(llvm.PointerType.get(address_space=4), addr).result
    return fx.Int32(llvm.LoadOp(T.i32, p, alignment=4, invariant=True).result)


def _rsrc(mem, byte_off_i64, nbytes_i32):
    addr = GTensor.get_llvm_ptr(None, mem, byte_off_i64)
    return buffer_ops.create_buffer_resource_from_addr(
        addr, num_records_bytes=_to_raw(fx.Int64(nbytes_i32))
    )


def _ld(rsrc, voff, soff, ty):
    return rocdl.raw_ptr_buffer_load(
        ty, rsrc, _to_raw(fx.Int32(voff)), _to_raw(fx.Int32(soff))
    )


def _mfma(a16, b16, c):
    return fx.Vector(rocdl.mfma_f32_16x16x16bf16_1k(T.f32x4, [a16, b16, c, 0, 0, 0]))


def _exp2(x):
    return fx.Float32(rocdl.exp2(T.f32, _to_raw(fx.Float32(x))))


def _bperm_f(v_f32, src_lane):
    v = fx.Float32(v_f32).bitcast(fx.Int32)
    r = rocdl.ds_bpermute(T.i32, _to_raw(fx.Int32(src_lane) * fx.Int32(4)), _to_raw(v))
    return fx.Int32(r).bitcast(fx.Float32)


def _rne_hi(x):
    """bf16 RNE of x in the high half, NaN -> 0x7FFF (the reference's conversion)."""
    x = fx.Float32(x)
    u = x.bitcast(fx.Int32)
    r = u + ((u >> fx.Int32(16)) & fx.Int32(1)) + fx.Int32(0x7FFF)
    nan = mlir_arith.cmpf(mlir_arith.CmpFPredicate.UNO, _to_raw(x), _to_raw(x))
    return fx.Int32(
        mlir_arith.SelectOp(nan, _to_raw(fx.Int32(0x7FFF0000)), _to_raw(r)).result
    )


def _pack(lo, hi):
    return fx.Int32(
        rocdl.perm_b32(
            _to_raw(_rne_hi(hi)),
            _to_raw(_rne_hi(lo)),
            _to_raw(fx.Int32(_PACK_HI16_SEL)),
        )
    )


def _zero_f4():
    return fx.Vector.filled((4,), 0.0, fx.Float32)


def _sel(cond, a, b):
    return fx.Int32(
        mlir_arith.SelectOp(
            _to_raw(cond), _to_raw(fx.Int32(a)), _to_raw(fx.Int32(b))
        ).result
    )


@functools.lru_cache(maxsize=None)
def compile_gdn_chunk_o(H: int, Hg: int, index_stride: int):
    """Launcher for H v heads over Hg q / k heads; grid = NT * H workgroups.

    index_stride: 1 with separate sequence / chunk id arrays (prefill metadata), 2 with
    one interleaved [seq, chunk] array (pass it as sequence ids and its view [1:] as
    chunk ids).
    """
    G = H // Hg
    assert G * Hg == H
    QROW = Hg * D * 2  # bytes per token of q / k
    OROW = H * D * 2  # bytes per token of o

    @fx.struct
    class SharedStorage:
        stg: fx.Array[fx.BFloat16, _STG_BYTES // 2, 16]
        p: fx.Array[fx.BFloat16, _P_BYTES // 2, 16]

    def body(
        q_mem,
        k_mem,
        v_mem,
        h_mem,
        g_mem,
        o_mem,
        cu_mem,
        sid_mem,
        cid_mem,
        scale,
        T_flat,
    ):
        wg = fx.Int32(fx.block_idx.x)
        i_tg = wg // fx.Int32(H)
        i_h = wg % fx.Int32(H)
        hk = i_h // fx.Int32(G)
        i_n = _sload_i32(sid_mem, i_tg * fx.Int32(index_stride))
        i_t = _sload_i32(cid_mem, i_tg * fx.Int32(index_stride))
        bos = _sload_i32(cu_mem, i_n)
        eos = _sload_i32(cu_mem, i_n + fx.Int32(1))
        t0 = i_t * fx.Int32(BT)
        left = eos - bos - t0
        rows = (left < fx.Int32(BT)).select(
            left, fx.Int32(BT)
        )  # chunk rows inside the sequence
        tok0 = fx.Int64(bos + t0)

        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(64)
        n = lane % fx.Int32(16)
        q4 = lane // fx.Int32(16)
        w = tid // fx.Int32(64)
        wu = fx.Int32(rocdl.readfirstlane(T.i32, _to_raw(w)))

        # Chunk-local buffer views: rows past the sequence end read 0, stores there
        # are dropped.
        qk_off = (tok0 * fx.Int64(Hg) + fx.Int64(hk)) * fx.Int64(D * 2)
        qk_n = rows * fx.Int32(QROW) - hk * fx.Int32(D * 2)
        q_rs = _rsrc(q_mem, qk_off, qk_n)
        k_rs = _rsrc(k_mem, qk_off, qk_n)
        vg_row = fx.Int64(i_h) * fx.Int64(T_flat) + tok0
        v_rs = _rsrc(v_mem, vg_row * fx.Int64(D * 2), rows * fx.Int32(D * 2))
        g_rs = _rsrc(g_mem, vg_row * fx.Int64(4), rows * fx.Int32(4))
        h_rs = _rsrc(
            h_mem,
            (fx.Int64(i_tg) * fx.Int64(H) + fx.Int64(i_h)) * fx.Int64(D * D * 2),
            fx.Int32(D * D * 2),
        )
        o_rs = _rsrc(
            o_mem,
            (tok0 * fx.Int64(H) + fx.Int64(i_h)) * fx.Int64(D * 2),
            rows * fx.Int32(OROW) - i_h * fx.Int32(D * 2),
        )

        # ---- lane offsets ------------------------------------------------------------
        # 16-byte row loads: 8 lanes per 128-byte row half (unit = lane % 8 + 8 * half).
        r8 = tid // fx.Int32(8)
        u8 = tid % fx.Int32(8)
        qa_lane = r8 * fx.Int32(QROW) + u8 * fx.Int32(16)  # q / k: rows 32 j + tid / 8
        lr8 = lane // fx.Int32(8)
        lu8 = lane % fx.Int32(8)
        ha_lane = (w * fx.Int32(32) + lr8) * fx.Int32(D * 2) + lu8 * fx.Int32(
            16
        )  # h rows 8 i + lane / 8
        # staging: [rows][8 x 16 B] per 64-k half; 16-byte unit u at u ^ (row & 7),
        # its 8-byte halves swapped when row & 8, so the 16 rows of a fragment read
        # hit 16 distinct bank pairs.
        qw_lane = r8 * fx.Int32(128) + fx.Int32(16) * (u8 ^ (r8 & fx.Int32(7)))
        qw_sw = fx.Int32(8) * (
            w & fx.Int32(1)
        )  # q / k rows r8 (+32 j): row & 8 == wave & 1
        hw_lane = (
            w * fx.Int32(4096)
            + lr8 * fx.Int32(128)
            + fx.Int32(16) * (lu8 ^ (lr8 & fx.Int32(7)))
        )
        # fragment (row base + n, k 16 ks + 4 q4 ..) of a staged half, ks = 0..3
        # inside the half
        frag_lane = [
            n * fx.Int32(128)
            + fx.Int32(16)
            * ((fx.Int32(2 * ks) + (q4 >> fx.Int32(1))) ^ (n & fx.Int32(7)))
            + fx.Int32(8) * ((q4 & fx.Int32(1)) ^ ((n >> fx.Int32(3)) & fx.Int32(1)))
            for ks in range(4)
        ]
        # v_new rows 16 i + lane / 4, columns 32 w + 8 (lane % 4) .. + 7 (one
        # dwordx4 per i)
        lr4 = lane // fx.Int32(4)
        lu4 = lane % fx.Int32(4)
        va_lane = lr4 * fx.Int32(D * 2) + w * fx.Int32(64) + lu4 * fx.Int32(16)
        # Wave-private 4 KB region of phase B: h halves, then v_new, then o.
        wreg = w * fx.Int32(4096)
        # v_new row R (token) x column c (0..31) at 64 (R ^ ((R >> 2) & 1))
        # + 16 ((c // 8) ^ 2 ((R >> 3) & 1)) + 2 (c % 8): conflict-free dwordx4 row
        # writes and 2-byte column reads (rows 4 q4 + rr).
        v_wr = (
            wreg
            + fx.Int32(64) * (lr4 ^ ((lr4 >> fx.Int32(2)) & fx.Int32(1)))
            + fx.Int32(16)
            * (lu4 ^ (fx.Int32(2) * ((lr4 >> fx.Int32(3)) & fx.Int32(1))))
        )
        v_rd_base = wreg + q4 * fx.Int32(256) + n * fx.Int32(2)
        v_rd_m = fx.Int32(64) * (q4 & fx.Int32(1)) + fx.Int32(32) * (q4 >> fx.Int32(1))
        v_rd = [
            [v_rd_base + (fx.Int32(64 * rr + 32 * vt) ^ v_rd_m) for rr in range(4)]
            for vt in range(2)
        ]
        # o block [64 t][32 v], 64-byte rows: unit u at u ^ ((t >> 2) & 3), 8-byte
        # halves swapped when t & 2. O^T tile lane (n, q4) writes t = 16 ti + n,
        # columns 16 vt + 4 q4 .. + 3 (16 distinct bank pairs); the store side
        # reads rows 16 i + lane / 4 as two 8-byte halves.
        ow_lane = [
            wreg
            + n * fx.Int32(64)
            + fx.Int32(8) * ((q4 & fx.Int32(1)) ^ ((n >> fx.Int32(1)) & fx.Int32(1)))
            + fx.Int32(16)
            * (
                (fx.Int32(2 * vt) + (q4 >> fx.Int32(1)))
                ^ ((n >> fx.Int32(2)) & fx.Int32(3))
            )
            for vt in range(2)
        ]
        or_unit = (
            wreg
            + lr4 * fx.Int32(64)
            + fx.Int32(16) * (lu4 ^ ((lr4 >> fx.Int32(2)) & fx.Int32(3)))
        )
        or_sw = fx.Int32(8) * ((lr4 >> fx.Int32(1)) & fx.Int32(1))
        or_lo = or_unit + or_sw
        or_hi = or_unit + (fx.Int32(8) - or_sw)
        os_lane = lr4 * fx.Int32(OROW) + w * fx.Int32(64) + lu4 * fx.Int32(16)

        # ---- loads: q / k / g first (phase A), then h / v_new ------------------------
        QR = [
            [
                fx.Vector(
                    _ld(
                        q_rs,
                        qa_lane + fx.Int32(128 * kh),
                        32 * j * QROW,
                        T.vec(4, T.i32),
                    )
                )
                for j in range(2)
            ]
            for kh in range(2)
        ]
        KR = [
            [
                fx.Vector(
                    _ld(
                        k_rs,
                        qa_lane + fx.Int32(128 * kh),
                        32 * j * QROW,
                        T.vec(4, T.i32),
                    )
                )
                for j in range(2)
            ]
            for kh in range(2)
        ]
        g_own = fx.Float32(_ld(g_rs, lane * fx.Int32(4), 0, T.f32))  # g[t = lane]
        rocdl.sched_barrier(0)
        HR = [
            [
                fx.Vector(
                    _ld(h_rs, ha_lane + fx.Int32(128 * kh), 2048 * i, T.vec(4, T.i32))
                )
                for i in range(4)
            ]
            for kh in range(2)
        ]
        VR = [
            fx.Vector(_ld(v_rs, va_lane, 16 * i * D * 2, T.vec(4, T.i32)))
            for i in range(4)
        ]

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        stg16 = lds.stg.view(fx.make_layout((_STG_BYTES // 16, 8), (8, 1)))
        stg8 = lds.stg.view(fx.make_layout((_STG_BYTES // 8, 4), (4, 1)))
        stg2 = lds.stg.view(fx.make_layout((_STG_BYTES // 2, 1), (1, 1)))
        p8 = lds.p.view(fx.make_layout((_P_BYTES // 8, 4), (4, 1)))

        def w16(view, byte_off, vec_i32x4):
            cp = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
            frag = fx.make_rmem_tensor(8, fx.BFloat16)
            frag.store(fx.Vector(vec_i32x4).bitcast(fx.BFloat16))
            fx.copy(cp, frag, fx.slice(view, (fx.Int32(byte_off) >> fx.Int32(4), None)))

        def r8b(view, byte_off):
            cp = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)
            frag = fx.make_rmem_tensor(4, fx.BFloat16)
            fx.copy(cp, fx.slice(view, (fx.Int32(byte_off) >> fx.Int32(3), None)), frag)
            return frag.load().bitcast(fx.Int16)

        def w8b(view, byte_off, words):
            cp = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)
            frag = fx.make_rmem_tensor(4, fx.BFloat16)
            frag.store(
                fx.Vector.from_elements(words, dtype=fx.Int32).bitcast(fx.BFloat16)
            )
            fx.copy(cp, frag, fx.slice(view, (fx.Int32(byte_off) >> fx.Int32(3), None)))

        def r2b(byte_off):
            cp = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
            frag = fx.make_rmem_tensor(1, fx.BFloat16)
            fx.copy(cp, fx.slice(stg2, (fx.Int32(byte_off) >> fx.Int32(1), None)), frag)
            return frag.load()[0]

        def v_frag(vt, sj):
            vals = [r2b(v_rd[vt][rr] + fx.Int32(1024 * sj)) for rr in range(4)]
            return fx.Vector.from_elements(vals, dtype=fx.BFloat16).bitcast(fx.Int16)

        # ---- phase A: q fragments, S^T tiles of this wave, P -> LDS ------------------
        def slot_val(k, idx):
            vals = [(s[k][idx] if k < len(s) else 0) for s in _SLOTS]
            return _sel(
                wu == fx.Int32(0),
                vals[0],
                _sel(
                    wu == fx.Int32(1),
                    vals[1],
                    _sel(wu == fx.Int32(2), vals[2], vals[3]),
                ),
            )

        SJ = [slot_val(k, 0) for k in range(3)]
        TI = [slot_val(k, 1) for k in range(3)]
        third = wu < fx.Int32(2)

        def s_steps(acc, sj, ti, kh):
            for ks in range(4):
                a = r8b(stg8, fx.Int32(8192) + frag_lane[ks] + sj * fx.Int32(2048))
                b = r8b(stg8, frag_lane[ks] + ti * fx.Int32(2048))
                acc = _mfma(a, b, acc)
            return acc

        QF = [[None] * 8 for _ in range(4)]
        S = [_zero_f4() for _ in range(3)]
        for kh in range(2):
            if kh:
                gpu.barrier()
            for j in range(2):
                for base, src in (
                    (qw_lane + fx.Int32(4096 * j), QR[kh][j]),
                    (qw_lane + fx.Int32(8192 + 4096 * j), KR[kh][j]),
                ):
                    sv = fx.Vector(src)
                    w8b(stg8, base + qw_sw, [sv[0], sv[1]])
                    w8b(stg8, base + (fx.Int32(8) - qw_sw), [sv[2], sv[3]])
            gpu.barrier()
            for ti in range(4):
                for ks in range(4):
                    QF[ti][4 * kh + ks] = r8b(stg8, frag_lane[ks] + fx.Int32(2048 * ti))
            for k in range(2):
                S[k] = s_steps(S[k], SJ[k], TI[k], kh)
            if_op = scf.IfOp(_to_raw(third), [T.f32x4], has_else=True)
            with ir.InsertionPoint(if_op.then_block):
                scf.YieldOp([_to_raw(s_steps(S[2], SJ[2], TI[2], kh))])
            with ir.InsertionPoint(if_op.else_block):
                scf.YieldOp([_to_raw(S[2])])
            S[2] = fx.Vector(if_op.results[0])

        def gate(k):
            # A[t][s] = S * exp2(g_t - g_s), where(t >= s, A, 0), P = bf16(A)
            sj, ti = SJ[k], TI[k]
            gt = _bperm_f(g_own, ti * fx.Int32(16) + n)
            a = []
            for r in range(4):
                gs = _bperm_f(g_own, sj * fx.Int32(16) + q4 * fx.Int32(4) + fx.Int32(r))
                x = fx.Float32(S[k][r]) * _exp2(gt - gs)
                keep = (sj < ti) | (n >= q4 * fx.Int32(4) + fx.Int32(r))
                a.append(keep.select(x, fx.Float32(0.0)))
            cell = ((ti * (ti + fx.Int32(1)) >> fx.Int32(1)) + sj) * fx.Int32(64) + lane
            w8b(p8, cell * fx.Int32(8), [_pack(a[0], a[1]), _pack(a[2], a[3])])

        gate(0)
        gate(1)
        if_op = scf.IfOp(_to_raw(third), [], has_else=False)
        with ir.InsertionPoint(if_op.then_block):
            gate(2)
            scf.YieldOp([])
        gpu.barrier()

        # ---- phase B: o = (h q^T)^T * exp2(g_t) * scale + (P v) * scale --------------
        zero16 = fx.Vector.from_elements(
            [fx.Int32(0), fx.Int32(0)], dtype=fx.Int32
        ).bitcast(fx.Int16)
        rocdl.sched_barrier(0)
        OI = [[_zero_f4() for _ in range(4)] for _ in range(2)]
        for kh in range(2):
            for i in range(4):
                hv = fx.Vector(HR[kh][i])
                w16(
                    stg16,
                    hw_lane + fx.Int32(1024 * i),
                    hv.shuffle(hv, [2, 3, 0, 1]) if i % 2 else hv,
                )
            HF = [
                [
                    r8b(stg8, wreg + frag_lane[ks] + fx.Int32(2048 * vt))
                    for ks in range(4)
                ]
                for vt in range(2)
            ]
            for ks in range(4):
                for vt in range(2):
                    for ti in range(4):
                        OI[vt][ti] = _mfma(HF[vt][ks], QF[ti][4 * kh + ks], OI[vt][ti])
        for i in range(4):
            w16(stg16, v_wr + fx.Int32(1024 * i), VR[i])
        VF = [[v_frag(vt, sj) for sj in range(4)] for vt in range(2)]
        et_own = _exp2(g_own)
        ET = [_bperm_f(et_own, fx.Int32(16 * ti) + n) for ti in range(4)]
        for ti in range(4):
            PF = [
                (
                    r8b(
                        p8,
                        (fx.Int32((ti * (ti + 1) // 2 + sj) * 64) + lane) * fx.Int32(8),
                    )
                    if sj <= ti
                    else zero16
                )
                for sj in range(4)
            ]
            for vt in range(2):
                pv = _zero_f4()
                for sj in range(4):
                    pv = _mfma(VF[vt][sj], PF[sj], pv)
                oi = OI[vt][ti]
                o = [
                    fx.fma(fx.Float32(oi[r]) * ET[ti], scale, fx.Float32(pv[r]) * scale)
                    for r in range(4)
                ]
                w8b(
                    stg8,
                    ow_lane[vt] + fx.Int32(1024 * ti),
                    [_pack(o[0], o[1]), _pack(o[2], o[3])],
                )
        for i in range(4):
            lo = r8b(stg8, or_lo + fx.Int32(1024 * i)).bitcast(fx.Int32)
            hi = r8b(stg8, or_hi + fx.Int32(1024 * i)).bitcast(fx.Int32)
            buffer_ops.buffer_store(
                _to_raw(lo.shuffle(hi, [0, 1, 2, 3])),
                o_rs,
                _to_raw(os_lane),
                offset_is_bytes=True,
                soffset_bytes=_to_raw(fx.Int32(16 * i * OROW)),
            )

    @flyc.kernel(
        name=f"gdn_chunk_o_h{H}_hg{Hg}_s{index_stride}", known_block_size=[256, 1, 1]
    )
    def kernel(
        q_mem: fx.Tensor,
        k_mem: fx.Tensor,
        v_mem: fx.Tensor,
        h_mem: fx.Tensor,
        g_mem: fx.Tensor,
        o_mem: fx.Tensor,
        cu_mem: fx.Tensor,
        sid_mem: fx.Tensor,
        cid_mem: fx.Tensor,
        scale: fx.Float32,
        T_flat: fx.Int32,
    ):
        body(
            q_mem,
            k_mem,
            v_mem,
            h_mem,
            g_mem,
            o_mem,
            cu_mem,
            sid_mem,
            cid_mem,
            scale,
            T_flat,
        )

    @flyc.jit
    def launch(
        q_mem: fx.Tensor,
        k_mem: fx.Tensor,
        v_mem: fx.Tensor,
        h_mem: fx.Tensor,
        g_mem: fx.Tensor,
        o_mem: fx.Tensor,
        cu_mem: fx.Tensor,
        sid_mem: fx.Tensor,
        cid_mem: fx.Tensor,
        scale: fx.Float32,
        T_flat: fx.Int32,
        n_wg: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            q_mem,
            k_mem,
            v_mem,
            h_mem,
            g_mem,
            o_mem,
            cu_mem,
            sid_mem,
            cid_mem,
            scale,
            T_flat,
        ).launch(grid=(n_wg, 1, 1), block=(256, 1, 1), stream=stream)

    launch.compile_hints = {
        "waves_per_eu": 3,
        "llvm_options": {
            "amdgpu-kernarg-preload": True,
            "amdgpu-kernarg-preload-count": 16,
        },
    }
    return launch
