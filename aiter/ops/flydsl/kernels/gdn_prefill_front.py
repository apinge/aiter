# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GDN prefill front end for gfx942: in_proj qkvz -> varlen causal conv(4) + SiLU ->
q/k/v split -> q/k L2 norm, in one pass (replaces cat + causal_conv1d_fwd + qkv split +
2x l2norm).

Grid (max_chunks, 2H + HV, seq): one workgroup per (chunk_tokens(tpt)-token chunk, head,
sequence). Each thread owns 8 channels (one 16 B vector) of tpt (8 or 16, picked by the
host wrapper from the grid size) consecutive tokens and keeps the 3-token causal halo in
registers; the 16 lanes of a token sit in one DPP row, so the per-token L2 norm is a DPP
all-reduce. Numerics follow the Triton kernels: products are rounded to bf16, accumulated
in fp32, SiLU, rounded to bf16, then y / sqrt(sum y^2 + eps). The chunk-0 / token-group-0
lanes of a sequence read the initial conv state (when has_initial_state) and write the
final conv state (raw inputs of the last 3 tokens), like the Triton kernel.

The kernel is VALU-issue bound (v_exp / v_rcp of the SiLU are quarter rate and alone are a
third of it), so the arithmetic runs on channel pairs in gfx942's packed fp32 (v_pk_mul /
v_pk_fma / v_pk_add) and every step is bit-identical to the scalar formulation above:
  * bf16(x * w) is a Veltkamp split with the 2^16 + 1 factor folded into the weight
    (w * 65537 is exact) and the residual from one fma: 3 packed ops per 2 products;
  * per-sequence buffer descriptors bound the token rows: rows before / after the
    sequence read as 0 and stores past it are dropped (no clamps, no per-token branches);
    token rows are addressed through the scalar offset (voffset + soffset is range
    checked), so there is no per-token VALU address math;
  * fp32 -> bf16 RNE is integer bfe + add3 with one v_perm per output pair;
  * v heads skip the L2 norm; q/k heads normalize 2 tokens together: their bf16 y are
    laid out as (token a, token b) channel pairs, so the squares, the in-lane sums and the
    final scaling are packed across tokens; the row sums are DPP all-reduced in one
    interleaved asm block, each lane takes the sqrt / rcp of one token (exact sqrt
    without its denormal rescale: the argument is >= eps) and quad_perm broadcasts the
    inverse norms back;
  * the per-wave setup (weights, halo) is amortized over tpt tokens per thread; waves
    whose token groups all start past the sequence end exit.
w * 65537 overflows for |w| > 2^111: a wave holding such (or NaN) weights runs the
reference product rounding instead (it reloads the weights, so nothing but the halo is live
into that cold path). Only NaN sign / payload bits can differ from the scalar formulation
(LLVM may commute operands of the NaN-producing ops).
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as mlir_arith
from flydsl._mlir.dialects import llvm, scf
from flydsl._mlir.dialects import vector as mlir_vector
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.tensor_shim import GTensor, _to_raw

_LOG2E = math.log2(math.e)
_D = 128
_OCT = 8  # channels per thread
_LANES_PER_TOK = _D // _OCT  # 16 (one DPP row)
_NT = 256
_ROWS_PER_WG = _NT // _LANES_PER_TOK  # 16 token groups per workgroup
_AHEAD = 4  # token rows in flight ahead of the token being computed
_QB = 2  # q/k tokens per L2-norm batch
_VELTKAMP = 65537.0  # 2^16 + 1: splits an fp32 into its bf16-rounded high part
_HI16 = -65536  # 0xFFFF0000
_PACK_HI16_SEL = 0x07060302  # v_perm_b32: high halves of (src_lo, src_hi) -> one word
_DPP_ROW16 = ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_half_mirror", "row_mirror")
# quad_perm broadcasts of the lane holding token b of a 2-token batch
_BCAST = (0xA0, 0xF5)


def _dpp_i32(x, ctrl):
    return fx.Int32(
        llvm.call_intrinsic(
            fx.Int32.ir_type,
            "llvm.amdgcn.update.dpp.i32",
            [
                llvm.UndefOp(fx.Int32.ir_type).result,
                fx.Int32(x).ir_value(),
                fx.Int32(ctrl).ir_value(),
                fx.Int32(0xF).ir_value(),
                fx.Int32(0xF).ir_value(),
                fx.Boolean(True).ir_value(),
            ],
            [],
            [],
        )
    )


def _dpp_allreduce(vals):
    """Row (16-lane) all-reduce of each value with the xor1 / xor2 / half_mirror / mirror
    butterfly (bit-identical in all 16 lanes), the chains interleaved in one asm block so
    no chain reads a DPP source written less than 2 instructions earlier."""
    n = len(vals)
    lines = ["s_nop 1"]
    for ctrl in _DPP_ROW16:
        for i in range(n):
            lines.append(f"v_add_f32_dpp ${i}, ${i}, ${i} {ctrl} row_mask:0xf bank_mask:0xf bound_ctrl:1")
        if n < 3:
            lines.append(f"s_nop {2 - n}")
    f32 = ir.F32Type.get()
    st = llvm.StructType.get_literal([f32] * n)
    cons = ",".join(["=v"] * n + [str(i) for i in range(n)])
    res = llvm.inline_asm(st, [_to_raw(fx.Float32(v)) for v in vals], "\n".join(lines), cons,
                          has_side_effects=False)
    return [fx.Float32(llvm.extractvalue(f32, res, [i])) for i in range(n)]


def _sload_i32(mem, elem_idx):
    addr = GTensor.get_llvm_ptr(None, mem, fx.Int64(elem_idx) * fx.Int64(4))
    p = llvm.IntToPtrOp(llvm.PointerType.get(address_space=4), addr).result
    return fx.Int32(llvm.LoadOp(T.i32, p, alignment=4, invariant=True).result)


def _elems(vec, n):
    return [fx.Float32(mlir_vector.ExtractOp(_to_raw(vec), [], [i]).result) for i in range(n)]


def _rsrc_at(addr, nbytes):
    """Buffer descriptor at i64 address ``addr`` covering ``nbytes``: the hardware returns
    0 for loads and drops stores outside it (voffset + soffset is range checked)."""
    return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=_to_raw(fx.Int64(nbytes)))


def _ld16(rsrc, byte_off, soff=0):
    """16 B buffer load as 4 dwords (``soff``: uniform non-negative byte offset)."""
    return fx.Vector(
        rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), rsrc, _to_raw(fx.Int32(byte_off)), _to_raw(fx.Int32(soff)))
    )


def _st16(words, rsrc, byte_off, soff=0):
    vec = fx.Vector.from_elements(words, dtype=fx.Int32)
    buffer_ops.buffer_store(_to_raw(vec), rsrc, _to_raw(fx.Int32(byte_off)), offset_is_bytes=True,
                            soffset_bytes=_to_raw(fx.Int32(soff)))


def _bf16_half(d, h):
    """fp32 bits of bf16 element ``h`` (0 = low half) of dword ``d``."""
    d = fx.Int32(d)
    return d << fx.Int32(16) if h == 0 else d & fx.Int32(_HI16)


def _pair(lo_bits, hi_bits):
    return fx.Vector.from_elements([lo_bits, hi_bits], dtype=fx.Int32).bitcast(fx.Float32)


def _unpack_row(row):
    """16 B of bf16 -> 4 fp32 channel pairs (2p, 2p+1), exact."""
    return [_pair(_bf16_half(row[p], 0), _bf16_half(row[p], 1)) for p in range(4)]


def _rne_bits(f):
    """fp32 -> bf16 RNE carried in the high half (low half is garbage): bfe + add3."""
    b = fx.Float32(f).bitcast(fx.Int32)
    return b + fx.Int32(0x7FFF) + ((b >> fx.Int32(16)) & fx.Int32(1))


def _pack2(lo, hi):
    """RNE of two fp32 values packed into one bf16x2 word (lo in the low half)."""
    return fx.Int32(rocdl.perm_b32(_rne_bits(hi), _rne_bits(lo), _PACK_HI16_SEL))


def _pack_rne(v):
    """RNE of an fp32 pair packed into one bf16x2 word."""
    return _pack2(v[0], v[1])


def _exp2(x):
    return fx.Float32(rocdl.exp2(T.f32, _to_raw(fx.Float32(x))))


def _rcp(x):
    return fx.Float32(rocdl.rcp(T.f32, _to_raw(fx.Float32(x))))


def _map2(fn, v):
    return fx.Vector.from_elements([fn(v[0]), fn(v[1])], dtype=fx.Float32)


def _silu(acc):
    return acc * _map2(_rcp, _map2(_exp2, acc * (-_LOG2E)) + 1.0)


def _sqrt_ieee(x):
    """llvm.sqrt.f32's correctly rounded expansion (v_sqrt_f32 + one-ulp fix-up) without
    the denormal rescale and the zero / inf passthrough: identical for x >= 2^-96, +inf
    and NaN, which covers ss + eps."""
    s = fx.Float32(rocdl.sqrt(T.f32, _to_raw(fx.Float32(x))))
    sb = s.bitcast(fx.Int32)
    s_dn = (sb + fx.Int32(-1)).bitcast(fx.Float32)
    s_up = (sb + fx.Int32(1)).bitcast(fx.Float32)
    r_dn = fx.Float32(fx.fma(-s_dn, s, x))
    r_up = fx.Float32(fx.fma(-s_up, s, x))
    s = (r_dn <= fx.Float32(0.0)).select(s_dn, s)
    return (r_up > fx.Float32(0.0)).select(s_up, s)


def _vselect(cond, a, b):
    return fx.Vector(mlir_arith.SelectOp(_to_raw(cond), _to_raw(a), _to_raw(b)).result)


def _tree_sum(vals):
    while len(vals) > 1:
        vals = [vals[i] + vals[i + 1] for i in range(0, len(vals), 2)]
    return vals[0]


def _conv_fast(xr, W, Wv):
    """Causal conv of one token for the 4 channel pairs; xr = its 4 input rows (oldest
    first). bf16(x*w) = c + fma(x, w, -c) at tap 0 (never -0, so the sum needs no +0.0
    start) and c - fma(-x, w, c) after, with c = x * (w * 65537) == (x*w) * 65537."""
    accs = []
    for p in range(4):
        xv = xr[0][p]
        c = xv * Wv[p][0]
        acc = c + fx.Vector(fx.fma(xv, W[p][0], -c))
        for j in range(1, 4):
            xv = xr[j][p]
            c = xv * Wv[p][j]
            acc = acc + (c - fx.Vector(fx.fma(-xv, W[p][j], c)))
        accs.append(acc)
    return accs


def _conv_ref(xr, W, Wv):
    """The reference product rounding c' - (c' - x*w), c' = (x*w) * 65537 (any weight)."""
    accs = []
    zero2 = fx.Vector.from_elements([fx.Float32(0.0), fx.Float32(0.0)], dtype=fx.Float32)
    for p in range(4):
        acc = zero2
        for j in range(4):
            prod = xr[j][p] * W[p][j]
            c = prod * _VELTKAMP
            acc = acc + (c - (c - prod))
        accs.append(acc)
    return accs


def _qk_words(ya, yb, eps, odd_lane):
    """bf16 y, y / sqrt(sum_row y^2 + eps), packed, for two tokens a and b. Their bf16 y sit
    in (token a, token b) pairs per channel, so squares, the in-lane sums (channel order
    0..7) and the scaling are packed across the two tokens; even row lanes take the sqrt /
    rcp of token a, odd ones of token b."""
    ym = [[_rne_bits(ys[c // 2][c % 2]) & fx.Int32(_HI16) for c in range(_OCT)] for ys in (ya, yb)]
    t = [_pair(ym[0][c], ym[1][c]) for c in range(_OCT)]
    sq = [v * v for v in t]
    ss = sq[0] + sq[1]
    for c in range(2, _OCT):
        ss = ss + sq[c]
    sa, sb = _dpp_allreduce([ss[0], ss[1]])
    inv = _rcp(_sqrt_ieee(odd_lane.select(sb, sa) + fx.Float32(eps)))
    ia, ib = (_dpp_i32(inv.bitcast(fx.Int32), c).bitcast(fx.Float32) for c in _BCAST)
    sc = [v * fx.Vector.from_elements([ia, ib], dtype=fx.Float32) for v in t]
    return ([_pack2(sc[2 * p][0], sc[2 * p + 1][0]) for p in range(4)],
            [_pack2(sc[2 * p][1], sc[2 * p + 1][1]) for p in range(4)])


def _emit_tokens(conv, ctx):
    """conv + SiLU of the thread's ctx.tpt tokens as shared code; every 2 tokens one
    uniform branch on the head kind runs the q/k (2-token L2 norm) or v epilogue and the
    stores. Row t + _AHEAD is issued before token t is computed (few raw rows live)."""
    xs = list(ctx.halo)
    raws = {}

    def load(t):
        if t < ctx.tpt and t not in raws:
            raws[t] = _ld16(ctx.x_seq, ctx.xoff, t * ctx.stride2)

    for t in range(_AHEAD):
        load(t)
    pend = []
    for t in range(ctx.tpt):
        load(t + _AHEAD)
        xs.append(_unpack_row(raws.pop(t)))
        pend.append((t, [_silu(a) for a in conv(xs[t:t + 4], ctx.W, ctx.Wv)]))
        if len(pend) < _QB:
            continue
        (ta, ya), (tb, yb) = pend
        tail_if = scf.IfOp(_to_raw(ctx.is_qk), results_=[], has_else=True)
        with ir.InsertionPoint(tail_if.then_block):
            wa, wb = _qk_words(ya, yb, ctx.eps, ctx.odd_lane)
            _st16(wa, ctx.o_seq, ctx.ooff, ta * ctx.o_rowb)
            _st16(wb, ctx.o_seq, ctx.ooff, tb * ctx.o_rowb)
            scf.YieldOp([])
        with ir.InsertionPoint(tail_if.else_block):
            _st16([_pack_rne(y) for y in ya], ctx.o_seq, ctx.ooff, ta * ctx.o_rowb)
            _st16([_pack_rne(y) for y in yb], ctx.o_seq, ctx.ooff, tb * ctx.o_rowb)
            scf.YieldOp([])
        pend = []


def _init_halo(cs, ch, tgi, rows, chunk, has_init):
    """Halo rows before the sequence start from the initial conv state s[c*3 + k] (only
    the chunk-0 / token-group-0 lanes use them)."""
    vec4_i32 = T.vec(4, T.i32)
    init_if = scf.IfOp(_to_raw((chunk == fx.Int32(0)) & has_init), results_=[vec4_i32] * 3, has_else=True)
    with ir.InsertionPoint(init_if.then_block):
        sw = []
        for i in range(3):
            sv = fx.Vector(cs.vec_load((ch * fx.Int32(3) + fx.Int32(i * 8),), 8)).bitcast(fx.Int32)
            sw += [sv[q] for q in range(4)]
        first = tgi == fx.Int32(0)
        patched = []
        for k3 in range(3):
            words = []
            for q in range(4):
                e_lo, e_hi = (2 * q) * 3 + k3, (2 * q + 1) * 3 + k3
                h_lo, h_hi = e_lo % 2, e_hi % 2
                sel = (2 * h_lo) | ((2 * h_lo + 1) << 8) | ((4 + 2 * h_hi) << 16) | ((5 + 2 * h_hi) << 24)
                words.append(fx.Int32(rocdl.perm_b32(sw[e_hi // 2], sw[e_lo // 2], fx.Int32(sel))))
            nv = fx.Vector.from_elements(words, dtype=fx.Int32)
            patched.append(_to_raw(_vselect(first, nv, rows[k3])))
        scf.YieldOp(patched)
    with ir.InsertionPoint(init_if.else_block):
        scf.YieldOp([_to_raw(rows[k3]) for k3 in range(3)])
    return [fx.Vector(init_if.results[k3]) for k3 in range(3)]


def _final_state(cs, x, ch, start, seqlen, stride_x_tok, has_init, cond):
    """Final conv state (raw inputs of the last 3 tokens), written by the chunk-0 /
    token-group-0 lanes right after their halo read (same lanes, program order), so the
    in-place update needs no barrier."""
    vec8_bf16 = T.vec(_OCT, T.bf16)
    vec8_f32 = T.vec(_OCT, T.f32)
    st_if = scf.IfOp(_to_raw(cond), results_=[], has_else=False)
    with ir.InsertionPoint(st_if.then_block):
        sv = []
        for i in range(3):
            sv += _elems(cs.vec_load((ch * fx.Int32(3) + fx.Int32(i * 8),), 8).extf(vec8_f32), 8)
        tail = []
        for k3 in range(3):
            ri = seqlen - fx.Int32(3 - k3)
            rc = (ri < fx.Int32(0)).select(fx.Int32(0), ri)
            vals = x.vec_load(((start + rc) * stride_x_tok + ch,), 8).extf(vec8_f32)
            tail.append((ri, _elems(vals, 8)))
        news = []
        for c in range(_OCT):
            for k3 in range(3):
                ri, vals = tail[k3]
                # ri < 0 -> keep the shifted initial state: state index 3 + ri
                s0, s1, s2 = sv[c * 3 + 0], sv[c * 3 + 1], sv[c * 3 + 2]
                init_v = (ri == fx.Int32(-3)).select(s0, (ri == fx.Int32(-2)).select(s1, s2))
                init_v = has_init.select(init_v, fx.Float32(0.0))
                news.append((ri < fx.Int32(0)).select(init_v, vals[c]).to(fx.BFloat16))
        for i in range(3):
            nv = mlir_vector.FromElementsOp(vec8_bf16, [_to_raw(o) for o in news[i * 8:(i + 1) * 8]]).result
            buffer_ops.buffer_store(nv, cs.rsrc, ch * fx.Int32(3) + fx.Int32(i * 8))
        scf.YieldOp([])


def _weights(wl):
    """Weight pairs W[p][j] = (w[2p][j], w[2p+1][j]), the exact W * 65537, and whether
    the wave can take the fast path (no inf / NaN in any w * 65537; fma tree: 10 packed
    ops for 16 pairs; a finite product overflow only sends the wave down the reference
    path)."""
    W, Wv = [], []
    for p in range(4):
        wp, wvp = [], []
        for j in range(4):
            w = _pair(_bf16_half(wl[p][j // 2], j % 2), _bf16_half(wl[p][2 + j // 2], j % 2))
            wp.append(w)
            wvp.append(w * _VELTKAMP)
        W.append(wp)
        Wv.append(wvp)
    pv = [Wv[p][j] for p in range(4) for j in range(4)]
    pv = [fx.Vector(fx.fma(pv[3 * i], pv[3 * i + 1], pv[3 * i + 2])) for i in range(5)] + [pv[15]]
    probe = _tree_sum(pv[:4]) + (pv[4] + pv[5])
    w_bad = ~fx.math.isfinite(probe[0] + probe[1])
    wave_ok = fx.Int64(rocdl.ballot(T.i64, _to_raw(w_bad))) == fx.Int64(0)
    return W, Wv, wave_ok


class _Ctx:
    pass


def chunk_tokens(tokens_per_thread: int) -> int:
    """Sequence tokens covered by one workgroup (grid.x step)."""
    return _ROWS_PER_WG * tokens_per_thread


@functools.lru_cache(maxsize=None)
def create_gdn_prefill_front_kernel(
    num_k_heads: int, num_v_heads: int, l2_eps: float = 1e-6, tokens_per_thread: int = 8
):
    assert tokens_per_thread in (8, 16)
    H, HV, D = num_k_heads, num_v_heads, _D
    QK_DIM = 2 * H * D
    NG = 2 * H + HV
    QK_ROW = H * D * 2  # bytes per token of q / k
    V_ROW = HV * D * 2
    TPT = tokens_per_thread
    CHUNK = chunk_tokens(TPT)
    name = f"gdn_prefill_front_h{H}x{HV}_d{D}_t{TPT}"

    @flyc.kernel(name=name, known_block_size=[_NT, 1, 1])
    def kernel(
        x_mem: fx.Tensor,  # qkvz [T, >= QK_DIM + HV*D] bf16
        conv_w_mem: fx.Tensor,  # [conv_dim, 4] bf16 contiguous
        conv_state_mem: fx.Tensor,  # [slots, conv_dim, 3] bf16 (inner contiguous)
        cache_idx_mem: fx.Tensor,  # int32 [N]
        has_init_mem: fx.Tensor,  # int32 [N]
        cu_mem: fx.Tensor,  # int32 [N + 1]
        q_mem: fx.Tensor,  # bf16 [T, H, D]
        k_mem: fx.Tensor,  # bf16 [T, H, D]
        v_mem: fx.Tensor,  # bf16 [T, HV, D]
        stride_x_tok: fx.Int32,
        stride_conv_slot: fx.Int64,
        max_chunks: fx.Int32,
    ):
        x = GTensor(x_mem, dtype=T.bf16, shape=(-1,))
        conv_w = GTensor(conv_w_mem, dtype=T.bf16, shape=(-1,))

        tid = fx.thread_idx.x
        chunk = fx.block_idx.x
        grp = fx.block_idx.y
        seq = fx.block_idx.z
        start = _sload_i32(cu_mem, seq)
        seqlen = _sload_i32(cu_mem, seq + fx.Int32(1)) - start
        slot = _sload_i32(cache_idx_mem, seq)
        has_init = _sload_i32(has_init_mem, seq) != fx.Int32(0)

        oct_ = tid % fx.Int32(_LANES_PER_TOK)
        tgi = tid // fx.Int32(_LANES_PER_TOK)
        tok0 = chunk * fx.Int32(CHUNK) + tgi * fx.Int32(TPT)  # sequence-local

        is_q = grp < fx.Int32(H)
        is_qk = grp < fx.Int32(2 * H)
        ch0 = is_qk.select(grp * fx.Int32(D), fx.Int32(QK_DIM) + (grp - fx.Int32(2 * H)) * fx.Int32(D))
        ch = ch0 + oct_ * fx.Int32(_OCT)
        qk_head_off = (grp % fx.Int32(H)) * fx.Int32(D * 2) + oct_ * fx.Int32(16)
        v_head_off = (grp - fx.Int32(2 * H)) * fx.Int32(D * 2) + oct_ * fx.Int32(16)

        # waves whose 4 token groups all start past the sequence end have nothing to do
        wave = fx.Int32(rocdl.readfirstlane(T.i32, _to_raw(fx.Int32(tid // fx.Int32(64)))))
        wave_tok0 = chunk * fx.Int32(CHUNK) + wave * fx.Int32(4 * TPT)
        active = (wave_tok0 < seqlen) & (slot >= fx.Int32(0))
        act_if = scf.IfOp(_to_raw(active), results_=[], has_else=False)
        with ir.InsertionPoint(act_if.then_block):
            stride2 = stride_x_tok * fx.Int32(2)
            x_seq = _rsrc_at(
                GTensor.get_llvm_ptr(None, x_mem, fx.Int64(start) * fx.Int64(stride2)),
                fx.Int64(seqlen) * fx.Int64(stride2),
            )
            xoff = tok0 * stride2 + ch * fx.Int32(2)
            # halo rows tok0-3 .. tok0-1 (negative offsets in the vector offset); before the
            # sequence start / past its end rows read as +0.0 and only feed tokens that are
            # never stored
            rows = [_ld16(x_seq, xoff - fx.Int32(3 - r) * stride2) for r in range_constexpr(3)]
            wl = [_ld16(conv_w.rsrc, ch * fx.Int32(8) + fx.Int32(16 * i)) for i in range_constexpr(4)]
            cs = GTensor(
                conv_state_mem,
                dtype=T.bf16,
                shape=(-1,),
                static_bytes_offset_i64=fx.Int64(slot) * stride_conv_slot * fx.Int64(2),
            )
            halo = _init_halo(cs, ch, tgi, rows, chunk, has_init)
            _final_state(cs, x, ch, start, seqlen, stride_x_tok, has_init,
                         (chunk == fx.Int32(0)) & (tgi == fx.Int32(0)))
            W, Wv, wave_ok = _weights(wl)

            # one output view (q, k or v rows of this sequence) for both paths
            qk_b = fx.Int64(start) * fx.Int64(QK_ROW)
            qk_addr = mlir_arith.SelectOp(
                _to_raw(is_q),
                GTensor.get_llvm_ptr(None, q_mem, qk_b),
                GTensor.get_llvm_ptr(None, k_mem, qk_b),
            ).result
            o_addr = mlir_arith.SelectOp(
                _to_raw(is_qk),
                qk_addr,
                GTensor.get_llvm_ptr(None, v_mem, fx.Int64(start) * fx.Int64(V_ROW)),
            ).result
            o_rowb = is_qk.select(fx.Int32(QK_ROW), fx.Int32(V_ROW))
            o_seq = _rsrc_at(o_addr, fx.Int64(seqlen) * fx.Int64(o_rowb))

            ctx = _Ctx()
            ctx.W, ctx.Wv, ctx.x_seq, ctx.xoff, ctx.stride2 = W, Wv, x_seq, xoff, stride2
            ctx.o_seq, ctx.o_rowb, ctx.is_qk, ctx.eps, ctx.tpt = o_seq, o_rowb, is_qk, l2_eps, TPT
            ctx.ooff = tok0 * o_rowb + is_qk.select(qk_head_off, v_head_off)
            ctx.odd_lane = (oct_ & fx.Int32(1)) != fx.Int32(0)
            ctx.halo = [_unpack_row(halo[r]) for r in range(3)]

            fast_if = scf.IfOp(_to_raw(wave_ok), results_=[], has_else=True)
            with ir.InsertionPoint(fast_if.then_block):
                _emit_tokens(_conv_fast, ctx)
                scf.YieldOp([])
            with ir.InsertionPoint(fast_if.else_block):
                # some lane of this wave has |w| > 2^111 (w * 65537 overflows) or NaN; the
                # weights are reloaded (glc: not merged with the loads above) so nothing but
                # the halo is live into this cold path
                wl2 = [fx.Vector(rocdl.raw_ptr_buffer_load(
                    T.vec(4, T.i32), conv_w.rsrc, _to_raw(ch * fx.Int32(8) + fx.Int32(16 * i)),
                    _to_raw(fx.Int32(0)), 1)) for i in range(4)]
                ctx.W = _weights(wl2)[0]
                _emit_tokens(_conv_ref, ctx)
                scf.YieldOp([])
            scf.YieldOp([])

    @flyc.jit
    def launch(
        x_mem: fx.Tensor,
        conv_w_mem: fx.Tensor,
        conv_state_mem: fx.Tensor,
        cache_idx_mem: fx.Tensor,
        has_init_mem: fx.Tensor,
        cu_mem: fx.Tensor,
        q_mem: fx.Tensor,
        k_mem: fx.Tensor,
        v_mem: fx.Tensor,
        stride_x_tok: fx.Int32,
        stride_conv_slot: fx.Int64,
        max_chunks: fx.Int32,
        num_seqs: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            x_mem, conv_w_mem, conv_state_mem, cache_idx_mem, has_init_mem, cu_mem,
            q_mem, k_mem, v_mem, stride_x_tok, stride_conv_slot, max_chunks,
        ).launch(grid=(max_chunks, NG, num_seqs), block=(_NT, 1, 1), stream=stream)

    launch.compile_hints = {
        # 168 VGPRs: 3 waves per SIMD
        "waves_per_eu": 3,
        "llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16},
    }
    return launch


CHUNK_TOKENS = chunk_tokens(8)  # default tokens_per_thread
__all__ = ["create_gdn_prefill_front_kernel", "chunk_tokens", "CHUNK_TOKENS"]
