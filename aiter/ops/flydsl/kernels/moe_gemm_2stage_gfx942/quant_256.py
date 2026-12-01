# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""BF16 -> FP8 FNUZ per-row quantization for 256-channel MoE activations.

Each 32-lane subgroup owns one complete row. Several rows share a block;
the row maximum never crosses a subgroup and needs no LDS or block barrier.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from .common import get_device_cache_key
from .common import torch_tensor_to_pointer as _ptr


@functools.cache
def _compile(device_key, rows_per_block):
    del device_key
    assert rows_per_block in (1, 2, 4, 8)
    threads = 32 * rows_per_block

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def quant_rows256(A: fx.Pointer, B: fx.Pointer, S: fx.Pointer, rows: fx.Int32):
        tid = fx.thread_idx.x
        row = fx.block_idx.x * rows_per_block + tid // 32
        lane = tid % 32
        if row < rows:
            offset = fx.Int64(row) * 256 + lane * 8
            src = fx.make_view(A + offset, fx.make_layout(8, 1))
            dst = fx.make_view(B + offset, fx.make_layout(8, 1))
            values = fx.make_fragment_like(src)
            fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), A.dtype), src, values)
            value_vec = values.load().to(fx.Float32)
            amax = fx.math.absf(value_vec).reduce(fx.ReductionOp.MAX, fx.Float32(0.0))
            for distance in fx.range_constexpr(5):
                amax = amax.maximumf(amax.shuffle_xor(1 << distance, 32))
            scale = amax * fx.Float32(1.0 / 240.0)
            if lane == 0:
                S[row] = scale
            # HIP builds this path with a native reciprocal. IEEE division's
            # refinement can move FP8 half-way cases across the rounding boundary.
            inv = fx.Float32(rocdl.rcp(T.f32, _raw(scale)))
            scaled = value_vec * inv
            # Match HIP's v_med3 operand order, including scale=0 rows.
            # math.clampf has different NaN semantics unless fast-math is used.
            scaled = [
                fx.Float32(
                    rocdl.fmed3(
                        T.f32,
                        _raw(scaled[j]),
                        _raw(fx.Float32(-240.0)),
                        _raw(fx.Float32(240.0)),
                    )
                )
                for j in fx.range_constexpr(8)
            ]
            packed = []
            # The existing per-tensor kernel uses the same native gfx942 FP8
            # packing intrinsic; FlyDSL0.3.2 has no equivalent packed cast API.
            for group in fx.range_constexpr(2):
                j = group * 4
                lo = rocdl.cvt_pk_fp8_f32(
                    T.i32, _raw(scaled[j]), _raw(scaled[j + 1]), fx.Int32(0), False
                )
                hi = rocdl.cvt_pk_fp8_f32(
                    T.i32, _raw(scaled[j + 2]), _raw(scaled[j + 3]), lo, True
                )
                packed.append(fx.Int32(hi))
            out = fx.make_fragment_like(dst)
            out.store(Vec.from_elements(packed, fx.Int32).bitcast(fx.Uint8))
            fx.copy(fx.make_copy_atom(fx.UniversalCopy64b(), B.dtype), out, dst)

    @flyc.jit
    def launch(
        A: fx.Pointer, B: fx.Pointer, S: fx.Pointer, rows: fx.Int32, stream: fx.Stream
    ):
        quant_rows256(A, B, S, rows).launch(
            grid=((rows + rows_per_block - 1) // rows_per_block, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    return launch


def quant_per_row_256(x: torch.Tensor, *, rows_per_block=4):
    assert x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
    assert x.ndim == 2 and x.shape[1] == 256
    y = torch.empty_like(x, dtype=torch.float8_e4m3fnuz)
    scale = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    if x.shape[0]:
        _run_compiled(
            _compile(get_device_cache_key(), rows_per_block),
            _ptr(x),
            _ptr(y),
            _ptr(scale),
            x.shape[0],
            torch.cuda.current_stream(),
        )
    return y, scale
