# SPDX-License-Identifier: MIT
# Adapted from PyHIP GR Read (tingqli/pyhip@92089302e). See LICENSE in this directory.
"""Prefill GEMM layout and scheduled gfx942 memory instructions."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import rocdl

from ..kernels_common import LOG2E


def _weight_view(pointer, n, k):
    return fx.make_view(
        pointer,
        fx.make_layout(((16, n // 16), (8, 4, k // 32)), ((8, 16 * k), (1, 128, 512))),
    )


def _sigmoid(value):
    exponent = fx.Float32(rocdl.exp2(fx.Float32.ir_type, (-value * LOG2E).ir_value()))
    return fx.Float32(rocdl.rcp(fx.Float32.ir_type, (1.0 + exponent).ir_value()))


def _pin_v(value):
    # The tied VGPR operand keeps the scheduled value materialized across stages.
    return fx.Int32(
        llvm.inline_asm(
            fx.Int32.ir_type, [value.ir_value()], "", "=v,0", has_side_effects=True
        )
    )


def _schedule_boundary():
    # Preserve the upstream side-effect boundary in addition to the scheduler
    # barriers. FlyDSL has no typed operation for an empty side-effecting asm.
    rocdl.sched_barrier(0)
    llvm.inline_asm(ir.Type.parse("!llvm.void"), [], "", "", has_side_effects=True)
    rocdl.sched_barrier(0)


def _priority(value):
    rocdl.sched_barrier(0)
    rocdl.s_setprio(value)
    rocdl.sched_barrier(0)


def _barrier():
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)


def _load(resource, address, scalar_offset, *, words=4, cache_modifier=0):
    # Copy atoms expose one address, while this schedule keeps the lane byte
    # address in a VGPR and the packet byte address in the instruction's soffset.
    result = rocdl.RawPtrBufferLoadOp(
        ir.VectorType.get([words], fx.Int32.ir_type),
        resource,
        address.ir_value(),
        fx.Int32(scalar_offset).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, cache_modifier),
    ).result
    return fx.Vector(result)


def _store(resource, address, value, scalar_offset, *, cache_modifier):
    # Keep the same separate voffset and soffset as the paired loads.
    rocdl.RawPtrBufferStoreOp(
        value.ir_value(),
        resource,
        address.ir_value(),
        fx.Int32(scalar_offset).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, cache_modifier),
    )


def _ds_read(address, offset):
    # Use the DS immediate offset and memory clobber of the prefetch schedule.
    result = llvm.inline_asm(
        ir.VectorType.get([4], fx.Int32.ir_type),
        [address.ir_value()],
        f"ds_read_b128 $0, $1 offset:{offset}",
        "=v,v,~{memory}",
        has_side_effects=True,
    )
    return fx.Vector(result)


def _ds_write(address, value, offset, *, width=128):
    # Match the immediate offset and ordered side effects of _ds_read.
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [address.ir_value(), value.ir_value()],
        f"ds_write_b{width} $0, $1 offset:{offset}",
        "v,v,~{memory}",
        has_side_effects=True,
    )


def _mfma(a, b, acc):
    # The Up pipeline carries the raw VGPR vectors across its scheduled stages.
    return fx.Vector(
        rocdl.mfma_f32_16x16x16bf16_1k(
            acc.ir_value().type,
            [
                a.bitcast(fx.Int16).ir_value(),
                b.bitcast(fx.Int16).ir_value(),
                acc.ir_value(),
                0,
                0,
                0,
            ],
        )
    )


def _pack_bf16(lo, hi):
    # The prefill epilogue uses round-half-up. Pin the permute at this point
    # in the schedule so it cannot be sunk past the following wait.
    bias = fx.Uint32(0x8000)
    selector = fx.Uint32(0x07060302)
    return fx.Int32(
        llvm.inline_asm(
            fx.Int32.ir_type,
            [
                (hi.bitcast(fx.Uint32) + bias).ir_value(),
                (lo.bitcast(fx.Uint32) + bias).ir_value(),
                selector.ir_value(),
            ],
            "v_perm_b32 $0, $1, $2, $3",
            "=v,v,v,s",
            has_side_effects=True,
        )
    )


def _pack_y_mean(lo, hi):
    return _pack_bf16(lo * 0.25, hi * 0.25)
