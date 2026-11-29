# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Qwen3.8 BF16 gated residual read for gfx942."""

from functools import cache
from threading import Lock

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime_for_device
from aiter.ops.shuffle import shuffle_weight

from .kernels.gr_read.common import (
    DECODE_MAX_ROWS,
    DECODE_SPLIT_K,
    C,
    H,
    K,
    R,
    prefill_config,
)
from .kernels.gr_read.down import make_decode_down, make_down
from .kernels.gr_read.up import make_decode_up, make_up
from .kernels.tensor_shim import _run_compiled, current_stream_arg

__all__ = ["gr_read", "prepare_gr_read_weights"]

_compile_lock = Lock()


def prepare_gr_read_weights(w_down, w_up):
    """Pack BF16 [320,10240] and [10240,320] weights once after loading.

    The original weights are untouched. The packed tensors are shared by
    decode and prefill and should be treated as read-only during inference.
    """
    if w_down.shape != (R, K) or w_up.shape != (K, R):
        raise ValueError("GR read expects weights shaped [320,10240] and [10240,320]")
    if w_down.dtype != torch.bfloat16 or w_up.dtype != torch.bfloat16:
        raise ValueError("GR read weights must be BF16")
    if w_down.device != w_up.device:
        raise ValueError("GR read weights must share a device")

    # Up groups each set of four H64 streams together for the gated reduction.
    up = (
        w_up.detach()
        .reshape(C, H // 64, 2, 4, 2, 4, R)
        .permute(1, 0, 2, 4, 3, 5, 6)
        .contiguous()
        .view(K, R)
    )
    return (
        shuffle_weight(w_down.detach().contiguous()).view(-1),
        shuffle_weight(up).view(-1),
    )


@cache
def _device_cus(device):
    arch = get_gfx_runtime_for_device(device)
    if arch != "gfx942":
        raise ValueError(f"GR read requires gfx942, got {arch}")
    return torch.cuda.get_device_properties(device).multi_processor_count


@cache
def _prefill_launcher(device, config):
    down_config, up_config, swizzle = config
    dm, dw, dn, dk = down_config
    um, un = up_config
    down = make_down(
        n_splits=dn, block_m=dm, num_waves=dw, block_k=dk, swizzle_shift=swizzle
    )
    up = make_up(n_splits=un, block_m=um)

    @flyc.jit
    def launch(
        x: fx.Tensor,
        wd: fx.Tensor,
        wu: fx.Tensor,
        p: fx.Tensor,
        y: fx.Tensor,
        rows: fx.Int64,
        stream: fx.Stream,
    ):
        down(x, wd, p, rows, stream)
        up(x, wu, p, y, rows, stream)

    # Prefill Up depends on instruction scheduling across the two-stage pipeline.
    launch.compile_hints["llvm_options"] = {"vectorize-slp": False}
    launch.compile_hints["gr_read_device"] = device
    return launch


@cache
def _decode_launcher(device, rows):
    down, up = make_decode_down(rows), make_decode_up(rows)

    @flyc.jit
    def launch(
        x: fx.Tensor,
        wd: fx.Tensor,
        wu: fx.Tensor,
        p: fx.Tensor,
        y: fx.Tensor,
        stream: fx.Stream,
    ):
        down(x, wd, p, stream)
        up(x, wu, p, y, stream)

    launch.compile_hints["gr_read_device"] = device
    return launch


def _check_buffer(tensor, shape, device, name):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.shape != shape
        or tensor.dtype != torch.bfloat16
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous BF16 {shape} on {device}")
    if tensor.numel() and tensor.data_ptr() % 16:
        raise ValueError(f"{name} must start at a 16-byte-aligned address")


def gr_read(x, packed_down, packed_up, *, output=None):
    """Mix contiguous BF16 normalized input [T,10240] into [T,2560] on gfx942.

    Use packed weights from :func:`prepare_gr_read_weights`. If supplied,
    ``output`` is written and returned and must not overlap any input.
    Run the needed row counts on each device before capturing a graph.
    The caller is responsible for Torch's usual cross-stream synchronization.
    """
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] != K:
        raise ValueError("GR read expects an input of shape [T,10240]")
    if not x.is_cuda or torch.version.hip is None:
        raise ValueError("GR read requires a ROCm device")
    rows, device = x.shape[0], x.device
    _check_buffer(x, (rows, K), device, "x")
    _check_buffer(packed_down, (K * R,), device, "packed_down")
    _check_buffer(packed_up, (K * R,), device, "packed_up")
    inputs = (x, packed_down, packed_up)
    if output is not None:
        _check_buffer(output, (rows, H), device, "output")
        if rows:
            begin = output.data_ptr()
            end = begin + 2 * rows * H
            for tensor in inputs:
                address = tensor.data_ptr()
                if begin < address + 2 * tensor.numel() and address < end:
                    raise ValueError("output must not overlap x or the packed weights")
    if torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad for tensor in (*inputs, output)
    ):
        raise ValueError("GR read is inference-only")
    compute_units = _device_cus(device)
    if rows == 0:
        return x.new_empty((0, H)) if output is None else output
    if torch.cuda.current_device() != device.index:
        with torch.cuda.device(device):
            return gr_read(x, packed_down, packed_up, output=output)

    if output is None:
        output = x.new_empty((rows, H))
    stream = current_stream_arg(device)
    if rows <= DECODE_MAX_ROWS:
        launch = _decode_launcher(device.index, rows)
        partial = x.new_empty((DECODE_SPLIT_K * rows * R,), dtype=torch.float32)
        args = (x.view(-1), packed_down, packed_up, partial, output.view(-1), stream)
    else:
        launch = _prefill_launcher(device.index, prefill_config(rows, compute_units))
        partial = x.new_empty((rows, R))
        args = (x, packed_down, packed_up, partial, output, rows, stream)

    if getattr(launch, "_cf", None) is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm GR read on this device before graph capture")
        with _compile_lock:
            _run_compiled(launch, *args)
    else:
        _run_compiled(launch, *args)
    return output
