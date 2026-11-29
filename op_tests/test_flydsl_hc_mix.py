# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness and performance for gfx950 HC mix and gfx942 Qwen3.8 GR read.

    x   : [M(tokens), K]  bf16, K = HC * hidden (HC = 4 branches)
    down: [R, K]          bf16
    up  : [K, R]          bf16
    y   : [M, K / 4] = mean_hc(sigmoid(silu(x @ down.T / 4) @ up.T) * x)

Weights are packed before timing. The gfx942 sweep includes the PyHIP GR read
baseline when installed. The Qwen3.8 shape is K=10240, R=320.

Run:
    python op_tests/test_flydsl_hc_mix.py
    python op_tests/test_flydsl_hc_mix.py -m 1 4 -s 10240,320
    pytest op_tests/test_flydsl_hc_mix.py -q
"""

import argparse
import itertools
import sys
from statistics import median

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime, get_gfx_runtime_for_device
from aiter.ops.flydsl.gr_read import gr_read, prepare_gr_read_weights
from aiter.ops.flydsl.hc_mix import hc_mix, pack_hc_weights
from aiter.test_common import benchmark, checkAllclose, run_perftest

requires_gfx950 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="FlyDSL hc_mix requires gfx950",
)
requires_gfx942 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx942",
    reason="FlyDSL gr_read requires gfx942",
)

SEED = 11
ATOL = 0.004
RTOL = 0.01


def make_inputs(m, k=10240, r=320, scale=0.02):
    x = torch.randn(m, k, dtype=dtypes.bf16, device="cuda")
    d = torch.randn(r, k, dtype=x.dtype, device=x.device) * scale
    u = torch.randn(k, r, dtype=x.dtype, device=x.device) * scale
    return x, d, u


def run_torch(x, d, u):
    # CuTe casts after SiLU, then keeps logits, sigmoid and weighted sum FP32.
    t = F.silu(x.double() @ d.double().T / 4).bfloat16().double()
    return (
        ((t @ u.double().T).sigmoid() * x.double())
        .view(x.shape[0], 4, -1)
        .mean(1)
        .bfloat16()
    )


def check(x, d, u, y, atol=ATOL, msg="hc_mix"):
    return checkAllclose(
        run_torch(x, d, u).to(dtypes.fp32),
        y.to(dtypes.fp32),
        rtol=RTOL,
        atol=atol,
        msg=msg,
    )


@benchmark()
def test_hc_mix(m, k, r):
    torch.manual_seed(SEED)
    x, d, u = make_inputs(m, k, r)
    dp, up = pack_hc_weights(d, u)

    candidates = {"flydsl": hc_mix}

    flops = 2 * m * k * r * 2  # down [M,K]x[K,R] + up [M,R]x[R,K]
    nbytes = (m * k + 2 * k * r + m * k // 4) * x.element_size()  # x + d + u + y

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        # Positional tensors so run_perftest rotates x and the weights, matching
        # the model's per-layer weights arriving cold from HBM.
        y, us = run_perftest(fn, x, dp, up)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = check(x, d, u, y, msg=f"{name}: m={m} k={k} r={r}")
    return ret


test_hc_mix.__test__ = False


@pytest.mark.parametrize("m", [1, 2, 4, 7, 15, 16, 17, 32, 33, 64, 100, 128])
@pytest.mark.parametrize("k,r", [(2048, 32), (8192, 128), (10240, 320)])
@requires_gfx950
def test_correctness(m, k, r):
    torch.manual_seed(SEED)
    x, d, u = make_inputs(m, k, r)
    assert check(x, d, u, hc_mix(x, *pack_hc_weights(d, u))) == 0


@pytest.mark.parametrize("m", [5, 128])
@requires_gfx950
def test_unstaged_operand(monkeypatch, m):
    # Tiles too large for LDS make the up projection read T from global memory.
    import aiter.ops.flydsl.hc_mix as mod

    monkeypatch.setattr(mod, "_LDS_BYTES", 0)
    torch.manual_seed(SEED)
    x, d, u = make_inputs(m)
    assert check(x, d, u, hc_mix(x, *pack_hc_weights(d, u))) == 0


@pytest.mark.parametrize("m", [1, 7, 16])
@pytest.mark.parametrize("k,r", [(2048, 32), (10240, 320)])
@requires_gfx950
def test_fused_reduce(m, k, r):
    torch.manual_seed(SEED)
    x, d, u = make_inputs(m, k, r)
    assert check(x, d, u, hc_mix(x, *pack_hc_weights(d, u), fuse_reduce=True)) == 0


@pytest.mark.parametrize("scale", [0.0, 0.1, 1.0])
@requires_gfx950
def test_gate_range(scale):
    x, d, u = make_inputs(4, scale=scale)
    assert check(x, d, u, hc_mix(x, *pack_hc_weights(d, u)), atol=0.005) == 0


@pytest.mark.parametrize("m", [4, 64])
@requires_gfx950
def test_graph_and_stream_isolation(m):
    # Different concurrent calls must never share split-K scratch or counters.
    data = [make_inputs(m), make_inputs(m)]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    graphs, outputs, packed = [], [], []
    for (x, d, u), stream in zip(data, streams):
        dp, up = pack_hc_weights(d, u)
        # Graphs don't own their inputs: keep the packed weights alive for replay.
        packed.append((dp, up))
        hc_mix(x, dp, up)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs.append(hc_mix(x, dp, up))
        graphs.append(graph)
    for _ in range(12):
        for (x, _, _), stream, graph in zip(data, streams, graphs):
            with torch.cuda.stream(stream):
                x.normal_()
                graph.replay()
        torch.cuda.synchronize()
        for (x, d, u), y in zip(data, outputs):
            assert check(x, d, u, y, msg="hc_mix graph replay") == 0
    snapshots = [y.clone() for y in outputs]
    for graph in graphs:
        graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(snapshots, outputs):
        assert torch.equal(a, b)


@pytest.mark.parametrize("m", [0, 129])
@requires_gfx950
def test_reject_rows(m):
    x, d, u = make_inputs(m)
    with pytest.raises(ValueError):
        hc_mix(x, *pack_hc_weights(d, u))


@requires_gfx950
def test_reject_invalid_arguments():
    x, d, u = make_inputs(1)
    packed = pack_hc_weights(d, u)
    for split in [0, -1, 3]:
        with pytest.raises(ValueError):
            hc_mix(x, *packed, split_k=split)
    with pytest.raises(ValueError):
        hc_mix(x.half(), *packed)
    with pytest.raises(ValueError):
        hc_mix(x, packed[0], packed[1][:-1])
    with pytest.raises(ValueError):
        hc_mix(torch.cat([x] * 17), *packed, fuse_reduce=True)
    with pytest.raises(ValueError):
        pack_hc_weights(d, u, hc=5)


# The TP2 checkpoint replicates four 2560-wide BF16 streams and rank 320
# projections. M is the local token row count, including MTP verify rows.
GR_READ_SHAPE = (10240, 320)
GR_READ_ROWS = (
    0,
    1,
    2,
    16,
    17,
    18,
    19,
    32,
    33,
    40,
    48,
    56,
    63,
    64,
    65,
    96,
    128,
    256,
    512,
    513,
    1024,
    2048,
    2049,
    4096,
    12000,
)


def run_gr_read_reference(x, down, up):
    x = x.double()
    p = x @ down.double().T
    if x.shape[0] > 64:
        p = p.bfloat16().double()
    p = F.silu(p * 0.25)
    if x.shape[0] > 64:
        p = p.bfloat16().double()
    gates = (p @ up.double().T).sigmoid()
    return (gates * x).unflatten(1, (4, 2560)).mean(dim=1).bfloat16()


def check_gr_read(ref, actual):
    err = checkAllclose(
        ref.float(), actual.float(), rtol=RTOL, atol=0.005, msg="GR read"
    )
    assert err == 0
    return err


@benchmark()
def bench_gr_read(m):
    torch.manual_seed(SEED)
    x, down, up = make_inputs(m, *GR_READ_SHAPE)
    ref = run_gr_read_reference(x, down, up)
    candidates = {"aiter": (gr_read, prepare_gr_read_weights)}
    try:
        from pyhip.ops.gr_read import gr_read as pyhip_read
        from pyhip.ops.gr_read import prepare_weights
    except ModuleNotFoundError as exc:
        if exc.name != "pyhip":
            raise
    else:
        candidates["pyhip"] = (pyhip_read, prepare_weights)

    k, r = GR_READ_SHAPE
    flops = 4 * m * k * r
    nbytes = (m * k + 2 * k * r + m * k // 4) * x.element_size()
    prepared = {
        name: (read, pack(down, up), torch.empty_like(ref))
        for name, (read, pack) in candidates.items()
    }
    for read, packed, out in prepared.values():
        read(x, *packed, output=out)
    torch.cuda.synchronize()

    samples = {name: [] for name in prepared}
    for round_index in range(3 if len(prepared) > 1 else 1):
        order = prepared if round_index % 2 == 0 else reversed(prepared)
        for name in order:
            read, packed, out = prepared[name]
            out.fill_(float("nan"))
            _, us = run_perftest(
                read,
                x,
                *packed,
                output=out,
                num_rotate_args=64,
                testGraph=m <= 128,
            )
            samples[name].append(us)

    ret = {"gfx": get_gfx_runtime()}
    for name, (_, _, out) in prepared.items():
        us = median(samples[name])
        ret[f"{name} err"] = check_gr_read(ref, out)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
    return ret


@pytest.fixture(scope="module")
def gr_read_weights():
    torch.manual_seed(SEED)
    _, down, up = make_inputs(0, *GR_READ_SHAPE)
    return down, up, prepare_gr_read_weights(down, up)


@requires_gfx942
@pytest.mark.parametrize("m", GR_READ_ROWS)
def test_gr_read_correctness(m, gr_read_weights):
    down, up, packed = gr_read_weights
    x = torch.randn((m, 10240), dtype=torch.bfloat16, device=down.device)
    ref = run_gr_read_reference(x, down, up)
    out = torch.full_like(ref, float("nan"))
    assert gr_read(x, *packed, output=out) is out
    check_gr_read(ref, out)
    check_gr_read(ref, gr_read(x, *packed))


@requires_gfx942
def test_gr_read_packed_weights_and_input_are_read_only(gr_read_weights):
    down, up, packed = gr_read_weights
    copies = [tensor.clone() for tensor in (down, up, *packed)]
    for a, b in zip(prepare_gr_read_weights(down, up), packed, strict=True):
        assert torch.equal(a, b)
    x = torch.randn((64, 10240), dtype=torch.bfloat16, device=down.device)
    original_x = x.clone()
    gr_read(x, *packed)
    torch.cuda.synchronize()
    assert torch.equal(x, original_x)
    for tensor, copy in zip((down, up, *packed), copies, strict=True):
        assert torch.equal(tensor, copy)


@requires_gfx942
@pytest.mark.parametrize("m", [1, 33, 64, 65, 128])
def test_gr_read_graph_and_stream_isolation(m, gr_read_weights):
    down, up, packed = gr_read_weights
    x = [
        torch.randn((m, 10240), device=down.device, dtype=down.dtype) for _ in range(2)
    ]
    outputs = [torch.empty((m, 2560), device=down.device, dtype=down.dtype) for _ in x]
    gr_read(x[0], *packed)
    torch.cuda.synchronize()
    streams = [torch.cuda.Stream() for _ in x]
    graphs = [torch.cuda.CUDAGraph() for _ in x]
    for src, out, stream, graph in zip(x, outputs, streams, graphs, strict=True):
        with torch.cuda.graph(graph, stream=stream):
            gr_read(src, *packed, output=out)
    for _ in range(3):
        for src, out, stream, graph in zip(x, outputs, streams, graphs, strict=True):
            with torch.cuda.stream(stream):
                src.normal_()
                out.fill_(float("nan"))
                graph.replay()
        torch.cuda.synchronize()
        for src, out in zip(x, outputs, strict=True):
            check_gr_read(run_gr_read_reference(src, down, up), out)


@requires_gfx942
def test_gr_read_dispatch_boundary(monkeypatch, gr_read_weights):
    from aiter.ops.flydsl import gr_read as op

    _, _, packed = gr_read_weights
    dispatch = []

    def observe(name):
        launch = getattr(op, name)

        def wrapper(*args):
            dispatch.append(name)
            return launch(*args)

        monkeypatch.setattr(op, name, wrapper)

    observe("_decode_launcher")
    observe("_prefill_launcher")
    for m in (64, 65):
        x = torch.zeros((m, 10240), device=packed[0].device, dtype=torch.bfloat16)
        gr_read(x, *packed)
    assert dispatch == ["_decode_launcher", "_prefill_launcher"]
    torch.cuda.synchronize()


@requires_gfx942
@pytest.mark.parametrize("m", [19, 65])
def test_gr_read_device_isolation(m, gr_read_weights):
    if torch.cuda.device_count() < 2 or get_gfx_runtime_for_device(1) != "gfx942":
        pytest.skip("requires two gfx942 GPUs")
    down, up, packed = gr_read_weights
    x = torch.randn((m, 10240), device=down.device, dtype=down.dtype)
    other = torch.device("cuda", 1)
    x_other = x.to(other)
    packed_other = tuple(weight.to(other) for weight in packed)
    gr_read(x, *packed)
    check_gr_read(
        run_gr_read_reference(x, down, up), gr_read(x_other, *packed_other).to(x.device)
    )
    check_gr_read(run_gr_read_reference(x, down, up), gr_read(x, *packed))


@requires_gfx942
def test_gr_read_reject_invalid_arguments(gr_read_weights):
    down, up, packed = gr_read_weights
    device = down.device
    x = torch.empty((2, 10240), dtype=down.dtype, device=device)
    misaligned = torch.empty(x.numel() + 1, dtype=x.dtype, device=device)[1:].view_as(x)
    with pytest.raises(ValueError, match="overlap"):
        gr_read(x, *packed, output=x.view(-1)[: 2 * 2560].view(2, 2560))
    with pytest.raises(ValueError, match="16-byte-aligned"):
        gr_read(misaligned, *packed)
    with pytest.raises(ValueError, match="contiguous"):
        gr_read(x.T.contiguous().T, *packed)
    with pytest.raises(ValueError, match="BF16"):
        gr_read(x.half(), *packed)
    with pytest.raises(ValueError, match="on cuda"):
        gr_read(x, packed[0].cpu(), packed[1])
    with pytest.raises(ValueError, match="packed_up"):
        gr_read(x, packed[0], packed[1][:-1])
    with pytest.raises(ValueError, match="inference-only"):
        gr_read(x.requires_grad_(), *packed)
    with pytest.raises(ValueError, match="weights shaped"):
        prepare_gr_read_weights(down[:-1], up)


def main():
    gfx = get_gfx_runtime()
    if gfx not in ("gfx942", "gfx950"):
        aiter.logger.warning(
            "flydsl hc_mix unsupported on %s; skipping", get_gfx_runtime()
        )
        return 0

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL hc_mix correctness and perf",
    )
    parser.add_argument(
        "-m",
        "--m",
        type=int,
        nargs="*",
        default=(
            [1, 2, 16, 32, 40, 48, 64, 65, 128, 256, 512, 2048, 4096]
            if gfx == "gfx942"
            else [1, 2, 4, 8, 16]
        ),
        help="Local token rows, e.g. -m 1 4",
    )
    parser.add_argument(
        "-s",
        "--kr",
        type=dtypes.str2tuple,
        nargs="*",
        default=(
            [GR_READ_SHAPE]
            if gfx == "gfx942"
            else [(2048, 32), (8192, 128), GR_READ_SHAPE]
        ),
        help="""K (HC * hidden), R (HC rank).
    e.g.: -s 10240,320""",
    )
    args = parser.parse_args()

    if gfx == "gfx942" and args.kr != [GR_READ_SHAPE]:
        parser.error("gfx942 GR read uses K=10240, R=320")

    aiter.logger.info("hc_mix: running correctness checks...")
    status = pytest.main([__file__, "-q", "-p", "no:cacheprovider"])
    if status != pytest.ExitCode.OK:
        aiter.logger.error(
            "hc_mix: checks failed (pytest exit %s); skipping perf sweep", int(status)
        )
        return 1

    if gfx == "gfx942":
        rows = [bench_gr_read(m) for m in args.m if m > 0]
    else:
        rows = [
            test_hc_mix(m, k, r) for (k, r), m in itertools.product(args.kr, args.m)
        ]
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "flydsl hc_mix summary (markdown):\n%s", df.to_markdown(index=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
