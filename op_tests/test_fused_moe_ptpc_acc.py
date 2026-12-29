# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FP8 PTPC accuracy: Qwen3.8 / Qwen3.5 FlyDSL and Qwen3.5 asmjit."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

import aiter
from aiter import ActivationType, QuantType
from aiter.fused_moe import fused_moe, fused_topk
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import checkAllclose

torch.set_default_device("cuda")

ACTIVATION = ActivationType.Silu
QUANT_TYPE = QuantType.per_Token
DTYPE = torch.bfloat16
FP8_DTYPE = torch.float8_e4m3fnuz
DIFF_THR = 0.002
# Preserve the source asmjit test's BF16-reference criterion, independently of
# the stricter existing Flash Next criterion. No activation quant in this ref.
ASMJIT_DIFF_THR = 0.02
CONFIG_CSV = (
    Path(__file__).resolve().parents[1]
    / "aiter/configs/model_configs/qwen3_8_flash_next_fp8_ptpc_tuned_fmoe.csv"
)

FLYDSL_CONFIGS = {
    (2560, 640, 513, 11): "qwen3_8_flash_next_tp1",
    (2560, 320, 513, 11): "qwen3_8_flash_next_tp2",
    (2560, 192, 513, 11): "qwen3_8_flash_next_tp4",
    (2048, 256, 257, 9): "qwen3_5_35b_tp2",
}
QWEN35_FLYDSL_CSV = CONFIG_CSV.with_name(
    "qwen3_5_35b_fp8_ptpc_tuned_fmoe_tp1_tp2.csv"
)
ASMJIT_CONFIGS = {
    (4096, 128, 513, 11): "qwen3_5_397b_tp8",
    (3072, 128, 257, 9): "qwen3_5_122b_tp8",
    (2048, 128, 257, 9): "qwen3_5_35b_tp4",
}
ASMJIT_CSVS = [
    CONFIG_CSV.with_name(f"qwen3_5_{model}_fp8_ptpc_tuned_fmoe.csv")
    for model in ("397b", "122b", "35b")
]


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    if denominator.item() == 0:
        return 0.0
    similarity = 2 * (x * y).sum() / denominator
    return float(1 - similarity)


def load_selected_cases(
    config_csv: Path,
    models: set[str] | None,
    tokens: set[int] | None,
) -> list[dict[str, Any]]:
    cases = []
    with config_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            inter_dim = int(row["inter_dim"])
            kernel_name = row["kernelName1"]
            shape = tuple(
                int(row[key]) for key in ("model_dim", "inter_dim", "expert", "topk")
            )
            if kernel_name.startswith("impl__asmjit_gfx942__"):
                backend = "asmjit"
                model = ASMJIT_CONFIGS.get(shape)
            elif kernel_name.startswith("impl__flydsl_gfx942__"):
                backend = "flydsl"
                model = FLYDSL_CONFIGS.get(shape)
            else:
                continue
            if model is None or (models is not None and model not in models):
                continue

            token = int(row["token"])
            if tokens is not None and token not in tokens:
                continue

            config_string = kernel_name.split("__", 2)[2]

            cases.append(
                {
                    "model": model,
                    "backend": backend,
                    "config": config_string,
                    "token": token,
                    "hidden_size": int(row["model_dim"]),
                    "inter_dim": inter_dim,
                    "expert": int(row["expert"]),
                    "topk": int(row["topk"]),
                }
            )
    return sorted(
        cases,
        key=lambda case: (
            -case["inter_dim"],
            case["token"],
            case["backend"],
        ),
    )


def get_torch_ref(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    batch_size, hidden_size = hidden_states.shape
    num_experts, n1, _ = w1.shape
    inter_dim = n1 // 2
    output = torch.zeros(
        batch_size,
        hidden_size,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )

    expert_mask = torch.nn.functional.one_hot(
        topk_ids.to(torch.long), num_classes=num_experts
    ).permute(2, 1, 0)
    for expert_id in range(num_experts):
        topk_slot, token_id = torch.where(expert_mask[expert_id])
        if token_id.numel() == 0:
            continue
        gate_proj = w1[expert_id, :inter_dim].t()
        up_proj = w1[expert_id, inter_dim:].t()
        down_proj = w2[expert_id].t()
        hidden = hidden_states[token_id]
        expert_output = (
            torch.nn.functional.silu(hidden @ gate_proj) * (hidden @ up_proj)
        ) @ down_proj
        output.index_add_(
            0,
            token_id,
            (expert_output * topk_weight[token_id, topk_slot, None]).to(output.dtype),
        )
    return output


def quant_expert_weights(w_bf16: torch.Tensor):
    quant = aiter.get_torch_quant(QUANT_TYPE)
    w_fp8, w_scale = quant(w_bf16, quant_dtype=FP8_DTYPE)
    w_ref = (w_fp8.to(DTYPE) * w_scale).to(DTYPE)
    w_kernel = shuffle_weight(w_fp8.clone(), layout=(16, 16))
    return w_kernel, w_scale, w_ref


def build_weights(expert: int, inter_dim: int, hidden_size: int):
    torch.manual_seed(42)
    w1_bf16 = torch.randn(expert, inter_dim * 2, hidden_size, dtype=DTYPE)
    w2_bf16 = torch.randn(expert, hidden_size, inter_dim, dtype=DTYPE)
    w1_kernel, w1_scale, w1_ref = quant_expert_weights(w1_bf16)
    w2_kernel, w2_scale, w2_ref = quant_expert_weights(w2_bf16)
    return w1_kernel, w2_kernel, w1_scale, w2_scale, w1_ref, w2_ref


def build_inputs(
    token: int,
    expert: int,
    topk: int,
    hidden_size: int,
    *,
    shared_expert: bool = False,
):
    torch.manual_seed(token)
    hidden_states = (
        torch.randn(token, hidden_size, dtype=DTYPE, device="cuda") + 1
    ) * 0.001
    if shared_expert:
        # Keep the source asmjit test's signed routing weights. The final expert
        # is always present once per token; its weight is not assumed to be 1.
        topk_weight = torch.randn(token, topk, dtype=torch.float32, device="cuda")
        count = token * (topk - 1)
        routed = torch.randperm(expert - 1, dtype=torch.int32, device="cuda")
        routed = routed.repeat((count + expert - 2) // (expert - 1))[:count]
        shared = torch.full((token, 1), expert - 1, dtype=torch.int32, device="cuda")
        topk_ids = torch.cat((routed.reshape(token, topk - 1), shared), dim=1)
        assert ((topk_ids == expert - 1).sum(dim=1) == 1).all()
        return hidden_states, topk_weight, topk_ids
    score = torch.randn(token, expert, dtype=DTYPE, device="cuda")
    topk_weight, topk_ids = fused_topk(
        hidden_states,
        score,
        topk,
        renormalize=True,
    )
    return hidden_states, topk_weight, topk_ids


def run_backend(
    case: dict[str, Any],
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> torch.Tensor:
    if case["backend"] == "asmjit":
        import aiter.fused_moe_asmjit_aot as asmjit

        # Use normal merged-CSV dispatch, not a directly forced configuration.
        # Observe the actual call so a CK/default fallback cannot pass this test.
        with patch.object(
            asmjit, "fused_moe_asmjit_aot", wraps=asmjit.fused_moe_asmjit_aot
        ) as launched:
            output = fused_moe(
                hidden_states,
                w1,
                w2,
                topk_weight,
                topk_ids,
                activation=ACTIVATION,
                quant_type=QUANT_TYPE,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
            )
        assert (
            launched.call_count == 1
        ), "default dispatch did not call asmjit exactly once"
        assert (
            launched.call_args.args[-1] == case["config"]
        ), "default dispatch selected a different asmjit config"
        return output

    from aiter.ops.flydsl.fused_moe_gfx942 import run_flydsl_moe_gfx942

    common_args = (
        hidden_states,
        w1,
        w2,
        topk_weight,
        topk_ids,
        ACTIVATION,
        QUANT_TYPE,
        w1_scale,
        w2_scale,
        None,
        None,
        0,
    )
    return run_flydsl_moe_gfx942(
        *common_args,
        config_string=case["config"],
    )


def run_case(
    case: dict[str, Any],
    weights: tuple[torch.Tensor, ...],
) -> dict[str, Any]:
    w1, w2, w1_scale, w2_scale, w1_ref, w2_ref = weights
    hidden_states, topk_weight, topk_ids = build_inputs(
        case["token"],
        case["expert"],
        case["topk"],
        case["hidden_size"],
        shared_expert=case["backend"] == "asmjit",
    )
    ref_out = get_torch_ref(
        hidden_states,
        w1_ref,
        w2_ref,
        topk_weight,
        topk_ids,
    )
    out = run_backend(
        case,
        hidden_states,
        w1,
        w2,
        topk_weight,
        topk_ids,
        w1_scale,
        w2_scale,
    )
    torch.cuda.synchronize()

    assert out is not None, f"{case['backend']} returned no output"
    assert out.shape == ref_out.shape, f"{out.shape=} {ref_out.shape=}"
    assert torch.isfinite(out).all(), f"{case['backend']} output has NaN/Inf"

    if case["backend"] == "asmjit":
        # Diagnostic only: the source asmjit acceptance metric is calc_diff.
        # Avoid printing a misleading checkAllclose failure for this metric.
        mismatch_ratio = float(
            (~torch.isclose(ref_out, out, rtol=1e-2, atol=1e-2)).float().mean()
        )
    else:
        mismatch_ratio = checkAllclose(
            ref_out,
            out,
            rtol=1e-2,
            atol=1e-2,
            msg=(
                f"{case['model']} token={case['token']} " f"{case['backend']} vs Torch"
            ),
        )
    diff = calc_diff(ref_out, out)
    assert case["backend"] == "asmjit" or mismatch_ratio == 0, (
        f"{case['model']} token={case['token']} {case['backend']} "
        f"mismatch_ratio={mismatch_ratio:.6f}"
    )
    diff_thr = ASMJIT_DIFF_THR if case["backend"] == "asmjit" else DIFF_THR
    assert diff <= diff_thr, (
        f"{case['model']} token={case['token']} {case['backend']} "
        f"diff={diff:.6f} > {diff_thr}"
    )
    aiter.logger.info(
        "%s token=%d backend=%s config=%s diff=%.6f mismatch_ratio=%.6f PASS",
        case["model"],
        case["token"],
        case["backend"],
        case["config"],
        diff,
        mismatch_ratio,
    )
    return {**case, "diff": diff, "mismatch_ratio": mismatch_ratio, "status": "PASS"}


def check_down_epilogue(
    path: str, quant: str, *, inter: int = 256, pattern: str = "rounding"
) -> dict[str, Any]:
    """Check production Down kernels with exact rounding and dense integer products."""
    from aiter.fused_moe import AUX_SORT_OPUS, moe_sorting
    from aiter.jit.utils.chip_info import get_cu_num
    from aiter.ops.flydsl import fused_moe_gfx942 as backend

    assert pattern in ("rounding", "signed_unit")
    hidden, topk = (2560 if pattern == "signed_unit" else 512), 1
    block_m = 256 if path == "8x1" else 64
    # One full 8x1 task per CU plus a tail prevents compact's balancing policy
    # from converting all full tasks into tails on a small regression input.
    token = get_cu_num() * 256 + 64 if path == "8x1_compact" else block_m
    inputs = torch.zeros((token, topk, inter), dtype=DTYPE)
    inputs[:, :, 0] = 1
    weights = torch.zeros((1, hidden, inter), dtype=DTYPE)
    weights[0, :, 0] = torch.where((torch.arange(hidden) // 4) % 2 == 0, 1.0, -1.0)
    # Exact FP32 products: below/above halfway, and both even/odd halfway ties.
    values = torch.tensor(
        [1.0 + 1 / 512, 1.0 + 3 / 512, 1.0 + 1 / 256, 1.0 + 3 / 256],
        dtype=torch.float32,
    )
    if path == "default":
        # This checks both scale-view broadcast branches without requiring the
        # unchanged default epilogue to adopt specialized-Down RNE semantics.
        values = torch.tensor([1.0, 1.5, 2.0, 2.5], dtype=torch.float32)
    if pattern == "signed_unit":
        # Every K tile contributes. FP8 +/-1 products and their integer sums
        # are exact in FP32, so arithmetic tolerance cannot hide stale data.
        torch.manual_seed(1234)
        inputs = (torch.randint(0, 2, inputs.shape) * 2 - 1).to(DTYPE)
        weights = (torch.randint(0, 2, weights.shape) * 2 - 1).to(DTYPE)
        values = torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=torch.float32)
    scale = values.repeat(hidden // 4) if quant == "ptpc" else values[1:2]
    if pattern == "signed_unit":
        expected = (
            (inputs.view(token, inter).float() @ weights[0].float().t()) * scale
        ).to(DTYPE)
    else:
        expected = (weights[0, :, 0].float() * scale).to(DTYPE).expand(token, hidden)
    weight_scale = scale.reshape(1, -1, 1).contiguous()
    act_scale = torch.ones(
        (token, topk) if quant == "ptpc" else (1,), dtype=torch.float32
    )
    topk_ids = torch.zeros((token, topk), dtype=torch.int32)
    topk_weight = torch.ones((token, topk), dtype=torch.float32)
    sorted_ids, sorted_weights, experts, valid, _, _, locations = moe_sorting(
        topk_ids, topk_weight, 1, hidden, DTYPE, block_m, output_aux=AUX_SORT_OPUS
    )
    padding = None if path == "default" else 128
    output = torch.full(
        (experts.numel() * block_m, hidden + (padding or 0) // 2),
        float("nan"), dtype=DTYPE,
    )
    kernel = backend._get_compiled_kernel(
        N=hidden, K=inter, weight_dtype_str="fp8", quant_type_str=quant,
        TOPK=topk, BLOCK_TILE_SIZE_M=block_m,
        BLOCK_TILE_SIZE_N=256 if path == "1x4_64x256" else 128,
        stage="down", alg="prefill_1x4", E=1, USE_ATOMIC_WRITE=False,
        act_quant_type_str=quant, down_path=path,
        down_output_padding_bytes=padding, METADATA_TILE_SIZE_M=block_m,
    )
    args = (
        inputs.to(FP8_DTYPE), shuffle_weight(weights.to(FP8_DTYPE), layout=(16, 16)),
        output, sorted_ids, sorted_weights, experts, valid,
        weight_scale, act_scale, token, experts.numel(),
    )
    if path == "8x1_compact":
        from aiter.ops.flydsl.kernels.moe_gemm_2stage_gfx942.gemm2_8x1_compact import (
            allocate_task_buffers,
        )

        full, tail, counts = allocate_task_buffers(experts, 1)
        launch_args = (*args, full, tail, counts, full.shape[0], tail.shape[0])
    elif path == "default":
        launch_args = (*args, *backend._activation_scalars("silu", 1.0, 1.0, None))
    else:
        launch_args = args
    assert bool((locations >= 0).all())
    # Exact comparison is intentional only for this constructed arithmetic.
    # The model tests retain their existing elementwise/diff thresholds.
    repeats = 20 if pattern == "signed_unit" else 1
    for repeat in range(repeats):
        output.fill_(float("nan"))
        backend._launch(kernel, *launch_args)
        actual = output[locations.long(), :hidden]
        torch.testing.assert_close(
            actual, expected, rtol=0, atol=0,
            msg=lambda message: (
                f"{path} {quant} K={inter} {pattern} repeat={repeat}: {message}"
            ),
        )
    if path == "8x1_compact":
        assert counts.tolist() == [token - 64, 64], (
            "compact must exercise full and tail tasks"
        )
    return {
        "path": path, "quant": quant, "token": token, "inter_dim": inter,
        "pattern": pattern, "repeats": repeats, "status": "PASS",
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--config",
    type=Path,
    default=None,
    help="Select one CSV; default: Flash Next, Qwen3.5 TP2 FlyDSL and asmjit CSVs",
)
parser.add_argument(
    "-m",
    "--model",
    choices=list(FLYDSL_CONFIGS.values()) + list(ASMJIT_CONFIGS.values()),
    nargs="*",
    default=None,
)
parser.add_argument(
    "-t", "--tokenNum", type=int, nargs="*", default=None,
    help="Filter model rows; fixed regressions still run when FlyDSL is selected",
)
parser.add_argument("--backend", choices=("all", "flydsl", "asmjit"), default="all")
parser.add_argument(
    "--repeat", type=int, default=1,
    help="Repeat the selected model rows with the same seeds and unchanged accuracy checks",
)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("skip: CUDA is not available")
        sys.exit(0)
    if get_gfx() != "gfx942":
        print(f"skip: unsupported platform {get_gfx()!r}; expected gfx942")
        sys.exit(0)

    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    config_files = (
        [args.config] if args.config else [CONFIG_CSV, QWEN35_FLYDSL_CSV, *ASMJIT_CSVS]
    )
    cases = []
    for config_file in config_files:
        if not config_file.is_file():
            parser.error(f"config CSV does not exist: {config_file}")
        cases.extend(
            load_selected_cases(
                config_file,
                set(args.model) if args.model else None,
                set(args.tokenNum) if args.tokenNum else None,
            )
        )
    cases = [case for case in cases if args.backend in ("all", case["backend"])]
    if not cases:
        parser.error("no whole-graph rows matched the requested filters")

    import pandas as pd

    if any(case["backend"] == "flydsl" for case in cases):
        regressions = [
            check_down_epilogue(path, quant)
            for path in ("default", "1x4_64x256", "8x1", "8x1_compact")
            for quant in ("ptpc", "per_tensor")
        ]
        regressions.extend(
            check_down_epilogue("8x1_compact", quant, inter=640, pattern="signed_unit")
            for quant in ("ptpc", "per_tensor")
        )
        print("Down epilogue regressions:")
        print(pd.DataFrame(regressions).to_markdown(index=False))

    all_results = []
    for model in sorted({case["model"] for case in cases}):
        group = [case for case in cases if case["model"] == model]
        first = group[0]
        weights = build_weights(
            first["expert"], first["inter_dim"], first["hidden_size"]
        )
        for repeat in range(args.repeat):
            for case in group:
                all_results.append({**run_case(case, weights), "repeat": repeat + 1})
        del weights
        torch.cuda.empty_cache()

    result_df = pd.DataFrame(all_results)
    print(result_df.to_markdown(index=False))
    print("\nMax error by TP:")
    print(
        result_df.groupby("model", as_index=False)
        .agg(
            cases=("token", "count"),
            max_diff=("diff", "max"),
            max_mismatch_ratio=("mismatch_ratio", "max"),
        )
        .to_markdown(index=False)
    )
