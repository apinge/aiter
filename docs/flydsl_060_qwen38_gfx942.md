# FlyDSL 0.6.0: Qwen3.8 on gfx942

## Scope and upgrade decision

Recorded on 2026-12-23. The upgrade targets the custom Qwen3.8 gfx942 paths,
primarily TP2. Python 3.10.12, ROCm 7.14, Torch
`2.12.0+rocm7.14.0.git6bbd260`, and Triton
`3.8.0+rocm7.14.0.git4cff872` remain unchanged.

Proceed with FlyDSL 0.6.0 while retaining the GDN timing concern below as an
open follow-up. This is not a claim of full-model performance equivalence or
compatibility across every architecture and operator.

The compatibility change defers the gfx1250 FMHA import until its existing
support predicate succeeds. FlyDSL 0.6.0 removed the legacy
`flydsl.utils.smem_allocator` module used by that kernel; eagerly importing it
blocked gfx942 package initialization even though gfx942 never selected it.
This change does not port the gfx1250 kernel. The gfx942 kernel code, layouts,
launch parameters, dispatch rules, and tuning CSVs are unchanged.

Packaging, editable-install, and CI dependency pins use the same FlyDSL version.
PyHIP's existing generated-binding signature probe still handles `aux` on both
0.5.5 and 0.6.0; no new PyHIP kernel change was needed for the checked paths.

## Compatibility assessment before the upgrade

The assessment compared aiter `f1b5d383ff8b74620a6fc56a59b8775bd8fcbb84`
and PyHIP `a14f7962d810f915832c1c0e429b7f8f2bd41b95` using an isolated
Python 3.10 venv with FlyDSL 0.6.0 and the existing Torch/HIP/Triton stack.
FlyDSL 0.5.5 was the baseline. Tests ran sequentially on one gfx942 GPU with
separate compilation caches.

The unmodified aiter import failed at the legacy allocator dependency above.
The initial aiter kernel assessment therefore omitted the eager FMHA import
in an external diagnostic loader; it did not modify kernel implementations.
PyHIP tests used its original source without that loader.

| Path | Coverage | Result |
|---|---|---|
| PyHIP buffer `aux` | Policies `0`, `2`, `sc0 nt`; load/store IR construction | 3 passed |
| PyHIP GR read | Decode T=1/64, 396 graph replays; prefill T=128/2560/3072 | Passed |
| PyHIP QSA indexer | Prefill, decode, verify, decode/verify graph replay | 6 passed |
| PyHIP QSA attention | TP2 group=12; short, long-prefix, ragged, graph replay | 4 passed |
| aiter FP8 PTPC MoE | TP2 T=1/16/32/16384 | Mismatch ratio 0 in all cases |
| aiter BF16 MoE | TP2 T=1/32/2048 | Mismatch ratio 0 in all cases |
| aiter GDN | Decode/verify B=1/8, padding=0/1; prefill lengths `[1,2,3,130]` and 4096 | Passed |
| aiter K5 | Hk=16/Hv=48, TP2, K=V=128; dense and ragged; BF16 state and FP32 snapshots | 6 checks passed |
| aiter FP8 GEMM | `(M,N,K)=(8176,8192,2560)` and `(3000,2560,3072)`, waves=0/2 | Accuracy, C-shuffle equality, output-slice checks passed |

The long-prefill FP8 MoE case selected
`64_128_256_True:8x1_compact:64:128` at T=16384 and passed with
`diff=0.00106109` (threshold 0.002), `mismatch_ratio=0`.

These checks do not cover every TP4/TP8 shape, a full serving process, or all
aiter kernels. Legacy allocator references in other paths, including mixed MoE
and the optional Gluon PA FlyDSL reduction, remain outside this scope.

After applying the import fix and upgrading the global FlyDSL installation,
the selected aiter FP8/BF16 MoE, GDN, K5 and GEMM checks above were rerun with
the normal source imports and passed, without the diagnostic loader. The
public FMHA export and gfx942 unsupported-config fallback were also checked;
neither loaded the gfx1250 kernel. These are functional checks, not a new
performance acceptance criterion.

## Open GDN performance observation

The concerning case is **B=8 with one padding slot**, meaning seven active
requests and one `state_index=-1` entry. It is not a demonstrated regression
for every B=8 decode.

Both specializations come from
[`create_gdn_decode_fused_kernel`](../aiter/ops/flydsl/kernels/gdn_decode_fused.py):

| Mode | TP2 kernel name | Work |
|---|---|---|
| Fused | `gdn_decode_fused_h8x24_d128_c1_4w8x8_z` | Projection unpack, convolution/state update, gating, normalization, recurrence, z output |
| Packed | `gdn_decode_fused_h8x24_d128_c0_4w8x8` | Post-convolution packed QKV, gating, normalization, recurrence |

Each rank uses Hk=8, Hv=24, K=V=128 and FP32 persistent SSM state.
Three runs of the existing profiler-based test gave these median latency
changes for 0.6.0 relative to 0.5.5; positive means slower:

| Batch | Padding slots | Fused | Packed |
|---:|---:|---:|---:|
| 1 | 0 | +2.72% | -3.71% |
| 8 | 0 | -3.25% | -6.67% |
| 8 | 1 | +8.38% | +6.75% |

A fixed-input CUDA Graph timing check used seed=1234, 256 calls per graph,
10 graph warmups and 21 event-timed samples per run, in A/B/B/A order.
Per-run median latency in microseconds was:

| B=8, padding=1 | 0.5.5 run 1 | 0.5.5 run 2 | 0.6.0 run 1 | 0.6.0 run 2 |
|---|---:|---:|---:|---:|
| Fused | 15.881 | 19.556 | 20.413 | 22.659 |
| Packed | 14.249 | 19.006 | 18.517 | 20.395 |

The newer version measured slower, but the same-version runs also drifted
substantially. This leaves a performance concern; it neither establishes a
stable compiler regression of that magnitude nor proves non-regression.
No clocks or power limits were changed. The graph probe retained the original
pre-timing accuracy checks but did not independently verify state values after
long graph replay. Other batch sizes have not been swept.

Follow up with stable fixed-input measurements of B=7/8 and padding=0/1,
inspect generated code if the difference persists, and check full-model
decode throughput/TPOT. Keep this concern visible during the upgrade.

## Other timing observations

The PR's FP8 PTPC MoE timing command, restricted to TP2 and the same tuned
configurations, measured:

| Tokens | 0.5.5 (us) | 0.6.0 (us) | Change |
|---:|---:|---:|---:|
| 1 | 20.847 | 19.447 | -6.72% |
| 32 | 212.717 | 205.207 | -3.53% |
| 16384 | 3639.390 | 3644.610 | +0.14% |

GEMM C-shuffle timing changes across the four checked points ranged from
-0.50% to +1.57%. GDN prefill three-run medians changed by approximately
+0.04% for the ragged case and +0.01% for 4096 tokens. These measurements do
not establish end-to-end performance equivalence. PyHIP and K5 received
functional checks, not a version-to-version performance comparison.

The generic `test_moe_2stage.py` timing script emitted BF16-reference
`checkAllclose` warnings on both versions with `strict_accuracy=False`.
Its successful exit is not the accuracy evidence; that comes from the
dedicated FP8 PTPC and BF16 accuracy tests listed above.
