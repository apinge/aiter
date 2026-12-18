# GDN Prefill 优化总结

Qwen3.8-Flash-Next（PTPC-FP8），8× MI308X（gfx942，80 CU），sglang + aiter。所有 kernel 改动的输出都与原 kernel 逐位一致。

数据来源（文中的相对路径都在工作区 `/root/workspace/luwei/gdn_prefill_profile/` 下，不在 aiter 仓库中）：
- kernel 时间：`summary/bench_cmp.txt`
- 计数器：`summary/prof_cmp.txt`
- 服务端：`e2e/tp2_ab3`、`e2e/tp2_ab4`
- trace：`summary/trace_orig_vs_final.txt`

当前 kernel 的功能、划分和 profile 热点（附示意图）见 [gdn_prefill_kernels_gfx942.md](gdn_prefill_kernels_gfx942.md)。

## 0. 结论

| 指标 | 优化前 | 优化后 | 提升 |
|---|---|---|---|
| GDN 每层 kernel 时间（TP2，1×12000） | 2261.5 µs | 1093.4 µs | **2.07×** |
| 36 层合计（每次 12k prefill） | 81.4 ms | 39.4 ms | −42.0 ms |
| 服务端 rank0 trace 中的 GDN kernel（12k prefill） | 72.7 ms | 35.1 ms | 2.07× |
| 服务端 TTFT 12k（TP2） | 551.6 ms | 506.3 ms | **−8.2%** |
| 服务端 TTFT 16k | 726.7 ms | 665.8 ms | −8.4% |
| 12k 并发 8 输入吞吐 | 22.1k tok/s | 24.3k tok/s | +9.7% |
| TPOT | 2.78 ms | 2.76 ms | 不变（只改了 prefill） |

TP2/TP4/TP8 下单条 12000 token 和 16×1024 批次，每层提升都在 1.99–2.18×（见 3.1 节）。

第三轮（aiter 8e62ae6a0）：chunk_o 改用 FlyDSL kernel，输出仍逐位一致。TP2 1×12000 下 chunk_o 218.6 → 170.2 µs，chain_B 1618.0 → 1577.5 µs（每层 −40 µs）；见 2.6 节。下面的表和第 3 节仍是前两轮的数据。

### 各项优化的贡献（TP2，1×12000，µs/层）

| # | 优化项 | 优化前 | 优化后 | 节省 | 占总节省 |
|---|---|---|---|---|---|
| 1 | sglang 在 prefill 中启用 front A，替代 front B 的 5 个 kernel | 781.6 | 253.7 | 527.9 | 45.7% |
| 2 | front A kernel `gdn_prefill_front` | 253.7 | 176.2 | 77.5 | 6.7% |
| 3 | gating `fused_gdn_gating` | 24.7 | 7.0 | 17.7 | 1.5% |
| 4 | prepare `gdn_prepare` | 294.9 | 172.3 | 122.6 | 10.6% |
| 5 | K5 `chunk_gated_delta_h_opt` | 685.0 | 424.6 | 260.4 | 22.6% |
| 6 | chunk_o `chunk_fwd_kernel_o_opt_vk` | 323.7 | 219.2 | 104.5 | 9.1% |
| 7 | gated RMSNorm `layernorm_gated` | 152.2 | 108.4 | 43.8 | 3.8% |
| | 合计（各阶段相加） | 2262.1 | 1107.7 | 1154.4 | 100% |

微基准预测与服务端实测基本吻合（TTFT 12k）：

| 步骤 | 预测（每层 Δ × 36） | 服务端实测 |
|---|---|---|
| 第一轮 kernel（仍走 front B） | −15.9 ms | −17.8 ms（552.5 → 534.7，tp2_ab3） |
| 启用 front A | −22.0 ms | −23.4 ms（534.7 → 511.3，tp2_ab3） |
| 第二轮 kernel + norm/gating | −4.1 ms | −3.8 ms（510.1 → 506.3，tp2_ab4） |

## 1. 背景

### 1.1 模型与形状

- 48 层：36 层 GDN（linear attention）+ 12 层 full attention。
- GDN 形状：Hk=16，Hv=48，Dk=Dv=128，conv kernel 4，chunk 64。
- TP2 每卡：8 个 k head、24 个 v head，conv_dim 5120（q 1024 | k 1024 | v 3072）。
- 12000 token 对应 188 个 chunk。

### 1.2 GDN prefill 每层流水线

```
in_proj ─► front ─► gating ─► prepare ─► K5 ─► chunk_o ─► gated RMSNorm ─► out_proj
          (conv1d+SiLU    (g, β)    (w, u,     (h 递推)   (输出 o)
           +拆分+L2 norm)            g_cumsum)
```

| 阶段 | kernel | 功能 |
|---|---|---|
| front A | aiter FlyDSL `gdn_prefill_front` | 单个 kernel：直接读 in_proj 输出 qkvz 的 [q\|k\|v] 列，做 causal conv1d（kernel 4，depthwise，左 pad 3）+ SiLU，拆出 q/k/v，对 q/k 做 L2 norm，并原地更新 conv state |
| front B | sglang：`fix_query_key_value_ordering` + `torch.cat`、Triton `causal_conv1d_fn`、`fused_qkv_split_gdn_prefill`、`l2norm_fwd` ×2 | 功能与 front A 相同，分 4 步共 5 个 kernel |
| gating | sglang Triton `fused_gdn_gating` | 逐 (token, v head) 计算 g = −exp(A_log)·softplus(a + dt_bias)，β = sigmoid(b) |
| prepare | aiter FlyDSL `gdn_prepare` | 逐 (chunk, v head) 计算：g 的 chunk 内前缀和；A = tril(β·K·Kᵀ ⊙ exp(g_i − g_j))；T = (I + A)⁻¹（WY 表示）；w = T·(β·exp(g)·K)，u = T·(β·V) |
| K5 | aiter FlyDSL `chunk_gated_delta_h_opt` | chunk 间串行递推：v_new = u − w·h；h ← exp(g_last)·h + Kᵀ·(exp(g_last − g)·v_new)；输出每个 chunk 的 h 快照（bf16）和 v_new |
| chunk_o | aiter Triton `chunk_fwd_kernel_o_opt_vk` | 逐 (chunk, v head) 计算 o = exp(g)·Q·h + causal(Q·Kᵀ ⊙ exp(g_i − g_j))·v_new |
| gated norm | sglang Triton `layernorm_gated`（`_layer_norm_fwd_1pass_kernel`） | RMSNorm(o)·weight·SiLU(z)，每个 head 128 维 |

### 1.3 测量方法

- **kernel 时间**：`bench_gdn_prefill.py`，空闲的 GPU 6，真实形状。
  - 三个版本交替跑 2 轮，每个阶段取中位数，再取两轮中较快的一轮。
  - **orig** = 优化前 kernel（`eval/orig`，经 `eval/ab_hook` 注入）。
  - **r1** = 第一轮（`e2e/frozen_v1`）。
  - **r2** = 第二轮（当前安装版本）。
- **计数器**：rocprofv3（`profile_gdn.sh` + `analyze_rocprof.py`），TP2 1×12000。
  - 表中"VALU/MFMA/LDS/VMEM 总数"= 每 wave 指令数 × wave 数，即一次调用的总量，不受 grid 变化影响。
  - PMC 模式会把 sclk 降到约 1.42 GHz，并让 MFMA 与 VALU 串行执行，所以计数器里的时间只用于版本间对比，绝对时间以 bench 为准。
- **服务端**：Qwen3.8 TP2 启动脚本（GPU 4,5）。机器有其他租户，轮间波动大，所以取各版本最好一轮的中位数。

## 2. 各项优化

### 2.1 sglang：prefill 走 front A（sglang e397e8bf20）

**(1) 问题 kernel 与功能**

- `GDNAttnBackend.supports_flydsl_prefill_front` 中有 `or fm.has_mamba_track_mask` 条件。
- 使用 extra_buffer radix cache 时，每个跨过 64-token 边界的 extend 都要 track conv/SSM 状态。结果所有真实 prefill 都走 front B，front A 从未生效。
- front B 有两个问题：
  - 激活被读写 4 遍，共 0.84 GB；front A 只需 0.25 GB。
  - 其中的 Triton conv1d 只用到约 33% 的带宽：grid 1500×20 = 30000 个 WG，16-bit 访存，经 LDS 重排，乘积的 bf16 舍入用软件实现。

| TP2 1×12000 | µs | GB | GB/s | 计数器 |
|---|---|---|---|---|
| `fix_query_key_value_ordering` + `torch.cat` | 259.1 | 0.248 | 957 | 7680 WG，VALU 3713 万 |
| Triton `causal_conv1d_fn` | 354.2 | 0.246 | 694 | 30000 WG，VALU 5964 万，依赖等待 52% |
| `fused_qkv_split_gdn_prefill` | 95.5 | 0.246 | 2575 | 12000 WG |
| `l2norm_fwd` ×2 | 72.8 | 0.098 | 1350 | 6000 WG |
| **front B 合计** | **781.6** | 0.838 | | |
| front A（优化前 kernel） | 253.7 | 0.246 | 969 | 3760 WG，VALU 3069 万 |

**(2) 优化思路**

front A 的计算本身支持 prefill，只缺 track 处理。按 `forward_extend` 的做法补上，然后去掉 `has_mamba_track_mask` 条件：
- **conv state**：conv state 存的是 conv 前的原始输入，可以在 front A 原地更新之前，直接从 qkvz 的 [q|k|v] 列按 `track_conv_indices` 拷到 track slot。
- **SSM state**：从 aiter chunk 输出的 h 快照中取（`_track_mamba_state_extend`）。

track 下的 conv state 与 front B 路径逐位一致。

**(3) 提升**（kernel 均为 r2 版本，单位 µs）

| 配置 | front B 合计 | front A | 倍数 | chain_B（front B + 核心） | chain_A | 每层节省 |
|---|---|---|---|---|---|---|
| TP2 1×12000 | 783.5 | 176.2 | 4.45× | 1605.8 | 985.0 | 620.8 |
| TP2 16×1024 | 1097.1 | 237.7 | 4.62× | 2056.2 | 1199.3 | 856.9 |
| TP4 1×12000 | 391.7 | 94.7 | 4.14× | 858.9 | 529.2 | 329.7 |
| TP4 16×1024 | 519.0 | 124.6 | 4.17× | 1019.9 | 592.9 | 427.0 |
| TP8 1×12000 | 234.6 | 55.5 | 4.23× | 514.6 | 341.3 | 173.3 |
| TP8 16×1024 | 309.3 | 72.9 | 4.24× | 559.2 | 312.0 | 247.2 |

服务端对比（tp2_ab3，均为第一轮 kernel，只切换 front）：

| 指标 | front B | front A | 变化 |
|---|---|---|---|
| TTFT 12k | 534.7 ms | 511.3 ms | −23.4 ms |
| TTFT 16k | 704.7 ms | 674.0 ms | −30.7 ms |
| TTFT 8k | 381.5 ms | 364.7 ms | −16.8 ms |
| 12k 并发 8 吞吐 | 22.7k tok/s | 24.0k tok/s | +5.5% |

这是收益最大的一项，几乎不需要写 kernel：front B 的 781.6 µs 中，有约 530 µs 来自多余的数据搬运和低效的 conv。

### 2.2 front A kernel `gdn_prefill_front`（aiter FlyDSL）

**(1) 问题 kernel 与功能**

- 功能见 1.2，一个 kernel 完成 conv1d + SiLU + 拆分 + q/k L2 norm。
- 数值约定：每个乘积 x·w 先舍入到 bf16，再用 fp32 累加。gfx942 没有 fp32→bf16 转换指令，原实现对每个乘积用整数 RNE 模拟。
- 原实现还有两处多余开销：
  - v head 也做了 L2 norm（scale 为 1，结果不变）。
  - 越界判断用软件比较。
- 计数器显示 kernel 受 VALU 发射限制：VALU 3069 万条（2041 条/wave），CU busy 96%，带宽只有 969 GB/s（拷贝带宽 2075 GB/s 的 47%）。

**(2) 优化思路**

第一轮：
- **Veltkamp 拆分**：每个权重预先算好精确的 w·65537。乘积的 bf16 舍入变为 c = x·(w·65537)，hi = c − (c − x·w)，只需几条 packed fp32 指令。权重为 NaN 或 |w| > 2^111（会溢出）时，整个 wave 走原路径。
- **packed fp32 运算**：`v_pk_mul` / `v_pk_fma` / `v_pk_add` 一条指令处理两个通道。
- **硬件越界**：用 buffer load 的 num_records 做越界处理，替代逐元素比较。
- v head 不再做 L2 norm。

第二轮：
- q/k L2 norm 两个 token 一起做，摊薄跨 lane 规约的开销。
- 行数据提前 4 行预取。
- 已越过序列末尾的 wave 提前退出。
- 长序列时每线程处理 16 个 token：grid 3760 → 1880 WG，权重和 halo 的准备开销摊到更多 token 上。
- thread trace 显示，每个 token 步的 VALU 管线周期 810 → 764，s_nop 43 → 28。

**(3) 提升**

| 配置 | orig | r1 | r2 | 总倍数 |
|---|---|---|---|---|
| TP2 1×12000 | 253.7 | 185.4 | 176.2 | 1.44× |
| TP2 16×1024 | 349.9 | 263.7 | 237.7 | 1.47× |
| TP4 1×12000 | 134.4 | 98.8 | 94.7 | 1.42× |
| TP4 16×1024 | 180.0 | 171.0 | 124.6 | 1.44× |
| TP8 1×12000 | 74.6 | 56.5 | 55.5 | 1.34× |
| TP8 16×1024 | 97.1 | 73.5 | 72.9 | 1.33× |

| 计数器（TP2 1×12000） | orig | r1 | r2 |
|---|---|---|---|
| VALU 总数 | 3069 万 | 1827 万 | 1698 万 |
| SALU 总数 | 276 万 | 253 万 | 153 万 |
| VMEM 指令 | 39.1 万 | 34.6 万 | 29.4 万 |
| WG | 3760 | 3760 | 1880 |
| 带宽（bench） | 969 GB/s | 1326 GB/s | 1395 GB/s |

### 2.3 gating `fused_gdn_gating`（sglang Triton）

**(1) 问题 kernel 与功能**

- 功能：逐 (token, v head) 计算 g 和 β（见 1.2）。
- 原 grid 为 (T, Hv/8)：每个 program 是一个 64 线程的 wave，只算 8 个元素。TP2 12000 token 时有 36000 个 WG。
- 总数据只有 3.5 MB，却要 24.7 µs：带宽 140 GB/s（7%），CU busy 72%。时间主要花在 WG 调度上。

**(2) 优化思路**

每个 program 处理 1024 个 (token, head) 元素，grid 降到 282。逐元素计算不变。

**(3) 提升**

| 配置 | orig（= r1） | r2 | 倍数 |
|---|---|---|---|
| TP2 1×12000 | 24.7 | 7.0 | 3.51× |
| TP2 16×1024 | 32.1 | 7.9 | 4.08× |
| TP4 1×12000 | 17.9 | 6.7 | 2.67× |
| TP4 16×1024 | 23.0 | 6.8 | 3.38× |
| TP8 1×12000 | 11.3 | 6.6 | 1.70× |
| TP8 16×1024 | 13.9 | 6.7 | 2.07× |

计数器（TP2 1×12000）：WG 36000 → 282，VALU 284 万 → 31 万。7 µs 已接近 kernel 启动的下限。

### 2.4 prepare `gdn_prepare`（aiter FlyDSL）

**(1) 问题 kernel 与功能**

- 功能：逐 (chunk, v head) 计算 g_cumsum、A、T = (I + A)⁻¹（64×64 单位下三角求逆，用 fp32 MFMA），以及 w、u（bf16 输出），见 1.2。
- 原实现的问题（计数器见下表）：
  - 每个 WG 用 17 KB LDS，每 CU 只能驻留 3 个 WG（11.2 waves/CU）。
  - WY 中间结果在 LDS 中往返，LDS 指令 437 万。
  - fp32→bf16 的 RNE 模拟和 exp 带来 2350 万条 VALU。
  - 上三角的全零 tile 也做了 MFMA。
  - TP2 下 3 个 v head 共享一个 k head，但每个 v head 都单独读一遍 k、单独算一次 K·Kᵀ。

**(2) 优化思路**

第一轮：
- 整数 RNE：bfe + add3 + perm，每个值约 2.5 条 VALU。
- WY 按特征维拆分并放在寄存器中，LDS 指令 437 万 → 135 万。
- LDS 17 → 12.5 KB，每 CU 可驻留 5 个 WG（11.2 → 17.9 waves/CU）。
- 跳过上三角 tile。

第二轮：
- 共享同一个 k head 的 v head 放进同一个 WG：k 只读一次，K·Kᵀ 只算一次。同时保持 grid ≥ 1024 个 WG。结果 MFMA 238 万 → 156 万，WG 4536 → 1512。
- 求逆过程中的转置改走 LDS，不再用 MFMA。
- 跳过全零的 WY tile，除非可能有 inf/NaN 传进来。
- 预取下一个 head 的输入。

**(3) 提升**

| 配置 | orig | r1 | r2 | 总倍数 |
|---|---|---|---|---|
| TP2 1×12000 | 294.9 | 191.5 | 172.3 | 1.71× |
| TP2 16×1024 | 395.2 | 262.9 | 236.7 | 1.67× |
| TP4 1×12000 | 152.9 | 101.4 | 93.7 | 1.63× |
| TP4 16×1024 | 201.7 | 132.8 | 121.5 | 1.66× |
| TP8 1×12000 | 82.5 | 56.7 | 53.3 | 1.55× |
| TP8 16×1024 | 107.1 | 72.4 | 67.5 | 1.59× |

| 计数器（TP2 1×12000） | orig | r1 | r2 |
|---|---|---|---|
| WG | 4536 | 4536 | 1512 |
| VGPR/AGPR | 68/68 | 84/4 | 92/4 |
| LDS/WG | 17.0 KB | 12.5 KB | 12.5 KB |
| waves/CU | 11.2 | 17.9 | 16.8 |
| VALU 总数 | 2350 万 | 1580 万 | 1452 万 |
| MFMA 总数 | 260 万 | 238 万 | 156 万 |
| LDS 指令 | 437 万 | 135 万 | 136 万 |

### 2.5 K5 `chunk_gated_delta_h_opt`（aiter FlyDSL）

**(1) 问题 kernel 与功能**

- 功能：chunk 间串行递推，12000 token 时为 188 步。每一步：
  - GEMM1：w·h，[64×128]·[128×BV]
  - GEMM2：Kᵀ·v_new，[128×64]·[64×BV]
  - 输出每个 chunk 的 h 快照（bf16，供 chunk_o 使用）和 v_new。
- 并行度只有 (v head, BV 分块) 两维：TP2 为 24 × 2 = 48 个 WG，80 个 CU 只用到 60%。
- 原实现的计数器（下表）：
  - 685 µs = 188 步 × 3.64 µs，而每步的 MFMA 下限只有 0.55 µs。
  - 64 KB LDS 加上 84/180 VGPR/AGPR，使每 CU 只有 1 个 WG、每 SIMD 只有 1 个 wave，延迟没有别的 wave 来掩盖。
  - MFMA 利用率 9.4%，CU busy 59%。
  - VALU 为 10.9 万条/wave，约每步 580 条。主要来自 fp32→bf16 的 RNE 模拟：原实现每个值约 5.5 条，每步要转换 h 快照、v_new 和门控后的 v_new。

**(2) 优化思路**

第一轮：
- 整数 RNE（约 2.5 条/值），并加 NaN 探测：没有 NaN 时走快路径。
- GEMM1 改为转置计算，省掉转置操作。
- 操作数经 LDS 中转，每步只用两个 barrier。
- 改为 8 个 wave（每 SIMD 2 个）并按角色分工，让一个 wave 的 VALU 和访存与另一个 wave 的 MFMA 重叠。

第二轮：
- 重排 GEMM1 的输出列，使 BV ≥ 32 时 u 的读取和 v_new 的写回都是 dwordx4，VMEM 指令 84 万 → 69 万。
- h、门控 v_new、k 的 LDS panel 做 XOR swizzle，LDS bank conflict 减少 50%。
- BV=32 时 k 一次写 4 个 token；BV=16 时 h 的转换改用 wave 内统一的 NaN 重算。

**(3) 提升**

| 配置 | orig | r1 | r2 | 总倍数 |
|---|---|---|---|---|
| TP2 1×12000 | 685.0 | 440.3 | 424.6 | 1.61× |
| TP2 16×1024 | 650.8 | 450.5 | 430.1 | 1.51× |
| TP4 1×12000 | 421.2 | 258.8 | 237.9 | 1.77× |
| TP4 16×1024 | 307.9 | 206.4 | 188.9 | 1.63× |
| TP8 1×12000 | 307.1 | 192.1 | 187.6 | 1.64× |
| TP8 16×1024 | 180.4 | 117.7 | 111.8 | 1.61× |

| 计数器（TP2 1×12000） | orig | r1 | r2 |
|---|---|---|---|
| 每个 chunk 步 | 3.64 µs | 2.34 µs | 2.26 µs |
| WG × wave | 48 × 4 | 48 × 8 | 48 × 8 |
| VGPR/AGPR | 84/180 | 64/128 | 76/132 |
| LDS/WG | 64 KB | 56 KB | 56 KB |
| VALU 总数 | 2101 万 | 1327 万 | 1315 万 |
| MFMA 总数 | 231 万 | 231 万 | 231 万 |
| VMEM 指令 | 177 万 | 84 万 | 69 万 |
| LDS bank conflict | 0.15% | 0.13% | 0.07% |
| MFMA 利用率（PMC） | 9.4% | 14.8% | 15.1% |

### 2.6 chunk_o `chunk_fwd_kernel_o_opt_vk`（aiter Triton → Gluon）

**(1) 问题 kernel 与功能**

- 功能：逐 (chunk, v head) 做三个乘积 Q·h、Q·Kᵀ、P·v_new，输出 bf16 的 o（见 1.2）。
- 原 Triton 配置不适合 gfx942：
  - 累加器放在 128 个 AGPR 里。
  - 布局转换导致 LDS 指令达到 318 万。
  - MFMA 利用率 19.4%，带宽约 1068 GB/s（51%）。
- 其他开销与问题：
  - block pointer 带来下标计算开销。
  - P 的 bf16 舍入需要多条 VALU。
  - T·H 很大时 int32 偏移会溢出（正确性问题）。

**(2) 优化思路**

第一轮：
- 固定 gfx942 配置：BK64/BV128，4 warps，1 stage，16x16 MFMA。
- 用普通指针替代 block pointer。
- P 的 bf16 舍入改用 inline asm。
- 修复 int32 偏移溢出。
- 结果 LDS 指令 318 万 → 146 万。

第二轮：用 Gluon 重写 gfx942 上 bf16、varlen、K=V=128、chunk 64 的路径（其他情况仍用 Triton kernel）：
- 三个乘积使用同一种 MFMA 布局，不需要布局转换。
- 16 字节 buffer load/store，VMEM 指令 76 万 → 58 万。
- 整行写出 o。
- 按 XCD 安排 (chunk, head) 的顺序。

**(3) 提升**

| 配置 | orig | r1 | r2 | 总倍数 |
|---|---|---|---|---|
| TP2 1×12000 | 323.7 | 226.0 | 219.2 | 1.48× |
| TP2 16×1024 | 442.0 | 308.6 | 292.7 | 1.51× |
| TP4 1×12000 | 151.9 | 99.6 | 89.4 | 1.70× |
| TP4 16×1024 | 202.8 | 131.6 | 118.2 | 1.72× |
| TP8 1×12000 | 80.7 | 55.1 | 49.6 | 1.63× |
| TP8 16×1024 | 106.2 | 71.1 | 63.9 | 1.66× |

| 计数器（TP2 1×12000） | orig | r1 | r2 |
|---|---|---|---|
| 带宽（bench） | 1068 GB/s | 1530 GB/s | 1577 GB/s |
| VGPR/AGPR | 16/128 | 120/0 | 124/4 |
| waves/CU | 10.9 | 14.2 | 14.4 |
| MFMA 总数 | 116 万（32x32） | 217 万（16x16） | 231 万（16x16） |
| LDS 指令 | 318 万 | 146 万 | 141 万 |
| VMEM 指令 | 85 万 | 76 万 | 58 万 |
| MFMA 利用率（PMC） | 19.4% | 25.4% | 29.6% |

访存下限：同访存模式、不做计算的 kernel（`round2/chunko_norm/tools/bw_floor.py`）在 TP2 1×12000 下要 139.8 µs（2464 GB/s），r2 的 219.2 µs 离它还有 1.57×（TP4 1.29×，TP8 1.33×）。MFMA 下限是 62 µs（18.9 GFLOP / 303 TFLOPS），所以 chunk_o 是访存受限，见第 5 节。

第三轮：用 FlyDSL 重写同一条路径（`aiter/ops/flydsl/kernels/gdn_chunk_o.py`，Gluon 和 Triton 保留为回退）：
- 每个 (chunk, v head) 一个 4-wave WG，LDS 21 KB，VGPR 158，每个 CU 驻留 3 个 WG。
- q/k/h 用 16 字节整行加载，经过 swizzle 的 LDS 转成 MFMA 片段；bank conflict 从 37% 降到 4%。
- v_new 和 o 都经过每个 wave 私有的 LDS 区转置，按 dwordx4 读写。
- 直接按片段格式从全局内存加载（每个 lane 8 字节）会让 TA 饱和（363 µs），必须先整行加载再在 LDS 里转换。
- MFMA 链、gate 和 RNE 的顺序与参考实现完全一致。

| 配置（bench chunk_o 阶段，µs） | r2 Gluon | r3 FlyDSL | 倍数 |
|---|---|---|---|
| TP2 1×12000 | 218.6 | 170.2 | 1.28× |
| TP2 4×4096 / 16×1024 | 295.4 / 294.9 | 243.7 / 241.7 | 1.21× / 1.22× |
| TP4 1×12000 / 16×1024 | 89.6 / 118.1 | 85.4 / 112.4 | 1.05× |
| TP8 1×12000 / 16×1024 | 49.7 / 64.0 | 48.6 / 62.4 | 1.02–1.03× |

- r3 在 TP2 1×12000 下是访存下限的 1.19×（独立测量 166 µs 对 139.8 µs）。
- 数据：`round3/chunko_flydsl/`。
- 验证：co_ref 27 个用例、1M token 的 GQA/MHA 寻址检查、36 个 chain 配置全部逐位一致。

### 2.7 gated RMSNorm `layernorm_gated`（sglang Triton）

**(1) 问题 kernel 与功能**

- 功能：RMSNorm(o)·weight·SiLU(z)，每个 head 128 维，输出 bf16 给 out_proj。
- 原 kernel 是通用的 LayerNorm/RMSNorm + gate 实现：
  - 每个 program 处理 4 行，TP2 共 72000 个 64 线程的 WG。
  - sigmoid 用 exp + IEEE 除法，AMD 上一次除法约 10 条 VALU。
  - 逐元素 mask，并写出不使用的 rstd。
- 计数器显示受 VALU 限制：VALU 2102 万，带宽 1461 GB/s（70%）。

**(2) 优化思路**

为 gfx942 加快路径：
- 保持 4 行/block 的求和顺序，保证逐位一致。
- exp 和 IEEE 倒数直接发原始指令，再加 Newton 迭代。
- bf16 舍入用 `v_perm`。
- block 中有非有限值时回退到原公式。
- 不写 rstd（`rms_norm_gated` 不返回它）。

**(3) 提升**

| 配置 | orig（= r1） | r2 | 倍数 |
|---|---|---|---|
| TP2 1×12000 | 152.2 | 108.4 | 1.40× |
| TP2 16×1024 | 207.0 | 145.4 | 1.42× |
| TP4 1×12000 | 76.8 | 57.7 | 1.33× |
| TP4 16×1024 | 102.5 | 76.0 | 1.35× |
| TP8 1×12000 | 41.7 | 32.4 | 1.29× |
| TP8 16×1024 | 54.4 | 41.4 | 1.31× |

计数器（TP2 1×12000）：
- WG 72000 → 36000，VALU 2102 万 → 1415 万。
- 带宽 1461 → 2051 GB/s，相当于拷贝带宽的 99%，但还没到访存下限：norm 读 2 份、写 1 份，同访存模式、不做计算的 kernel 只要约 54 µs（4.1 TB/s）。现在的瓶颈是精确 exp、倒数和 bf16 舍入带来的 VALU 发射。

## 3. 端到端结果

### 3.1 GDN 每层 kernel 时间

单位 µs/层，括号内为相对 orig 的倍数。

| 配置 | orig（front B） | r1 kernel + front B | r1 kernel + front A | 最终（r2 + front A） | 36 层：orig → 最终 |
|---|---|---|---|---|---|
| TP2 1×12000 | 2261.5 | 1818.5（1.24×） | 1206.1（1.88×） | 1093.4（**2.07×**） | 81.4 → 39.4 ms |
| TP2 16×1024 | 2816.4 | 2349.3（1.20×） | 1515.9（1.86×） | 1344.7（**2.09×**） | 101.4 → 48.4 ms |
| TP4 1×12000 | 1228.9 | 980.2（1.25×） | 652.1（1.88×） | 586.9（**2.09×**） | 44.2 → 21.1 ms |
| TP4 16×1024 | 1401.2 | 1159.2（1.21×） | 741.6（1.89×） | 668.9（**2.09×**） | 50.4 → 24.1 ms |
| TP8 1×12000 | 742.0 | 575.8（1.29×） | 402.8（1.84×） | 373.6（**1.99×**） | 26.7 → 13.5 ms |
| TP8 16×1024 | 770.3 | 642.1（1.20×） | 394.7（1.95×） | 353.4（**2.18×**） | 27.7 → 12.7 ms |

注：每层时间 = chain（front + gating + prepare + K5 + chunk_o 连续执行）+ gated norm，不含 in_proj/out_proj GEMM。

### 3.2 服务端（TP2 启动脚本，tp2_ab4，各版本最好一轮的中位数）

| 指标 | orig | r1 + front A | 最终 | 提升 |
|---|---|---|---|---|
| TTFT 2k | 200.4 ms | 188.4 | 188.6 | −5.9% |
| TTFT 4k | 284.7 ms | 271.6 | 269.4 | −5.4% |
| TTFT 8k | 392.3 ms | 364.2 | 361.3 | −7.9% |
| TTFT 12k | 551.6 ms | 510.1 | 506.3 | −8.2% |
| TTFT 16k | 726.7 ms | 672.3 | 665.8 | −8.4% |
| 12k 并发 8 输入吞吐 | 22123 tok/s | 24041 | 24261 | +9.7% |
| 12k 单请求 TPOT | 2.78 ms | 2.78 | 2.76 | 不变 |

rank0 torch profiler trace 中一次 12k prefill 的 GDN kernel 时间（tp2_ab3 orig vs tp2_ab4 final）：

| 类别 | orig | 最终 |
|---|---|---|
| K5 | 21.7 ms | 13.1 ms |
| front B（conv1d + qkv split + l2norm + GDN 部分的 cat） | 25.4 ms | 0 |
| front A | 0 | 5.5 ms |
| chunk_o | 10.3 ms | 6.9 ms |
| prepare | 9.7 ms | 5.6 ms |
| gated norm | 4.9 ms | 3.7 ms |
| gating | 0.7 ms | 0.2 ms |
| **GDN 合计** | **72.7 ms**（占整个 prefill 的 15%） | **35.1 ms**（7.8%） |

## 4. 正确性验证

- **kernel 级**：每个版本都与原 kernel 逐位比较。
  - 比较的输出：o、h 快照、v_new、w/u、g_cumsum、SSM pool、conv pool。
  - 覆盖：TP2/4/8 形状、varlen 批次、fp32/bf16 state、初始 state、prefix。
  - 唯一例外：front 在输入含 NaN/inf 时，NaN 的 payload 位可能不同。
- **front A 与 front B**（两套独立实现，原本就不逐位一致）：
  - q/k/v 中有 0.002% 的元素相差 1–2 个 bf16 ulp。
  - 两者相对 fp64 参考的误差都是 5.0e-3（rel L2），A 与 B 之间的差异比这小 7–20 倍。
- **track 下的 conv state**：front A 路径与 front B 路径逐位一致。
- **GSM8K**（200 题，temperature 0）：

  | 版本 | 准确率 |
  |---|---|
  | orig（两次运行） | 0.98 / 0.995 |
  | r1 + front B | 0.98 |
  | r1 + front A（两次运行） | 0.985 / 0.98 |
  | 最终 | 0.975 |

  同一份原始代码两次运行就相差 1.5%，以上差异都在服务端非确定性带来的噪声范围内。

## 5. 剩余瓶颈与未做的方向

| kernel | 现状（TP2 1×12000） | 限制 | 可能的方向 |
|---|---|---|---|
| K5（424.6 µs，占最终 GDN 的 39%） | 2.26 µs/步 × 188 步 | 串行依赖；只有 48 个 WG（CU busy 63%）；BV 改为 32/16 会超过 80 个 WG，需要两轮（430/567/695 µs） | 改变并行划分；MFMA/VALU 重叠最多还能省 3–8% |
| front A / prepare / gated norm | VALU 发射受限 | gfx942 没有 `v_cvt_pk_bf16_f32`，整数 RNE 约 2.5 条/值已是下限；prepare 的 fp32 MFMA 与 VALU 不能重叠 | 不改数值时空间很小 |
| chunk_o | r3 170 µs，是同访存模式下限（139.8 µs）的 1.19× | 访存受限：算术强度约 55 FLOP/B，低于 ridge（约 90–120 FLOP/B）；MFMA 下限 62 µs | 与 K5 融合，见下文 |
| gating | 7 µs | 已到启动下限 | 融合进 prepare，省一次启动和 g/β 的读写 |
| front B kernel | 未优化 | 只在 front A 不适用时使用（如带 `mis_metadata` 的 batch，或不走 aiter chunked prefill 时） | — |

chunk_o 与 K5 融合的可行性（第三轮评估，`round3/chunko_flydsl/logs/overlap_k5_co.log`）：
- 在 K5 里直接算 o 放不下：K5 的 LDS/VGPR 在 BV=64（TP2）是 56 KB/204，BV=32（TP4）是 44 KB/130，BV=16（TP8）是 38 KB/94。算 o 还要再加 23–29 KB LDS（q 面板、P、未加门的 v_new）和一组 wave（每个 SIMD 3 个 wave，VGPR 不能超过 168）。只有 TP8 放得下，而 TP8 的 chunk_o 只有 48 µs。
- 每一步的 MFMA 数：K5 是 4·BV，算 o 是 80 + 3·BV。其中 S = Q·Kᵀ 要在每个 V block 里各算一遍。
- 上限实验：把 K5 和一个独立的 chunk_o 放在两个 stream 上同时跑：
  - 1–4 条长序列时最多能藏住 49–65% 的 chunk_o：TP2 1×12000 −103 µs，TP4 −41 到 −72 µs。
  - TP8 只有 −7 到 −10 µs。
  - 多条短序列时 K5 已经占满 GPU，没有收益。
  - 换成服务端，12k prefill 最多省约 3.7 ms（TTFT 约 0.7%）。
  - 要拿到这部分收益，需要跨 XCD 的 producer/consumer 同步，或者分段流水；代价高，暂不做。

需要改变数值才能拿到的收益（因"精度数据类型暂时不变"未采用）：
- front 用 fp32 conv（nx2 版本）：1.35–1.5×，见 `round2/front/patch/gdn_prefill_front_round2_NOT_BITEXACT_nx2.patch`。
- K5 改用截断或 half-up 转换：TP2/TP8 1.07–1.12×，TP4 0.9×。

## 6. 测量注意事项

- `rocprofv3 --pmc` 会改变机器状态：sclk 降到约 1.42 GHz（正常 1.84 GHz），同一 SIMD 上 MFMA 与 VALU 完全串行。所以计数器里的时间偏大，MFMA/VALU 重叠也看不出来；指令数仍然可信。只用 `--kernel-trace` 不受影响。
- 合成的 MFMA 密集循环约 0.6 s 后会降频到 1.0–1.5 GHz。真实 GDN kernel 循环 6 s 不降频（470–604 W，功率上限 650 W）。
- GPU 0/1 有其他租户，服务端 orig 的两轮相差可达 25%，所以统一取最好一轮比较。微基准只在空闲的 GPU 6/7 上跑。
- bench 里的"拷贝带宽"是 1 读 1 写的 torch copy（约 2.1–2.3 TB/s）。读多写少的数据流能跑得更快：GPU 6 上用 512 MB 张量实测，2 读 1 写 3.1 TB/s，3 读 1 写 3.3 TB/s。chunk_o、gated norm 这类读多写少的 kernel，要和同访存模式的无计算 kernel（`bw_floor.py`）比，只看拷贝带宽的百分比会误以为已经接近访存下限。

## 7. 复现与代码

### 7.1 复现命令

```bash
cd /root/workspace/luwei/gdn_prefill_profile/summary
env HIP_VISIBLE_DEVICES=6 ROUNDS=2 bash run_bench3.sh   # orig / r1 / r2 交替 bench，再 profile orig kernel
python3 bench_cmp.py > bench_cmp.txt                     # 各阶段 µs 与每层合计
python3 prof_cmp.py > prof_cmp.txt                       # TP2 1x12000 计数器对比
cd ../e2e && python3 summarize.py tp2_ab4                # 服务端 A/B
python3 trace_breakdown.py <orig TP-0 trace> <final TP-0 trace>
```

### 7.2 分支与 commit

aiter 和 sglang 的改动都在分支 `luwei/qwen38-gdn-prefill-opt` 上。aiter 基于 `qwen38-flash-next-dev`（6f3c963d），sglang 基于 `qwen4_v0.5.21`（7771df60fc）。

| 仓库 | commit | 内容 |
|---|---|---|
| aiter | 8d4a1fc1f | 第一轮：K5、prepare、chunk_o、front |
| aiter | 12ae58abf | 第二轮：K5、prepare、chunk_o（Gluon）、front |
| aiter | 8e62ae6a0 | 第三轮：chunk_o（FlyDSL） |
| sglang | e397e8bf20 | mamba state tracking 下启用 front A |
| sglang | ab06842b66 | gated norm 快路径 + gating grid |

### 7.3 patch 与详细报告

- 第一轮 patch：
  - `results/k5_opt.patch`
  - `results/prepare_opt.patch`
  - `results/chunk_o_opt.patch`
  - `results/front_opt.patch`
- 第二轮 patch：
  - `results/k5_round2_opt.patch`
  - `round2/prepare/prepare_round2.patch`
  - `round2/front/patch/gdn_prefill_front_round2_bitexact.patch`
  - `results/r2_chunko_norm_aiter.patch`
  - `results/r2_chunko_norm_sglang.patch`
- 第二轮报告：
  - `results/k5_round2_report.md`
  - `round2/prepare/REPORT.md`
  - `round2/front/README.md`
  - `round2/chunko_norm/logs/bench_ab_final2.log`
- MFMA/VALU 重叠实验：`round2/overlap/`（`report_ovl.py`，`rep_normal.txt`）
