# aiter GDN prefill kernel：功能、划分与热点

本文覆盖本分支（`luwei/qwen38-gdn-prefill-opt`）上的 4 个 GDN prefill kernel（kernel 代码截至 commit 8e62ae6a0）：

| kernel | 版本 |
|---|---|
| front、prepare、K5 | 第二轮 |
| chunk_o | 第三轮 FlyDSL |

round 4 的 chunk_o 没有合入，它比当前版本再快约 2.5%。

默认形状：Qwen3.8 TP2，1 条 12000 token 的序列（188 个 chunk），每卡 8 个 k head、24 个 v head，head dim 128。其他形状会单独注明。

下面每节的"做什么"都用 TP2 1×12000 的实际尺寸描述，名字不一定和代码里的变量名一致。约定：
- "X [m, k] 与 Y [k, n] 做矩阵乘 → [m, n]"；"⊙" 表示逐元素相乘；"第 i 行乘以 a[i]" 表示整行乘同一个数。
- 64 个 token 为一个 chunk：12000 个 token 共 188 个 chunk，最后一个 chunk 只有 32 个 token。
- 每卡 8 个 k head、24 个 v head，q 和 k 的 head 数相同；每 3 个 v head 共用一个 k head（v head h 用 k head ⌊h/3⌋）。
- 矩阵乘的输入都是 bf16，用 fp32 累加。门控里的指数在部分 kernel 中以 2 为底实现（G 预先乘了 log₂e），这里统一写成 exp。

图由工作区的 `kernel_guide/make_figs.py` 生成，数据出处见第 5 节。文中的 `summary/`、`round2/`、`kernel_guide/` 等相对路径都在工作区 `/root/workspace/luwei/gdn_prefill_profile/` 下，不在 aiter 仓库中。

## 0. 总览

![GDN 每层流水线](images/gdn_prefill_kernels_1_pipeline.png)

| kernel | 做什么 | 划分（TP2 1×12000） | 资源 / 占用 | 时间 | 瓶颈 |
|---|---|---|---|---|---|
| front `gdn_prefill_front` | conv1d(4) + SiLU，拆出 q/k/v，对 q/k 做 L2 norm，并更新 conv state | 每个 WG 处理一个 head 的 256 个 token；共 47 × 40 = 1880 个 WG | 4 wave；不用 LDS；168 VGPR → 每 CU 3 个 WG | 176 µs | VALU 发射 |
| prepare `gdn_prepare` | g 的前缀和、A、C = (I+A)⁻¹、w、u | 每个 WG 处理 (chunk, 共享一个 k head 的 3 个 v head)；共 189 × 8 = 1512 个 WG | 4 wave；LDS 12.2 KB；92 VGPR → 每 CU 5 个 WG | 172 µs | VALU + fp32 MFMA 发射 |
| K5 `chunk_gated_delta_h_opt` | 在 chunk 之间串行递推 h，写出 h 快照和 v_new | 每个 WG 处理 (序列, v head, BV 列块)；共 48 个 WG，188 步串行 | 8 wave；LDS 56 KB → 每 CU 1 个 WG | 425 µs | 串行延迟 |
| chunk_o `gdn_chunk_o` | o = 门控后的 q·hᵀ + 因果的 (门控后的 q·kᵀ)·v_new | 每个 WG 处理 (chunk, v head)；共 188 × 24 = 4512 个 WG | 4 wave；LDS 21 KB；158 VGPR → 每 CU 3 个 WG | 165–170 µs | TP2 受显存限制；TP4/TP8 受 LDS 限制 |

gating 和 gated norm 是 sglang 的 Triton kernel，不在本文范围内，见 [总结文档](gdn_prefill_optimization_gfx942.md) 2.3 和 2.7 节。

## 1. front `gdn_prefill_front`

### 做什么

| 名字 | 尺寸 | 类型 | 大小 | 说明 |
|---|---|---|---|---|
| 输入 X | [12000, 5120] | bf16 | 123 MB | in_proj 输出中 q、k、v 的 5120 列（1024 + 1024 + 3072） |
| 输入 W | [5120, 4] | bf16 | 40 KB | 每一列有自己的 4 个卷积权重 |
| 输入/输出 S | [5120, 3] | bf16 | 30 KB | conv state：之前最后 3 个 token 的原始输入；没有前缀时为 0 |
| 输出 Q、K | 各 [12000, 8, 128] | bf16 | 各 24.6 MB | |
| 输出 V | [12000, 24, 128] | bf16 | 73.7 MB | |

计算步骤：
1. **因果卷积**：每一列单独做，列之间没有交互。输出 Y [12000, 5120] 中
   Y[t, c] = X[t−3, c]·W[c, 0] + X[t−2, c]·W[c, 1] + X[t−1, c]·W[c, 2] + X[t, c]·W[c, 3]。
   t < 3 时缺的行从 S 里取。每个乘积先舍入到 bf16，再用 fp32 相加，与 Triton 参考实现逐位一致。
2. **SiLU**：Y ← Y ⊙ sigmoid(Y)，再舍入到 bf16。
3. **拆分**：Y[:, 0:1024] 变形为 Q [12000, 8, 128]，Y[:, 1024:2048] 变形为 K [12000, 8, 128]，Y[:, 2048:5120] 变形为 V [12000, 24, 128]。
4. **L2 归一化**：Q、K 中每个长度为 128 的向量（每个 token、每个 head 一个，共 12000 × 16 个）除以 sqrt(Σx² + 1e-6)。V 不做。
5. **更新 S**：把 X 的最后 3 行（[3, 5120]）写进 S，供后续的 extend 或 decode 使用。

算术量很小（12000 × 5120 × 4 ≈ 2.5 亿次乘加），读写合计 246 MB；但每个乘积都要精确舍入到 bf16，时间主要花在 VALU 指令上（见热点）。

### 怎么划分

![front 划分与热点](images/gdn_prefill_kernels_2_front.png)

**按矩阵尺寸看**：一个 WG 负责 X 中某个 head 的一块 [256 个 token, 128 列]，一个 wave 负责其中 [64, 128]，一个线程负责 [16, 8]（16 个连续 token × 8 列），另外还要读这块上方的 3 行（halo）。输出写到 Q/K/V 中同样位置、同样大小的一块。

**grid** = (⌈T/256⌉, 2H + HV, 序列数)。
- y 维：0–7 是 q head，8–15 是 k head，16–39 是 v head。
- TP2 1×12000 共 47 × 40 = 1880 个 WG。

**WG 内部**：一个 WG 有 256 个线程，负责一个 head 的 256 个连续 token。
- 一个 lane 管 8 个通道，每个 token 读一次 16 B。
- 16 个 lane 组成一个 token 组，正好是一个 DPP row，覆盖一个 head 的全部 128 个通道。
- 每个 token 组负责 16 个连续 token（tpt = 16），按 token 顺序循环。
- 一个 wave 包含 4 个 token 组，即 64 个连续 token。

**寄存器**：每个线程把因果卷积需要的前 3 个 token（halo）放在寄存器里，这样权重和 halo 的准备开销就摊到了 16 个 token 上。

**L2 norm**：
- q/k 的 L2 norm 是 token 组内 16 个 lane 的 DPP all-reduce，每次处理两个 token。
- v head 不做 norm。

**tpt 的选择**：由 wrapper 决定。平均序列长度 ≥ 256、并且 grid 至少能铺满 3 轮时用 16，否则用 8。所以 TP2/TP4 的 1×12000 用 16，TP8 用 8。

**资源**：不用 LDS；168 VGPR，每 SIMD 3 个 wave。

### 热点

- **VALU 发射受限。** ATT 中每个 wave 的指令时间，VALU 类合计占 84%：

  | 类别 | 占比 |
  |---|---|
  | packed VALU | 38% |
  | 普通 VALU | 31% |
  | 超越函数（SiLU 的 v_exp/v_rcp，四分之一速率） | 15% |
  | s_waitcnt | 6% |
  | s_nop | 5% |
  | 访存指令合计 | < 2% |

- **每个 token 步离下限很近。** 一个 wave 每步处理 4 个 token，VALU 管线约需 764 周期；要求逐位一致时下限约 730 周期，构成如下：
  - Veltkamp 拆分求 bf16(x·w)，约 60 条 packed 指令；
  - 16 条四分之一速率的 v_exp/v_rcp，约占管线的三分之一；
  - gfx942 没有 fp32→bf16 指令，RNE 只能用整数指令模拟；
  - q/k 的 L2 norm。
- **访存不是瓶颈。** 带宽 1393 GB/s，是拷贝带宽的 68%；同访存模式的下限是 87.8 µs，当前 kernel 只达到它的 50%。
- 结论：继续优化只能减少 VALU 指令。改成 fp32 conv 可以快 1.35–1.5×，但不再逐位一致。

## 2. prepare `gdn_prepare`

### 做什么

| 名字 | 尺寸 | 类型 | 大小 | 说明 |
|---|---|---|---|---|
| 输入 K | [12000, 8, 128] | bf16 | 24.6 MB | front 输出的 k |
| 输入 V | [12000, 24, 128] | bf16 | 73.7 MB | front 输出的 v |
| 输入 g | [12000, 24] | fp32 | 1.2 MB | 每个 token、每个 v head 一个衰减系数（取对数后的值，≤ 0） |
| 输入 b | [12000, 24] | fp32 | 1.2 MB | 每个 token、每个 v head 一个写入强度（GDN 里的 β） |
| 输出 G | [24, 12000] | fp32 | 1.2 MB | g 在每个 chunk 内的前缀和 |
| 输出 Wo | [24, 12000, 128] | bf16 | 73.7 MB | 给 K5 的 w |
| 输出 Uo | [24, 12000, 128] | bf16 | 73.7 MB | 给 K5 的 u |

整个 kernel 是 188 个 chunk × 24 个 v head = 4512 个互相独立的小问题。第 c 个 chunk、第 h 个 v head 取出 k [64, 128]（k head ⌊h/3⌋）、v [64, 128]、g [64]、b [64]，然后：
1. **前缀和**：G[i] = g[0] + g[1] + … + g[i]，得到 G [64]。
2. **k 与自己的转置做矩阵乘**：k [64, 128] 与 kᵀ [128, 64] 做矩阵乘 → M [64, 64]。M 只依赖 k，共用一个 k head 的 3 个 v head 只算一次。
3. **门控**：A [64, 64]，A[i, j] = b[i] · M[i, j] · exp(G[i] − G[j])；只保留 i > j 的部分（严格下三角），其余为 0。
4. **求逆**：C = (I + A)⁻¹ [64, 64]。I + A 是对角线为 1 的下三角矩阵，C 也是下三角矩阵。求逆在 fp32 下完成，之后 C 转成 bf16 参与第 5、6 步。
5. **得到 u**：v 的第 i 行乘以 b[i] → [64, 128]；C [64, 64] 与它做矩阵乘 → [64, 128]，写到 Uo。
6. **得到 w**：k 的第 i 行乘以 b[i]·exp(G[i]) → [64, 128]；C [64, 64] 与它做矩阵乘 → [64, 128]，写到 Wo。

直观上，这一步把 chunk 内 64 个 token 之间的串行依赖一次性解掉，K5 每个 chunk 就只需要两次矩阵乘。

### 怎么划分

![prepare 划分与热点](images/gdn_prefill_kernels_3_prepare.png)

**按矩阵尺寸看**：
- 一个 WG：一个 chunk 的 k [64, 128]，加上共用这个 k head 的 3 个 v head 各自的 v [64, 128]、g、b；输出 3 组 [64, 128] 的 w 和 u。
- 第 2 步的 M [64, 64] 切成 4 × 4 个 [16, 16] 块，只算对角线及以下 10 块。每块 = k 的某 16 行 [16, 128] 与另 16 行的转置 [128, 16] 做矩阵乘。
- 第 4 步：wave i 求第 i 个对角块 [16, 16] 的逆；非对角块由若干 [16, 16] × [16, 16] 的乘积逐级合并得到。
- 第 5、6 步：每个 wave 算 C [64, 64] 与右端矩阵中 64 列 [64, 64] 的矩阵乘 → [64, 64]。

**grid 与分组**
- grid = (chunk 数, H / hpw, 序列数)，每个 WG 有 4 个 wave。
- 共享同一个 k head 的 hpw 个 v head 放进同一个 WG，循环处理。TP2 的 hpw = 3，grid 为 189 × 8。
- 如果分组后 WG 数少于 1024，就令 hpw = 1。TP8 和 TP4 的 1×12000 属于这种情况。

**图 (a)：KKᵀ 与门控**
- KKᵀ 只依赖 k，所以每个 WG 只算一次。
- 64×64 的矩阵分成 4×4 个 16×16 块；对角线及以下共 10 块，按 3/3/2/2 分给 4 个 wave。
- 累加器在整个 head 循环中都留在寄存器里；每个 head 再按自己的 g、β 做门控。

**图 (b)：求逆**
- 全部用 fp32 MFMA。
- wave i 求对角块 C_ii 的逆。
- 6 个非对角块分 3 级合并（c21、c32、c43 → c31、c42 → c41），每级每个 wave 做 4 个乘积。
- A 和 C 放在 LDS 中 11 个 16×16 的 fp32 槽里。

**图 (c)：WY 乘积**
- 按输出特征拆分：wave 0/1 算 u_bar 的特征 0–63 / 64–127，wave 2/3 算 w_bar 的相同两块。每个 wave 覆盖全部 64 个 token。
- MFMA 操作数都在寄存器里；结果按 128 B 整行写回 HBM，不经过 LDS。
- 对角线以上的 C 块全为 0，直接跳过；只有输入里可能有 inf/NaN 时才补算。

**其他**
- 处理当前 head 时，预取下一个 head 的 v、g、β。
- 资源：LDS 12.2 KB，92 VGPR，每 CU 5 个 WG。

### 热点

- **每个 (head, chunk) 的开销。** 图 (d) 是每个 (head, chunk) 在每个 SIMD 上的开销，合计约 5.7k 周期，对应 173 µs：

  | 部分 | 周期 | 说明 |
  |---|---|---|
  | VALU | ~2900 | 每 wave 每 head 约 800 条 VALU，其中约 460 条是 f32→bf16 的 RNE 模拟 |
  | fp32 MFMA | ~1280 | 求逆和合并，共 40 个 16×16 乘积 |
  | bf16 MFMA | ~730 | KKᵀ 和 WY，可以与 VALU 并行 |
  | 其余 | ~1500 | s_nop、各种等待，以及每个 head 7 个 barrier |

- **下限是 VALU + fp32 MFMA。** gfx942 上 fp32 MFMA 不能和 VALU 重叠：微基准中两者拆到不同 wave 时要 147 µs，串行执行是 77 + 77 µs。因此 VALU + fp32 MFMA ≈ 4.2k 周期是硬下限，约 130 µs；当前 kernel 是下限的 1.33×。
- **带宽不是瓶颈。** 1439 GB/s，是拷贝带宽的 71%。
- **没有单个大热点。** 分别去掉各部分后的加速（v3c 版本的 what-if 实验）：

  | 去掉的部分 | 加速 |
  |---|---|
  | 求逆 | 1.19× |
  | 合并 | 1.09× |
  | 输出转换 | 1.09× |
  | WY | 1.08× |

- **占用率不是限制。** 每 CU 放 3、4、5 个 WG，时间都相同。

## 3. K5 `chunk_gated_delta_h_opt`

### 做什么

| 名字 | 尺寸 | 类型 | 大小 | 说明 |
|---|---|---|---|---|
| 输入 Wi | [24, 12000, 128] | bf16 | 73.7 MB | prepare 输出的 w |
| 输入 Ui | [24, 12000, 128] | bf16 | 73.7 MB | prepare 输出的 u |
| 输入 K | [12000, 8, 128] | bf16 | 24.6 MB | front 输出的 k |
| 输入 G | [24, 12000] | fp32 | 1.2 MB | prepare 输出的前缀和 |
| 输入/输出 S | [24, 128, 128] | fp32 | 1.6 MB | 每个 v head 一个状态矩阵：读入初始值，最后写回 |
| 输出 Hs | [188, 24, 128, 128] | bf16 | 148 MB | 每个 chunk 开始时的状态快照，给 chunk_o；显存里按转置（[v, k]）存放 |
| 输出 Vn | [24, 12000, 128] | bf16 | 73.7 MB | 修正后的 v（v_new），给 chunk_o |

每个 v head 有一个状态矩阵 S [128, 128]（行对应 k 的 128 维，列对应 v 的 128 维），按 chunk 0、1、…、187 的顺序更新 188 次。第 c 个 chunk 取出 w [64, 128]、u [64, 128]、k [64, 128]（k head ⌊h/3⌋）和 G [64]，记 gl = G 的最后一个值（该 chunk 最后一个 token）：
1. **存快照**：S 转成 bf16，写到 Hs[c, h]。
2. **算 v_new**：w [64, 128] 与 S [128, 128]（bf16 副本）做矩阵乘 → [64, 128]，u [64, 128] 减去它 → vn [64, 128]，写到 Vn。
3. **门控**：vn 的第 i 行乘以 exp(gl − G[i])，舍入到 bf16 → vg [64, 128]。
4. **更新状态**：kᵀ [128, 64] 与 vg [64, 128] 做矩阵乘 → [128, 128]；S 先整体乘以 exp(gl)，再加上这个结果。

188 个 chunk 做完后把 S 写回。第 c+1 个 chunk 要用第 c 个 chunk 更新后的 S，所以 188 步只能串行；而每步只有两次小矩阵乘（共 2 × 64 × 128 × 128 ≈ 210 万次乘加）。

### 怎么划分

![K5 划分](images/gdn_prefill_kernels_4_k5_partition.png)

**按矩阵尺寸看**（TP2，BV = 64）：
- 一个 WG 只负责 S 的 64 列（S[:, 0:64] 或 S[:, 64:128]）。每步：w [64, 128] 与 S 的 64 列 [128, 64] 做矩阵乘 → [64, 64]；kᵀ [128, 64] 与 vg 的对应 64 列 [64, 64] 做矩阵乘 → [128, 64]。同一个 head 的两个 WG 读同样的 w 和 k。
- set 0 的 wave t（t = 0–3）：GEMM1 算 w 的第 16t 行起 16 行 [16, 128] 与 S 的 64 列 [128, 64] → vn 的 [16, 64]；GEMM2 算 kᵀ 的第 16t 行起 16 行 [16, 64] 与 vg [64, 64] → S 的 16 行 [16, 64]。
- set 1 的 wave t：矩阵乘只有 GEMM2，算 kᵀ 的第 64 + 16t 行起 16 行 [16, 64] 与 vg [64, 64] → S 的 16 行 [16, 64]；其余时间搬运数据（见下面的图 (d)）。
- TP4 / TP8 时每个 WG 负责的列数变成 32 / 16，上面的矩阵乘相应变窄。

**图 (a)(b)：WG 划分**
- 一个 WG 处理一个 (序列, v head, V 方向宽 BV 的列块)，188 个 chunk 在 WG 内串行执行。
- BV 取满足"每条序列的 WG 数 ≥ CU 数 / 2"的最大值：

  | TP | BV | WG 数 |
  |---|---|---|
  | TP2 | 64 | 24 × 2 = 48 |
  | TP4 | 32 | 12 × 4 = 48 |
  | TP8 | 16 | 6 × 8 = 48 |

- 56 KB 的 LDS 使每 CU 只能放 1 个 WG，所以 80 个 CU 中有 32 个空闲。

**图 (c)：LDS 构成**

| 面板 | 大小（BV = 64） |
|---|---|
| k 面板 | 16 KB |
| w 面板 | 16 KB |
| h 面板（bf16，K × BV） | 16 KB |
| 门控后的 v_new（64 × BV） | 8 KB |

**图 (d)：wave 分工**。8 个 wave 分成两组，每个 SIMD 上两组各有一个 wave：
- **set 0（做 MFMA 的 wave）**
  - wave t 负责 token 16t 到 16t+15 的 GEMM1（BV = 64 时 32 条 MFMA）。
  - 然后做门控和 fp32→bf16 RNE，把门控后的 v_new 写进 LDS，同时把 v_new 写到 HBM。
  - 预取下一个 chunk 的 u、g。
  - GEMM2 负责 K 行 0–63。
- **set 1（做搬运的 wave）**
  - 把下一个 chunk 的 k、w 读进 LDS 面板。
  - 把 bf16 的 h 快照按整行写回 HBM。
  - GEMM2 负责 K 行 64–127。
- 每个 chunk 有两个 workgroup barrier（b1、b2）。

### 热点

![K5 一个 chunk 步的时间线](images/gdn_prefill_kernels_5_k5_timeline.png)

上图是本分支 K5 kernel 的 ATT（2026-12-17 在 MI308X 上采集，原始汇总在工作区 `kernel_guide/data/`），画的是一个 chunk 步内两组 wave 的时间线。

**TP2（BV = 64）**
- 一步 3952 周期，即 2.14 µs（bench 测得 2.26 µs）。一步本来只需要 64 条 MFMA × 16 周期 = 1024 周期（0.55 µs），所以 MFMA 管线只忙了 26%。
- **阶段 1（b1 → b2）：两组几乎同时到达 b2。**
  - set 0：GEMM1（936）+ epilogue（1080），共 2202 周期。
  - set 1：k/w 搬运 + 快照写出，共 2106 周期。
  - GEMM1 的 32 条 MFMA 用了 936 周期，平均每条约 29 周期（理想是 16）。原因是操作数全从 LDS 读，MFMA 之间夹着 LDS 读和等待。
  - epilogue 的门控和 RNE 全是 VALU，无法和本 wave 的 MFMA 重叠。
- **阶段 2（b2 → b1）：set 1 是关键路径。** set 1 的 GEMM2 + h 回写共 1564 周期，比 set 0 的 1148 周期长，set 0 在 b1 要等 472 周期。

**TP8（BV = 16）**
- 一步 1760 周期，即 0.95 µs，其中 MFMA 只占 256 周期（15%）。
- k/w 面板每步 32 KB，与 BV 无关。BV 变小后，搬运和 barrier 成了主要开销。

**整体**
- 48 个 WG 只用到 60% 的 CU；HBM 只用到 8–30%；MFMA 利用率 15%（PMC）。
- 这是串行延迟问题：减少每步的指令只能缩短单步，无法让 188 步并行。

## 4. chunk_o `gdn_chunk_o`（FlyDSL）

### 做什么

| 名字 | 尺寸 | 类型 | 大小 | 说明 |
|---|---|---|---|---|
| 输入 Q | [12000, 8, 128] | bf16 | 24.6 MB | front 输出的 q |
| 输入 K | [12000, 8, 128] | bf16 | 24.6 MB | front 输出的 k |
| 输入 Hs | [188, 24, 128, 128] | bf16 | 148 MB | K5 输出的状态快照 |
| 输入 Vn | [24, 12000, 128] | bf16 | 73.7 MB | K5 输出的 v_new |
| 输入 G | [24, 12000] | fp32 | 1.2 MB | prepare 输出的前缀和 |
| 输出 O | [12000, 24, 128] | bf16 | 73.7 MB | 给 gated norm |

和 prepare 一样，整个 kernel 是 188 个 chunk × 24 个 v head = 4512 个互相独立的小问题。第 c 个 chunk、第 h 个 v head 取出 q、k 各 [64, 128]（k head ⌊h/3⌋）、S = Hs[c, h] [128, 128]、vn [64, 128] 和 G [64]，然后：
1. **之前所有 chunk 的贡献**：q [64, 128] 与 S [128, 128] 做矩阵乘 → O1 [64, 128]；O1 的第 i 行乘以 exp(G[i])。
2. **chunk 内的注意力分数**：q [64, 128] 与 kᵀ [128, 64] 做矩阵乘 → P [64, 64]；P[i, j] 乘以 exp(G[i] − G[j])；j > i 的元素置 0（第 i 个 token 只看它自己和之前的 token）；舍入到 bf16。
3. **chunk 内的贡献**：P [64, 64] 与 vn [64, 128] 做矩阵乘 → O2 [64, 128]。
4. **输出**：(O1 + O2) × (1/√128 ≈ 0.088)，舍入到 bf16，写到 O 中这 64 个 token、第 h 个 head 的位置。

每个小问题约 210 万次乘加，4512 个合计 189 亿次浮点运算，MFMA 下限只有约 62 µs；但要读 272 MB、写 74 MB，所以 TP2 下主要受显存限制。逐位一致：每条 MFMA 的累加顺序、门控和 RNE 都与参考实现相同。

### 怎么划分

![chunk_o 划分](images/gdn_prefill_kernels_6_chunk_o_partition.png)

**按矩阵尺寸看**：一个 WG 就是上面的一个小问题。
- 阶段 A（第 2 步）：P [64, 64] 切成 4 × 4 个 [16, 16] 块，只算对角线及以下 10 块。每块 = q 的某 16 行 [16, 128] 与 k 的某 16 行的转置 [128, 16] 做矩阵乘，4 个 wave 分别算 3、3、2、2 块。
- 阶段 B（第 1、3、4 步）：wave w 负责输出的第 32w 到 32w+31 列。q [64, 128] 与 S 的这 32 列 [128, 32] 做矩阵乘 → [64, 32]；P [64, 64] 与 vn 的这 32 列 [64, 32] 做矩阵乘 → [64, 32]；两者按第 4 步合并成 O 的 [64, 32]。

**WG 划分**：一个 WG（4 wave）处理一个 (chunk, v head)。TP2 共 188 × 24 = 4512 个 WG；21 KB LDS、158 VGPR，每 CU 3 个 WG，约 18.8 轮。

**图 (d)：发起读取**。WG 一开始就发出全部读，每个 wave 21 条 dwordx4：先 q、k、g，再 h、v_new。h 和 v_new 在阶段 A 期间到达。

**图 (a)：阶段 A**
1. q/k 按 16 B 整行读入，经过 swizzle 的 LDS 转成 MFMA 片段，每次处理 64 个 k。
2. 每个 wave 都保留全部 q 片段。
3. S = q·kᵀ 的 10 个下三角 16×16 块按 3/3/2/2 分给 4 个 wave，做因果 mask 和门控 exp2(g_t − g_s)。
4. 把 P 写入 LDS。

**图 (b)：阶段 B**。wave w 负责 o 的第 32w 到 32w+31 列，覆盖全部 64 个 token：
1. h 的对应行经过 wave 私有的 4 KB LDS 区，计算 O_inter = q·hᵀ（64 条 MFMA）。
2. v_new 按 dwordx4 读入，在同一区域转置，再计算 P·v_new（32 条 MFMA）。
3. epilogue：o = fma(O_inter·exp2(g_t), scale, PV·scale)，RNE 后经 LDS 重排，按 dwordx4 写出。

**图 (c)：LDS 复用**
- 16 KB 暂存区在阶段 A 放 q/k，在阶段 B 分成 4 个 wave 私有区。
- 另有 5 KB 放 P。
- 所有布局都做了 swizzle，bank conflict 只占 LDS 忙碌周期的 8–10%。

### 热点

![chunk_o 热点](images/gdn_prefill_kernels_7_chunk_o_hotspots.png)

数据来自逐步分解实验（工作区 `round4/chunko/steps/CHUNK_O_STEP_ANALYSIS.md`）：
- 在同一份 kernel 上逐步加入计算，测量每一步的时间。
- 再用 num_records = 0 的"无显存"孪生版本测纯计算时间（load 返回 0、store 被丢弃，指令流不变）。

**图 (a)：TP2 主要受显存限制。** 只做读写就要 137 µs，完整 kernel 是 165 µs。工作集 346 MB，超过了 256 MB 的 MALL，其中写 o 一项就多出 57 µs。所以在 TP2 减少计算几乎没有收益。

**图 (b)：TP4/TP8 由计算侧决定。** 纯计算时间（81 / 45 µs）已经接近完整时间（85 / 48 µs）。

**图 (c)：计算侧的第一资源是 LDS，不是 MFMA。**
- TP2 下各资源的下限：LDS 忙碌 100 µs，VALU 58 µs，MFMA 57 µs。
- 三条流水线基本串行叠加：无显存时间 ≈ 17 µs + 0.64 × (LDS + MFMA + VALU 下限之和)。

**图 (d)：每个 wave 的 LDS 时间分布**

| 用途 | 占比 | 说明 |
|---|---|---|
| S 的 k/q 操作数读 | 18% | 没有寄存器复用 |
| q 片段读 | 14% | 每个 wave 都要读全部 q |
| h 暂存写 | 11% | |
| q/k 暂存写 | 10% | |

**各步骤的代价**
- 纯三个 GEMM 的骨架已经占完整时间的 85–93%。
- mask 几乎不花时间。
- 门控 +12%：bpermute 和 v_exp 落在阶段 A 的关键路径上。
- 精确 RNE +8%。

**round 4 的 final 版本（未合入）**：跳过全零 P 块的 MFMA，并用更快的 RNE，再快约 2.5%。

## 5. 数据来源与复现

下表中的路径除 kernel 源码外都在工作区 `/root/workspace/luwei/gdn_prefill_profile/` 下。

| 内容 | 来源 |
|---|---|
| 各阶段时间 | `summary/bench_cmp.txt`；chunk_o 第三轮见总结文档 2.6 节 |
| front ATT | `round2/front/logs/att_final_summary.txt`、`round2/front/README.md` |
| prepare 周期分解 | `round2/prepare/REPORT.md` |
| K5 ATT（2026-12-17 采集） | `kernel_guide/data/att_k5_steps_cur_tp2.txt`、`kernel_guide/data/att_k5_steps_cur_tp8.txt` |
| K5 计数器 | `results/k5_round2_report.md` |
| chunk_o 逐步分解 | `round4/chunko/steps/CHUNK_O_STEP_ANALYSIS.md` |
| kernel 源码 | `aiter/ops/flydsl/kernels/` 下的 `gdn_prefill_front.py`、`gdn_prepare.py`、`chunk_gated_delta_h_opt.py`、`gdn_chunk_o.py` |

K5 ATT 的采集命令（TP8 把 `--tp 2` 改成 `--tp 8`）：

```bash
cd /root/workspace/luwei/gdn_prefill_profile
HIP_VISIBLE_DEVICES=6 rocprofv3 --att --att-target-cu 0 --att-shader-engine-mask 0xF \
  --att-buffer-size 0x20000000 --kernel-include-regex chunk_gdn_fwd_h_flydsl_opt \
  --kernel-iteration-range "[2]" -d /tmp/att_k5_cur_tp2 -o run -- \
  python k5opt/run_k5.py --tp 2 --wl 1x12000 --iters 3 --bv 0
python round3/roofline/att_k5_steps.py /tmp/att_k5_cur_tp2/ui_output_agent_*_dispatch_52 --clock-ghz 1.85
```

重画所有图：在工作区运行 `python kernel_guide/make_figs.py`，再把 `kernel_guide/fig/figN_*.png` 拷到 `docs/images/gdn_prefill_kernels_N_*.png`。
