# DSV4.1 Ascend A5 树投机性能优化点与实测收益总结

- **文档版本 / 状态**：Wave 4A 合入版（基于 Wave 3A Clean 冻结基座 `bbe9c21`；独立验收结论：**`CONDITIONAL_PASS`**｜双开关默认 **`OFF`**，批准受控启用）
- **更新时间**：2026-12-23
- **最新代码提交**：`YzTongNiar/vllm-ascend` 分支 `dsv41_tree_a5`
  - Wave 1–3A 基线：`bbe9c21`
  - Wave 4A Commit 1（**P0-1**，5 files，`+154/-23`）：`7644c18`（`perf(a5-tree): fuse request validity into packed indices and joint topk`）
  - Wave 4A Commit 2（**P1-2**，2 files，`+37/-11`）：`a1d7bcd`（`fix(a5-mc2): preserve partial target mask for prefix-packed graph replay`）
- **当前最佳档位与核心结论**：
  - **`BS=1` 甜点档位（Wave 3A Clean）**：`b10_k6` 双数据集 A3 折算 TPOT 收益最佳（Prose **`2.311 ms`，`-6.11%`**；GSM8K **`2.272 ms`，`-4.71%`**）；Wave 4A `P0-1` 在 `BS=1` 无回退（`w4a_p01` ITL p50 `13.1 ms`，`w4a_p01_p12_k0` `13.2 ms`）。
  - **`BS=4` 突破（Wave 4A `w4a_p01_p12_k0`）**：修复部分填充 rank `MqsmlaKernel` 尾步失效后，ITL p50 `20.5 -> 18.0 ms`（**`-2.5 ms / -12.2%`**）、TPOT p50 `17.2 -> 15.3 ms`（**`-1.9 ms / -11.0%`**，点估计优于 `b0` `15.4 ms`）、E2EL p50 `4611.4 -> 4225.2 ms`（**`-386.2 ms`**，优于 `b0` `4275.0 ms`）；`BS=8`（`gear=3`）全部 4 rank `MqsmlaKernel` 压至 `743–798 us`（`all_max <= 1,288 us` vs 历史尾步 `4,189 us`）。
  - **发布状态**：`VLLM_ASCEND_A5_TREE_VALID_MASK` 与 `VLLM_ASCEND_A5_MC2_PARTIAL_TARGET` 保持源码默认 `0`，待补齐 BS=8 完整 token/logits 一致性与均衡 DP4 `gear=2` A/B 后再评估默认开启。
- **验证硬件**：Ascend 950DT（`Ascend950DT_9582`，96 GB HBM），服务器共 7 卡（`0,1,2,3,5,6` 正常，`NPU 4` Alarm），严格使用前 4 张健康卡（`0,1,2,3`）
- **远端验证目录**：`root@195.121.25.9:22/dsv41_tree_tyz`
- **部署拓扑**：**`TP=1 / DP4 / EP4`**（受 `ops/mixed_quant_sparse_flash_mla_metadata.py:580` 硬限制 `num_heads_q == 64` 约束）
- **评测模型与负载**：`DeepSeek-V4.1-Flash-1214-L28`（减层权重），`num_speculative_tokens=7`，`FULL_DECODE_ONLY`；Wave 1–3A 为 `BS=1`，`MAX_NUM_SEQS=2`，`ais_bench` 古文背诵（`dsv41_prose_perf`，`N=4`）与 GSM8K（`dsv41_gsm8k_perf`，`N=4`）；Wave 4A 扩展至 `BS=1/4/8`，`MAX_NUM_SEQS=8`，`1650.0 MHz`，`dsv41_prose_perf`。
- **证据等级约定**：
  - **L28 4 卡实测值（Measured）**：全部阶段（Stage 0–5 及 Stage 7 Wave 3A Clean）在相同 L28 4 卡环境下按统一公式从 `ais_bench` 原始日志提取。
  - **A3 折算 TPOT（Projected）**：将 A5 L28 实测单步耗时 `step_ms` 除以 A3 满血权重接收长度 `A3_AL` 得到的跨环境折算值（`A3_TPOT = step_ms / A3_AL`），**不等同于 A3/40L 满血权重实机端到端实测 TPOT**。

---

## 一、执行摘要

经过 Stage 0 → Stage 5（算子赛马 `OP_RACE=b`、系统重叠与 335.5 MB 冗余拷贝消除、空闲 DP 零长度注意力短路、独立 `cannbot-dsl` `MqsmlaKernelWrap` 尾列回绕重构、以及 Wave 2A 三项协同优化 **A1/A4/A5-2**）以及 **Stage 7（Wave 3A Clean：`F1+F2+A2+A1.1+B3`）** 的连续迭代，DSV4.1 树投机在 Ascend 950DT 4 卡（`TP=1 / DP4 / EP4`）上取得以下核心成果：

1. **端到端单步耗时持续压缩（L28 4 卡实测）**：
   - **Wave 2A v2 历史冻结（Stage 0 → Stage 5）**：最优链式基线 `b0`（`W=8`）古文背诵 `26.482 -> 11.382 ms`（**`-57.0%`**，2.33× 加速），GSM8K `26.330 -> 11.165 ms`（**`-57.6%`**，2.36× 加速）；主力档 `b15_k8`（`W=16`）古文背诵 `34.278 -> 13.339 ms`（**`-61.1%`**，**2.57× 加速**），GSM8K `34.164 -> 13.224 ms`（**`-61.3%`**，**2.58× 加速**）。
   - **Wave 3A Clean 冻结（Stage 5 → Stage 7，`dp4_wave3a_clean`）**：`b0` 无回归（Prose `11.388 ms`，`+0.053%`；GSM8K `11.153 ms`，`−0.107%`）；`b15_k8` 进一步降至古文背诵 **`13.162 ms`（`−177μs`）**、GSM8K **`13.021 ms`（`−203μs`）**；`b10_k6` 降至 **`12.432 / 12.316 ms`**；`b8_k4` 降至 **`12.046 / 11.936 ms`**；每步 `total_kernels/step` 由 `1667.1 -> 1601.2`（消除 **`-65.9` 次 kernel launch/step**）。
2. **树投机步长开销比 `R_step` 双基准进一步压低（L28 4 卡实测）**：
   - 古文背诵 `b15_k8` `R_step`：Stage 0 `1.2944x` → Wave 2A v2 `1.1719x` → Wave 3A Clean **`1.1558x`**（盈亏平衡线 `1.2239x`）。
   - GSM8K `b15_k8` `R_step`：Stage 0 `1.2975x` → Wave 2A v2 `1.1844x` → Wave 3A Clean **`1.1675x`**（盈亏平衡线 `1.2138x`）。
   - `b10_k6` `R_step`：Wave 3A Clean 古文背诵 **`1.0917x`**、GSM8K **`1.1043x`**。
3. **跨环境折算 TPOT（Projected）与推荐甜点档位**：
   - **Wave 3A Clean 推荐树规格 `b10_k6`**：双数据集 A3 TPOT 折算收益最佳，古文背诵 **`2.311 ms`（`-6.11%` vs `b0`）**、GSM8K **`2.272 ms`（`-4.71%` vs `b0`）**。
   - `b15_k8`（Wave 3A Clean）：古文背诵 **`2.324 ms`（`-5.57%` vs `b0`）**、GSM8K **`2.294 ms`（`-3.82%` vs `b0`）**。
   - 历史 Wave 2A v2 `b15_k8`：`2.355 ms` vs `2.460 ms`（`-4.26%`）、`2.329 ms` vs `2.387 ms`（`-2.44%`）；L28 GSM8K `b10_k6` `E2EL_avg`（`2795.3 ms`）已反超 `b0`（`2804.4 ms`）。
4. **独立验收结论与 Stretch Target**：
   - Wave 3 独立验收结论：**`CONDITIONAL_PASS`（有条件通过）** — 批准 Wave 3A Clean 有条件冻结，拒绝 `B1/B2` 合入默认生产配方；待补齐 `F1/F2` 单卡精度、`F2` 四卡生效、FULL Graph 回放及新增开关默认值证据与 `b15` 输出一致率归因。
   - **Stretch Target（`≤12.5ms` 且 `R≤1.14x`）**：**`MISS`**（两数据集均未达到双指标；`b15_k8` 距 `12.5ms` 仍差 **`662μs` / `521μs`**，距 `R≤1.14x` 需再降 `180μs` / `307μs`）。
5. **Wave 4A 跨 BS=1/4/8 Profiling 与 P0-1/P1-2 落地（`CONDITIONAL_PASS`）**：
   - 合入两个可独立回滚 commit（合计 `7 files, +191/-34`）：**P0-1**（`7644c18`，`VLLM_ASCEND_A5_TREE_VALID_MASK=1`）与 **P1-2**（`a1d7bcd`，`VLLM_ASCEND_A5_MC2_PARTIAL_TARGET=1`），均保持源码默认 `0`。
   - **BS=4 核心突破**：消除部分填充 rank 上 `MqsmlaKernel` 尾步异常（`3,600–4,061 -> 725–755 us`，C1 L20-27 约 **`18×`** 加速），`npu_steady` 降低约 `2.0 ms/step`（`19,785–20,021 -> 17,840–18,163 us`）；`w4a_p01_p12_k0` 实测 ITL p50 `18.0 ms`（`-2.5 ms / -12.2%`）、TPOT p50 `15.3 ms`（`-1.9 ms / -11.0%`，点估计优于 `b0` `15.4 ms`）、E2EL p50 `4225.2 ms`（`-386.2 ms`，优于 `b0` `4275.0 ms`）。
   - **BS=8 与 BS=1 验证**：`BS=1` 零回退（`w4a_p01` ITL p50 `13.1 ms`、`w4a_p01_p12_k0` `13.2 ms`）；`BS=8`（`gear=3`）全部 4 rank `MqsmlaKernel` 稳定在 `743–798 us`（`all_max <= 1,288 us` vs Wave 3A 尾步 `4,189 us`），`p12_k0` 在热态下零 19s 冷编译尖峰（`TTFT avg 416.2 ms`，ITL p50 `20.8 ms`）。

---

## 二、实验环境、硬件拓扑与统一评测口径

### 2.1 硬件与部署约束

| 维度 | 锁定配置 / 实测约束 |
|---|---|
| 芯片型号 | Ascend 950DT（`Ascend950DT_9582`，96GB HBM） |
| 整机卡健康状态 | 共 7 卡；`NPU 0,1,2,3,5,6` 正常，`NPU 4` Alarm |
| 本次使用卡号 | 严格使用前 4 张健康卡：`0,1,2,3`（`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`） |
| 并行拓扑 | **`TP=1 / DP4 / EP4`**（仅支持 `TP=1`） |
| TP4 不支持原因 | A5 底层 `ops/mixed_quant_sparse_flash_mla_metadata.py:580` 硬限制 `num_heads_q == 64` |
| 模型权重 | `DeepSeek-V4.1-Flash-1214-L28`（L28 减层权重，仅用于架构/步时验证） |
| 运行与评测参数 | `BS=1`，`MAX_NUM_SEQS=2`，`num_speculative_tokens=7`，`FULL_DECODE_ONLY`，`combine_quant_mode=4` |
| 评测集 | `ais_bench`：古文背诵 `dsv41_prose_perf`（`N=4`）、GSM8K `dsv41_gsm8k_perf`（`N=4`） |

### 2.2 统一单步耗时公式与 A3 满血 AL 基准

> [!IMPORTANT]
> 全部 6 个阶段主表均使用以下**同一公式**从 `ais_bench` 原始日志提取，确保跨阶段严格可比，并严格区分 **L28 实测值**与 **A3 折算值**：
> - `step_ms = (E2EL_avg - TTFT_avg) / (Drafts / Success)`
> - `R_step = step_ms(tree) / step_ms(b0)`
> - `Required_AL_Gain_% = (R_step - 1) * 100%`（净胜链式 `b0` 所需的最低 AL 相对增益）
> - `A3_TPOT = step_ms(L28_measured) / A3_AL`（跨环境折算值，非满血实机实测 TPOT）

**A3 满血接收长度（AL）基准**（参考来源 `docs/dsv41_a3_tree_acceptance_length.md`，按远端 `dp4_wave2a_v2/wave2a_v2_summary.json` 锁定口径）：

| 档位（验证宽度 `W`） | 古文 `A3_AL` | 古文相对 `b0` 增益 / 盈亏线 | GSM8K `A3_AL` | GSM8K 相对 `b0` 增益 / 盈亏线 | 说明 |
|---|---:|---|---:|---|---|
| `b0`（`W=8`） | `4.627` | 基线（`1.0000x`） | `4.677` | 基线（`1.0000x`） | 最优链式 DSpark 基线 |
| `b8_k4`（`W=9`） | `—` | `—` | `—` | `—` | 无 A3 满血 AL，仅报告 `R_step` 与净胜门槛 |
| `b10_k6`（`W=11`） | `—` | `—` | `—` | `—` | 无 A3 满血 AL，仅报告 `R_step` 与净胜门槛 |
| `b15_k8`（`W=16`） | `5.663` | **`+22.39%`**（`R_step < 1.2239x`） | `5.677` | **`+21.38%`**（`R_step < 1.2138x`） | 树投机主力档位 |

> 注：L28 减层权重自身接收长度较低（Wave 2A 实测 `b0=1.04/1.09`、`b8_k4=1.08/1.15`、`b10_k6=1.12/1.21`、`b15_k8=1.09/1.15`），与 Phase 3B 保持一致，因此 L28 仅用于步时与开销比验收。

---

## 三、全阶段端到端性能演进总览（Stage 0–5 + Stage 7 Wave 3A Clean）

### 3.1 演进路径与趋势图

```mermaid
flowchart LR
    S0["Stage 0: Baseline\nProse b15_k8: 34.278 ms\nR=1.2944x"] --> S1["Stage 1: Phase 1\n+OP_RACE=b\n18.581 ms (-15.697 ms)\nR=1.2770x"]
    S1 --> S2["Stage 2: Phase 2\n+绑核/多流/异步/FIX_MTP_COPY\n17.556 ms (-1.025 ms)\nR=1.3072x"]
    S2 --> S3["Stage 3: Phase 3\n+IDLE_DP_ZERO_ATTN=1\n14.809 ms (-2.747 ms)\nR=1.2198x (破Prose线)"]
    S3 --> S4["Stage 4: Phase 3B\n+MQSMLA_WRAP=1\n13.863 ms (-0.946 ms)\nR=1.2188x"]
    S4 --> S5["Stage 5: Wave 2A\n+A1 / A4 / A5-2\n13.339 ms (-0.524 ms)\nR=1.1719x (双基准净胜)"]
    S5 --> S7["Stage 7: Wave 3A Clean\n+F1/F2/A2/A1.1/B3\n13.162 ms (-177 us)\nR=1.1558x"]
```

```mermaid
xychart-beta
    title "古文背诵 (Prose, BS=1) 全阶段 step_ms 演进 (ms)"
    x-axis ["S0 Base", "S1 P1", "S2 P2", "S3 P3", "S4 P3B", "S5 W2A", "S7 W3A"]
    y-axis "step_ms (ms)" 0 --> 36
    bar "b15_k8 (W=16)" [34.278, 18.581, 17.556, 14.809, 13.863, 13.339, 13.162]
    line "b0 (W=8)" [26.482, 14.551, 13.430, 12.141, 11.374, 11.382, 11.388]
```

```mermaid
xychart-beta
    title "GSM8K (BS=1) 全阶段 step_ms 演进 (ms)"
    x-axis ["S0 Base", "S1 P1", "S2 P2", "S3 P3", "S4 P3B", "S5 W2A", "S7 W3A"]
    y-axis "step_ms (ms)" 0 --> 36
    bar "b15_k8 (W=16)" [34.164, 18.517, 17.469, 14.711, 13.732, 13.224, 13.021]
    line "b0 (W=8)" [26.330, 14.397, 13.238, 11.901, 11.148, 11.165, 11.153]
```

> 注：Wave 2B B1（`LMHead` BF16 `FRACTAL_NZ`）已在门禁阶段直接裁剪未合入主表，Wave 3A Clean 记为 **Stage 7**。

### 3.2 古文背诵（`dsv41_prose_perf`，L28 4 卡实测）

| 阶段 | 实验标签 / 新增开关 | `b0` `step_ms` (`p50`) | `b8_k4` `step_ms` (`p50`) | `b10_k6` `step_ms` (`p50`) | `b15_k8` `step_ms` (`p50`) | `b15_k8 / b0` (`R_step`) | 备注（`ITL_max` / 盈亏状态） |
|---|---|---:|---:|---:|---:|---:|---|
| **Stage 0** | `bs1_budget_sweep`（Stock A5 Baseline） | `26.482` (`26.3`) | `28.290` (`28.2`) | `30.283` (`30.2`) | `34.278` (`34.2`) | `1.2944x` | `b0 max=110.2`, `b15_k8 max=42.6` |
| **Stage 1** | `dp4_race_b_v2`（+`OP_RACE=b`） | `14.551` (`14.3`) | `15.837` (`15.7`) | `—` | `18.581` (`18.4`) | `1.2770x` | 较 S0：`b0 -11.931`, `b15_k8 -15.697 ms` |
| **Stage 2** | `dp4_phase2_opt`（+绑核/多流/异步/`FIX_MTP_COPY=1`） | `13.430` (`13.2`) | `14.687` (`14.6`) | `15.530` (`15.4`) | `17.556` (`17.4`) | `1.3072x` | 较 S1：`b0 -1.121`, `b15_k8 -1.025 ms` |
| **Stage 3** | `dp4_phase3_zero_attn_v2`（+`IDLE_DP_ZERO_ATTN=1`） | `12.141` (`11.9`) | `13.267` (`13.2`) | `13.786` (`13.6`) | `14.809` (`14.6`) | **`1.2198x`** | 首次压至 `1.2239x` 线以下 |
| **Stage 4** | `dp4_phase3b_mqsmla_wrap_v2`（+`MQSMLA_WRAP=1`） | `11.374` (`11.2`) | `12.631` (`12.6`) | `13.012` (`13.0`) | `13.863` (`13.8`) | **`1.2188x`** | 较 S3：`b0 -0.767`, `b15_k8 -0.946 ms` |
| **Stage 5** | `dp4_wave2a_v2`（+**A1**+**A4**+**A5-2**） | `11.382` (`11.2`) | `12.202` (`12.1`) | `12.553` (`12.5`) | `13.339` (`13.3`) | **`1.1719x`** | 较 S0：`b0 -57.0%`, `b15_k8 -61.1%` (**2.57×**) |
| **Stage 7** | `dp4_wave3a_clean`（+**F1**+**F2**+**A2**+**A1.1**+**B3**） | **`11.388`** (`11.20`) | **`12.046`** (`12.00`) | **`12.432`** (`12.40`) | **`13.162`** (`13.10`) | **`1.1558x`** | 较 S5：`b0 +0.053%`, `b15_k8 −177μs`；`-65.9` launches/step |

### 3.3 GSM8K（`dsv41_gsm8k_perf`，L28 4 卡实测）

| 阶段 | 实验标签 / 新增开关 | `b0` `step_ms` (`p50`) | `b8_k4` `step_ms` (`p50`) | `b10_k6` `step_ms` (`p50`) | `b15_k8` `step_ms` (`p50`) | `b15_k8 / b0` (`R_step`) | 备注（`ITL_max` / 盈亏状态） |
|---|---|---:|---:|---:|---:|---:|---|
| **Stage 0** | `bs1_budget_sweep`（Stock A5 Baseline） | `26.330` (`26.3`) | `28.254` (`28.2`) | `30.212` (`30.1`) | `34.164` (`34.1`) | `1.2975x` | `b0 max=28.3`, `b15_k8 max=36.8` |
| **Stage 1** | `dp4_race_b_v2`（+`OP_RACE=b`） | `14.397` (`14.4`) | `15.767` (`15.7`) | `—` | `18.517` (`18.4`) | `1.2862x` | 较 S0：`b0 -11.933`, `b15_k8 -15.647 ms` |
| **Stage 2** | `dp4_phase2_opt`（+绑核/多流/异步/`FIX_MTP_COPY=1`） | `13.238` (`13.2`) | `14.607` (`14.6`) | `15.457` (`15.3`) | `17.469` (`17.3`) | `1.3196x` | 较 S1：`b0 -1.159`, `b15_k8 -1.048 ms` |
| **Stage 3** | `dp4_phase3_zero_attn_v2`（+`IDLE_DP_ZERO_ATTN=1`） | `11.901` (`11.9`) | `13.156` (`13.1`) | `13.723` (`13.7`) | `14.711` (`14.6`) | `1.2361x` | 距 `1.2138x` 线仍差 `0.0223x` |
| **Stage 4** | `dp4_phase3b_mqsmla_wrap_v2`（+`MQSMLA_WRAP=1`） | `11.148` (`11.1`) | `12.476` (`12.5`) | `12.915` (`12.9`) | `13.732` (`13.7`) | `1.2318x` | `b0 max=14.4`, `b15_k8 max=20.4` |
| **Stage 5** | `dp4_wave2a_v2`（+**A1**+**A4**+**A5-2**） | `11.165` (`11.2`) | `12.052` (`12.1`) | `12.424` (`12.4`) | `13.224` (`13.2`) | **`1.1844x`** | `b0 max=15.0`, `b15_k8 max=18.9`；较 S0 `b15_k8 -61.3%` (**2.58×**) |
| **Stage 7** | `dp4_wave3a_clean`（+**F1**+**F2**+**A2**+**A1.1**+**B3**） | **`11.153`** (`11.10`) | **`11.936`** (`11.90`) | **`12.316`** (`12.30`) | **`13.021`** (`13.00`) | **`1.1675x`** | 较 S5：`b0 −0.107%`, `b15_k8 −203μs`；`-65.9` launches/step |

### 3.4 逐阶段收益贡献拆解（`ms/step`）

| 跃迁阶段 | 核心优化内容 | `b0` Prose Δ | `b0` GSM8K Δ | `b15_k8` Prose Δ | `b15_k8` GSM8K Δ | 特征说明 |
|---|---|---:|---:|---:|---:|---|
| S0 → S1 | `VLLM_ASCEND_A5_OP_RACE=b` | `-11.931` | `-11.933` | `-15.697` | `-15.647` | 最大单阶段收益，全局基座加速 |
| S1 → S2 | CPU 绑核 + 多流重叠 + `--async-scheduling` + `FIX_MTP_COPY=1` | `-1.121` | `-1.159` | `-1.025` | `-1.048` | `b0` 降幅略大，故 `R_step` 短期微升 |
| S2 → S3 | `VLLM_ASCEND_A5_IDLE_DP_ZERO_ATTN=1` | `-1.289` | `-1.337` | `-2.747` | `-2.758` | 树路径收益是 `b0` 的 2 倍以上，打破瓶颈 |
| S3 → S4 | `VLLM_ASCEND_A5_MQSMLA_WRAP=1` | `-0.767` | `-0.753` | `-0.946` | `-0.979` | 消除非满 tile 尾列 bank 冲突 |
| S4 → S5 | **A1** + **A4** + **A5-2**（Wave 2A） | `+0.008` | `+0.017` | **`-0.524`** | **`-0.508`** | 树专属定向优化，`b0` 基本持平无回归 |
| **小计（S0 → S5）** | Wave 2A v2 全链路联合优化 | **`-15.100` (`-57.0%`)** | **`-15.165` (`-57.6%`)** | **`-20.939` (`-61.1%`)** | **`-20.940` (`-61.3%`)** | `b15_k8` 绝对树差从 `7.796` 压至 `1.957 ms`（Prose） |
| S5 → S7 | **F1** + **F2** + **A2** + **A1.1** + **B3**（Wave 3A Clean） | `+0.053%` | `−0.107%` | **`−177μs`** | **`−203μs`** | 减少 `65.9` 次 kernel launch/step；树增量消除 `9.35% / 9.28%` |

> 注：Wave 2A 中间档位较 Stage 4 改善同样显著：`b8_k4` Prose `-0.429 ms` / GSM8K `-0.424 ms`；`b10_k6` Prose `-0.459 ms` / GSM8K `-0.491 ms`。Wave 3A Clean 剩余树增量（`b15_k8 - b0`）：Prose `13,162−11,388＝1,774μs`（由 `1,957μs` 降至 `1,774μs`），GSM8K `13,021−11,153＝1,868μs`（由 `2,059μs` 降至 `1,868μs`）。

### 3.5 冻结版本 Wave 2A（`dp4_wave2a_v2`）全档位对账表（实测 vs A3 折算）

**A. 古文背诵（`dsv41_prose_perf`, `N=4`, 全部成功 0 失败）**

| 档位 (`W`) | `step_ms` *(L28实测)* | `ITL_p50` *(L28实测)* | `L28 AL` *(L28实测)* | `E2EL_avg` *(L28实测)* | `TTFT_avg` *(L28实测)* | `R_step` *(L28实测)* | 净胜所需 AL 增益 | `A3_AL` *(A3满血基准)* | `A3_TPOT` *(跨环境折算)* | 相对 `b0` TPOT *(折算)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `b0` (`W=8`) | `11.382 ms` | `11.2 ms` | `1.04` | `3012.7 ms` | `218.3 ms` | `1.0000x` | `0.00%` | `4.627` | `2.460 ms` | 基线 |
| `b8_k4` (`W=9`) | `12.202 ms` | `12.1 ms` | `1.08` | `3122.7 ms` | `240.0 ms` | `1.0720x` | **`+7.20%`** | `—` | `—` | 待满血 AL |
| `b10_k6` (`W=11`) | `12.553 ms` | `12.5 ms` | `1.12` | `3106.1 ms` | `234.5 ms` | `1.1029x` | **`+10.29%`** | `—` | `—` | 待满血 AL |
| `b15_k8` (`W=16`) | `13.339 ms` | `13.3 ms` | `1.09` | `3387.8 ms` | `246.4 ms` | **`1.1719x`** | `+17.19%` | `5.663` (`+22.39%`) | **`2.355 ms`** | **`-4.26%` 净胜** |

**B. GSM8K（`dsv41_gsm8k_perf`, `N=4`, 全部成功 0 失败）**

| 档位 (`W`) | `step_ms` *(L28实测)* | `ITL_p50` *(L28实测)* | `L28 AL` *(L28实测)* | `E2EL_avg` *(L28实测)* | `TTFT_avg` *(L28实测)* | `R_step` *(L28实测)* | 净胜所需 AL 增益 | `A3_AL` *(A3满血基准)* | `A3_TPOT` *(跨环境折算)* | 相对 `b0` TPOT *(折算)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `b0` (`W=8`) | `11.165 ms` | `11.2 ms` | `1.09` | `2804.4 ms` | `177.9 ms` | `1.0000x` | `0.00%` | `4.677` | `2.387 ms` | 基线 |
| `b8_k4` (`W=9`) | `12.052 ms` | `12.1 ms` | `1.15` | `2851.6 ms` | `182.0 ms` | `1.0794x` | **`+7.94%`** | `—` | `—` | 待满血 AL |
| `b10_k6` (`W=11`) | `12.424 ms` | `12.4 ms` | `1.21` | **`2795.3 ms`** | `183.1 ms` | `1.1128x` | **`+11.28%`** | `—` | `—` | 待满血 AL（L28 E2EL 已反超 `b0`） |
| `b15_k8` (`W=16`) | `13.224 ms` | `13.2 ms` | `1.15` | `3106.7 ms` | `180.9 ms` | **`1.1844x`** | `+18.44%` | `5.677` (`+21.38%`) | **`2.329 ms`** | **`-2.44%` 净胜** |

### 3.6 Wave 3 全量 4 卡端到端对账表（`dp4_wave3a_clean` + `dp4_wave3_mc2_1` + `dp4_wave3_mc2_0` vs `Wave 2A v2`）

> 以下数据逐字摘自 [05_wave3_evidence_bundle.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave3_handoff/05_wave3_evidence_bundle.md)（`32/32` 请求 `0` 失败，保留 `step_ms` 三位小数原始口径），明确区分 **L28 4 卡实测值（Measured）** 与 **A3 折算值（Projected）**。

| Suite | Config | Dataset | `step_ms` *(L28实测)* | `ITL_avg / p50` *(L28实测)* | `E2EL` *(L28实测)* | L28 AL *(L28实测)* | `R_step` vs `b0` *(L28实测)* | A3 TPOT *(跨环境折算)* | A3 TPOT vs `b0` *(折算)* |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Wave 2A v2** | `b0` | Prose | `11.382` | `11.30 / 11.20` | `3012.7` | `1.040` | `1.0000x` | `2.460 ms` | `0.00%` |
| **Wave 2A v2** | `b0` | GSM8K | `11.165` | `11.10 / 11.20` | `2804.4` | `1.085` | `1.0000x` | `2.387 ms` | `0.00%` |
| **Wave 2A v2** | `b8_k4` | Prose | `12.202` | `12.10 / 12.10` | `3122.7` | `1.083` | `1.0720x` | `2.369 ms` | `-3.68%` |
| **Wave 2A v2** | `b8_k4` | GSM8K | `12.052` | `11.90 / 12.10` | `2851.6` | `1.151` | `1.0794x` | `2.327 ms` | `-2.54%` |
| **Wave 2A v2** | `b10_k6` | Prose | `12.553` | `12.40 / 12.50` | `3106.1` | `1.119` | `1.1029x` | `2.333 ms` | `-5.15%` |
| **Wave 2A v2** | `b10_k6` | GSM8K | `12.424` | `12.30 / 12.40` | `2795.3` | `1.213` | `1.1128x` | `2.292 ms` | `-3.98%` |
| **Wave 2A v2** | `b15_k8` | Prose | `13.339` | `13.20 / 13.30` | `3387.8` | `1.086` | `1.1719x` | `2.355 ms` | `-4.25%` |
| **Wave 2A v2** | `b15_k8` | GSM8K | `13.224` | `13.10 / 13.20` | `3106.7` | `1.153` | `1.1844x` | `2.329 ms` | `-2.42%` |
| **Wave 3A Clean** | `b0` | Prose | `11.388` | `11.30 / 11.20` | `3031.7` | `1.040` | `1.0000x` | `2.461 ms` | `0.00%` |
| **Wave 3A Clean** | `b0` | GSM8K | `11.153` | `11.10 / 11.10` | `2793.4` | `1.085` | `1.0000x` | `2.385 ms` | `0.00%` |
| **Wave 3A Clean** | `b8_k4` | Prose | `12.046` | `11.90 / 12.00` | `3083.9` | `1.084` | **`1.0578x`** | `2.339 ms` | **`-4.96%`** |
| **Wave 3A Clean** | `b8_k4` | GSM8K | `11.936` | `11.80 / 11.90` | `2690.4` | `1.215` | **`1.0702x`** | `2.304 ms` | **`-3.37%`** |
| **Wave 3A Clean** | **`b10_k6`** *(推荐甜点)* | Prose | `12.432` | `12.30 / 12.40` | `2856.6` | `1.209` | **`1.0917x`** | **`2.311 ms`** | **`-6.11%`** |
| **Wave 3A Clean** | **`b10_k6`** *(推荐甜点)* | GSM8K | `12.316` | `12.20 / 12.30` | `2787.2` | `1.216` | **`1.1043x`** | **`2.272 ms`** | **`-4.71%`** |
| **Wave 3A Clean** | `b15_k8` | Prose | **`13.162`** | `13.10 / 13.10` | `3331.3` | `1.088` | **`1.1558x`** | `2.324 ms` | **`-5.57%`** |
| **Wave 3A Clean** | `b15_k8` | GSM8K | **`13.021`** | `12.90 / 13.00` | `2816.4` | `1.263` | **`1.1675x`** | `2.294 ms` | **`-3.82%`** |
| **Wave 3 + MC2=1** | `b0` | Prose/GSM8K | `11.416 / 11.176` | `11.30 / 11.10` | `3078 / 2883` | `1.027 / 1.055` | `1.0000x` | `2.467 / 2.390` | `0.00%` |
| **Wave 3 + MC2=1** | `b15_k8` | Prose/GSM8K | `13.157 / 13.039` | `13.00 / 12.90` | `3328 / 3155` | `1.088 / 1.122` | `1.1525x / 1.1667x` | `2.323 / 2.297` | `-5.83% / -3.88%` |
| **Wave 3 + MC2=0** | `b0` | Prose/GSM8K | `11.371 / 11.155` | `11.30 / 11.10` | `2999 / 2802` | `1.040 / 1.085` | `1.0000x` | `2.458 / 2.385` | `0.00%` |
| **Wave 3 + MC2=0** | `b15_k8` | Prose/GSM8K | `13.160 / 12.993` | `13.10 / 12.90` | `3372 / 2954` | `1.066 / 1.193` | `1.1573x / 1.1648x` | `2.324 / 2.289` | `-5.44% / -4.04%` |

> [!TIP]
> **推荐树规格甜点档位：`b10_k6`** — 在 Wave 3A Clean 双数据集上取得最佳 A3 TPOT 折算收益（Prose **`-6.11%`**，GSM8K **`-4.71%`**），均优于 `b15_k8`（`-5.57% / -3.82%`）与 `b8_k4`（`-4.96% / -3.37%`）。

**Stretch Target 差距复核（`b15_k8`，目标：`≤12.5ms` 且 `R≤1.14x`，状态：`MISS`）**

| 指标（`b15_k8`） | Prose | GSM8K |
|---|---:|---:|
| Wave 2A v2 | `13.339ms` | `13.224ms` |
| Wave 3A Clean | `13.162ms` | `13.021ms` |
| 实际改善 | `−177μs` | `−203μs` |
| `R_step` | `1.1558x` | `1.1675x` |
| 距 `12.5ms` | **`662μs`**（当前 `step` 时间的 `5.03%`） | **`521μs`**（当前 `step` 时间的 `4.00%`） |
| 距 `R≤1.14x` 所需降幅 | `180μs` | `307μs` |
| A3 TPOT 改善 *(折算)* | `−5.57%` | `−3.82%` |

---

## 四、逐项优化点深度拆解与 Profiling 收益归因

### 4.1 Phase 1：`VLLM_ASCEND_A5_OP_RACE=b`（受限作用域 HF32 线性投影）

- **定位与机制**：接入 `vllm_ascend/ops/tree_race_b/kernels.py`（路由自 `tree_race.py`），对 Router Gate（`[W, 5120] x [384, 5120]^T` × 28 层）、C2 压缩投影（合并两路权重为 `[1024, 5120]`）与 DSpark 线性层启用受限作用域（scoped）原生 Ascend Cube HF32 + 预打包权重缓存（不全局修改 `allow_hf32`）。
- **实测收益**（L28 4 卡）：
  - `b0`: Prose `26.482 -> 14.551 ms`（**`-11.931 ms`**），GSM8K `26.330 -> 14.397 ms`（**`-11.933 ms`**）
  - `b15_k8`: Prose `34.278 -> 18.581 ms`（**`-15.697 ms`**），GSM8K `34.164 -> 18.517 ms`（**`-15.647 ms`**）
- **意义**：单步耗时直接砍半，奠定后续针对树路径与通信屏障精细优化的基座。

### 4.2 Phase 2：系统调度重叠 + `VLLM_ASCEND_A5_FIX_MTP_COPY=1`

- **启用项**：`ENABLE_CPU_BINDING=true`、`MULTISTREAM_OVERLAP=true`、`--async-scheduling`、`VLLM_ASCEND_A5_FIX_MTP_COPY=1`。
- **实测总收益**（相对 Phase 1）：
  - `b0`: Prose **`-1.121 ms`**，GSM8K **`-1.159 ms`**
  - `b15_k8`: Prose **`-1.025 ms`**，GSM8K **`-1.048 ms`**
- **`FIX_MTP_COPY=1` 单独归因**（Wave 2A 对照验证）：
  - **根因**：每步执行 2 次 `[8192, 20480]` BF16（`335.5 MB`）全量 `TensorMove`。
  - **收益**：`TensorMove` 从 **`428.2 -> 14.3 us/step`**，单独净省 **`-0.414 ms/step`**。
  - **副产物**：独立验收中亦将 `TensorMove = 14.3 us/step` 作为环境无污染一致性门禁（首跑污染数据已作废）。

### 4.3 Phase 3：`VLLM_ASCEND_A5_IDLE_DP_ZERO_ATTN=1`（空闲 DP 零长度注意力短路）

- **根因**：`TP=1 / DP4 / EP4` 且 `BS=1` 时，仅有 1 张活跃 DP 卡处理真实请求，其余 3 张空闲 DP 卡在 dummy run 期间仍执行无意义的完整 `MqsmlaKernel`（单卡空转 **`4.37 ms/step`**），严重拖累全局 EP4 集合通信屏障。
- **方案**：通过静态零长度缩放张量短路空闲 DP 卡 dummy run 的注意力计算。
- **Profiling 与实测收益**：
  - 空闲卡 `MqsmlaKernel`：**`4.37 -> 0.22 ms/step`（19.6× 加速）**。
  - 端到端收益（相对 Phase 2）：`b0` Prose **`-1.289 ms`** / GSM8K **`-1.337 ms`**；`b15_k8` Prose **`-2.747 ms`** / GSM8K **`-2.758 ms`**。
  - 里程碑：古文背诵 `b15_k8` `R_step` 从 `1.3072x` 骤降至 **`1.2198x`**，**首次压破 `1.2239x` 盈亏平衡线**。

### 4.4 Phase 3B：`VLLM_ASCEND_A5_MQSMLA_WRAP=1`（独立 `cannbot-dsl` 尾列回绕算子）

- **根因**：原生 `MqsmlaKernel` 在树/稀疏非满 tile 尾列直接 clamp 重复最后有效索引，触发严重 L2/HBM bank 冲突，导致 `W=8 -> 16` 出现 **2.87× 超线性劣化**（`53.2 -> 152.6 us/层`，整步树差值高达 **`+2.443 ms/step`**）。
- **方案**：新增独立 `cannbot-dsl` 算子 `vllm_ascend/ops/tree_race_b/mqsmla_wrap.py`：
  - 采用 4 步循环回绕 `range_constexpr(4)`（避免非满 tile 尾列聚簇读取同一索引）。
  - 预编译 4 个 `.so` 缓存于 `mqsmla_wrap_cache/`，加载耗时仅 **`0.016s`**。
  - 精度与边界安全：**`bit_exact=True, max_diff=0.00e+00`**，通过 `0xFF` NaN 毒化测试（零泄漏）。
- **Profiling 与实测收益**：
  - 活跃卡 `MqsmlaKernel`：**`2.112 -> 0.803 ms/step`（2.63× 加速）**。
  - C2 主层单层耗时：**`81–104 -> 27–29 us`（2.87× 加速）**。
  - `MqsmlaKernel` 树差值（`b15_k8 - b0`）：**`+2.443 -> +0.239 ms/step`（砍掉 `-90.2%`）**。
  - 端到端收益（相对 Phase 3）：`b0` Prose **`-0.767 ms`** / GSM8K **`-0.753 ms`**；`b15_k8` Prose **`-0.946 ms`** / GSM8K **`-0.979 ms`**。

### 4.5 Wave 2A：A1 + A4 + A5-2 协同优化（冻结版核心新增）

相对 Phase 3B，Wave 2A 带来 **`b15_k8` Prose `-0.524 ms` / GSM8K `-0.508 ms`**（`b8_k4 -0.429 / -0.424 ms`、`b10_k6 -0.459 / -0.491 ms`），而 **`b0` 基本持平无回归**（`+0.008 / +0.017 ms`）。

| 编号 | 开关名 | 涉及源码 | 根因与方案 | Profiling / 微基准实测对账 |
|---|---|---|---|---|
| **A1** | `VLLM_ASCEND_A5_TREE_DSA_OVERLAP=1` | `dsa_v41.py`（`_multistream_tree_preprocess_a5`） | 原树路径未复用 `b0` 的 `dsv4_dsa_overlap_stream()`，导致 KV 投影/Norm/RoPE/SWA 写入全量串行在主流上（`+0.553 ms/step` 惩罚）。补丁复用辅助流并共享 `wq_a/wkv` 输入量化，通过 `record_event`/`wait_event` 在 `ori_bt` 后设备侧合流（无 Host 同步）。 | 副流 `stream=186` 承载 **`505.9 us/step`**；`DynamicMxQuant` 降至 **`164.2/step`**（少于 `b0` 的 `169.2/step`）；主流核累计耗时差距收窄至仅 **`+103.4 us/step`**（`b15_k8 10,479.3` vs `b0 10,375.9 us/step`）。 |
| **A4** | `VLLM_ASCEND_TREE_TOPK_LSE_V2=1` | `topk_lse_v2.py` + `scoring.py` | 树候选筛选 `[1,8,129280]` 原路径 `TopKV2 + LogSoftmaxV2` 占 `312.1 us/step`。采用**代数拆分**：CANN 原生 BF16 `topk` + 48 核 2-stage Triton BF16→FP32 online `logsumexp`（淘汰原纯 Triton TopK 方案）。 | NPU 1 微基准：`M=1: 31.0 -> 22.5 us (1.38x)`、`M=8: 56.1 -> 38.5 us (1.46x)`，`id_eq=True`，`max_err <= 9.5e-7`。4 卡端到端 Profiling：`LogSoftmaxV2 = 0`，`TopKV2 (142.2) + _bf16_lse_stage1 (72.8) + _bf16_lse_stage2 (17.2) = 232.2 us/step`（较 Phase 3B `312.1 us/step` 净省 **`-79.9 us/step`**，`-25.60%`）。 |
| **A5-2** | `VLLM_ASCEND_STATIC_SMLA_META=1` | `dsa_v41.py` | `build_smla_metadata` 触发 AI_CPU fallback（串行化流执行）。针对 `BS=1` 将静态 `smla_meta` 提升至模块级永久缓存（脱离 ACLGraph，强引用 `dummy_len`/`canonical_qsl`/`metadata`）。 | AI_CPU `_Z23_mqsmla_metadata_kernel` 由 **`3.1/step (45.9 us)` 降至 `1.1/step (20.1 us)`**（剩余 1 次在 DFlash）；两类 Metadata 核合计 **`79.8 -> 22.6 us/step`**（较 `b0` 减少 **`57.2 us/step`**）。 |

**A1 树路径双流时序示意图**：

```text
MAIN (stream=188): slots → shared_quant → Q_a → record(P2) → Q_norm → Q_b_quant
                   → record(P3) → wait(KV_MM) → Q_b → Q_RoPE → cast → ori_bt
                   → wait(AUX_DONE) → register_commit → ... → MQSMLA

AUX  (stream=186): wait(P2) → KV_MM → record(KV_MM) → wait(P3)
                   → KV_norm → KV_RoPE → SWA_write → record(AUX_DONE)
```

### 4.6 Wave 2A 活跃卡（`dp1`）Profiling 剩余差值结构

以 `dp4_wave2a_v2` 的 `b15_k8`（`dp1`）对比 `b0`（`dp1`）为例（单位 `us/step`）：

| 观测项 | `b15_k8` (`dp1`) | `b0` (`dp1`) | 差值 (`b15_k8 - b0`) | 归因说明 |
|---|---:|---:|---:|---|
| 端到端整步差（Prose） | `13,339` | `11,382` | **`+1,957`** | `ais_bench` 统一公式实测 |
| 主流核累计耗时 | `10,479.3` (`stream=188`) | `10,375.9` (`stream=19`) | **`+103.4`** | A1 卸载后主流核几乎打平 |
| 副流并行卸载耗时 | `505.9` (`stream=186`) | `613.7` (`stream=16`) | `-107.8` | KV 路径已成功并行卸载 |
| 隐含非核空洞（推算差额） | — | — | **`~1,853.6`** | **Wave 3 P1 核心攻坚目标**（同步/流间/Host 空洞） |
| 主要单算子差：`GroupedMatmul` | `2,778.3` | `2,303.8` | **`+474.5`** | MoE FP4 专家计算随验证宽度增长 |
| 主要单算子差：`MqsmlaKernel` | `825.7` | `579.0` | **`+246.7`** | 注意力验证宽度翻倍（V2 回绕后已压掉 90.2% 劣化） |
| 树候选筛选 A4 合计 | `232.2` | `0.0` | `+232.2` | `LogSoftmaxV2 = 0`，较 Phase 3B 省 `79.9 us/step` |
| 两类 Metadata 核合计 | `22.6` | `79.8` | **`-57.2`** | A5-2 永久缓存生效 |

### 4.7 Wave 3A Clean 五项冻结优化（F1 + F2 + A2 + A1.1 + B3）与门禁证据

Wave 3A 新增开关在源码中均默认 `0`（或空），保持 Stock 行为不变。四卡 Active-Rank Profile（`W2A_v2 b15` → `W3A_clean b15`）实测 **`total_kernels/step`: `1667.1 -> 1601.2`（消除 `-65.9` kernel launches/step）**。

| 编号 | 开关名 | 涉及源码 | 单卡微基准门禁（均 100% Bit-Exact） | 四卡 Active-Rank Profile 实测验证 |
|---|---|---|---|---|
| **F1** | `VLLM_ASCEND_A5_TREE_SKIP_LINEAR_METADATA=1` | `dsa_v41.py` | 待补独立单卡明细（独立验收标为 `FREEZE_ON*`） | `_build_packed_cache_slot_mapping` `12.3 -> 1.5 calls/step`（`68.0 -> 7.2 us`，`−60.8μs`，48-step 窗口内仅 1 次 prefill，decode 为 `0`）；`_build_window_indices` `1.0 -> 0.0 calls/step`（`4.1 -> 0.2 us`，`−3.9μs`）。 |
| **F2** | `VLLM_ASCEND_A5_TREE_REPLAY_FASTPATH=1` | `full_graph.py` | 待补独立生效及精度证据（独立验收标为 `FREEZE_ON*`） | 已纳入 `dp4_wave3a_clean` 实测组合。 |
| **A2** | `VLLM_ASCEND_A5_TREE_REUSE_SCRATCH_SLOTS=1` | `a5_packed_pages.py` + `dsa_v41.py` | `NPU 0`：`12 -> 3` launches，`61.83 -> 20.24 us`（`-41.59 us` isolated），parity `A->B->A` NPUGraph replay 100% bit-exact PASS | `_build_a5_scratch_slots` `11.8 -> 2.9 calls/step`（`78.6 -> 21.2 us`，**`-57.4 us/step`**）。 |
| **A1.1** | `VLLM_ASCEND_A5_TREE_LSE_NORM_FUSE=1` | `topk_lse_v2.py` | `NPU 0`：`M=1` `22.55 -> 21.07 us`，`M=8` `39.22 -> 36.40 us`，est `-18.41 us/step`，`max_err=0.000e+00`，`keep_origin_chain=False/True` PASS | `_bf16_lse_stage2_fused_scores` `0.0 -> 7.0 calls/step`（`16.1 us`，消除 14 个 Cast+Sub launches）。 |
| **B3** | `VLLM_ASCEND_A5_TREE_POST_REJECT_FUSE=1` | `fused_compact_query.py` + `kv_layout.py` + `full_graph.py` | `NPU 1`：1D per-request plan kernel + column-partitioned UB-staged in-place relocation，9 项对抗测试（`all_accept`, `all_reject`, `non_contiguous`, `inplace_overlap`, `reverse_overlap`, `partial`, `inactive`, `multi_req`, `short_req`）+ 16 次动态输入 NPUGraph 回放 100% bit-exact PASS；`43.2 -> 14.6 us`（`2.95x`，`block_d=256`） | `_fused_compact_plan_and_pos` `1.0`（`3.5 us`）+ `_fused_compact_rows_inplace` `3.9`（`17.0 us`），`ScatterNdUpdate` `4.9 -> 0.0`（`21.6 -> 0.0 us`）。 |

### 4.8 Wave 3A 剩余结构性开销与 `B1 (IDLE_DP_MC2_ACTIVE=0/1)` 根因分析

- **剩余树增量开销（`b15_k8 - b0`）**：
  - Prose：`13,162−11,388＝1,774μs`（较 Wave 2A v2 `1,957μs` 消除 `9.35%`）。
  - GSM8K：`13,021−11,153＝1,868μs`（较 Wave 2A v2 `2,059μs` 消除 `9.28%`）。
- **`B1`（`VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE={empty, 1, 0}`，状态缓存于 `ascend_forward_context.py` + `platform.py` 失效机制）实证结论**：
  - 零 hang、零 crash、零精度损失；在 `MC2=0` 下 `IDLE avg DispatchV3` 从 **`2744.8 -> 2369.8 us`（`-375 us`）**。
  - 然而核心专家计算在 `MC2=-1/1/0` 间几乎不变：`GroupedMatmul` **`2776.2 vs 2783.7 us`**、`IDLE GroupedMatmul` **`2703.3 vs 2704.1 us`**、`SwigluGroupQuant` **`1774.3 vs 1773.3 us`**。
  - **根因**：在 A5 `W4A4 MXFP4` `DP4/EP4` 路径下，`GroupedMatmul` / `SwigluGroupQuant` 仍按静态捕获缓冲区 `[ep_world * W * top_k]`（`W=16` 为 `512` rows vs `W=8` 为 `256` rows）与 96-local-expert weight-bound GEMM 执行，不受 `x_active_mask` 缩减影响，因此 `Dispatch` 局部收益未能转化为关键路径端到端收益。
  - **端到端变化（相对 Clean）**：`MC2=1` 的 `b15_k8` 仅 **`−5/+18μs`**（且 `b0` Prose 增加 `28μs` 带来分母效应，不能据此判定 `R` 加速成功）；`MC2=0` 仅 **`−2/−28μs`**，属噪声级。
- **结构性主导因素与审计保留**：
  - `05_wave3_evidence_bundle.md` 指出剩余 `+1,774 us`（`13.162 - 11.388 ms`）结构上由 `W=16 vs W=8` EP4 MoE 静态缓冲区计算（`+1.1 ms`）+ `MQSMLA`（`+255 us`）+ `TreeBuild`（`+280 us`）主导。
  - `06_wave3_acceptance_verdict.md` 保留意见：`1,774μs` 是实测剩余增量，尚不能认定为不可突破的理论下限；因缺少 `b0/b15` 同口径关键路径差分，暂不能将全部增量归因于 MoE。

---

## 五、稳定性与兼容性修复清单

| 模块文件 | 修复内容 | 验证结果 |
|---|---|---|
| `decoder_replay_state.py` | mixed-batch 树模式下禁用 replay trim，并透传 `seq_lens_cpu_upper_bound` | 消除树模式 replay 状态错位 |
| `mixed_batch.py` | 为 `seq_lens_cpu_upper_bound` 增加 `None` 回退保护 | 防止空值边界引发异常 |
| 评测环境一致性修正 | 识别并作废首跑污染数据，确认修正后 `TensorMove` 恢复至 `14.3 us/step` | `32/32` 请求成功，`0` 失败，7 卡零进程残留 |
| Wave 3A 输出一致性与稳定性 | `dp4_wave3a_clean` / `mc2_1` / `mc2_0` 对比 Wave 2A v2 全量校验 | `b0` Prose/GSM8K **`4/4`** exact vs Wave 2A v2；`b15_k8` Prose **`3/4`** exact（`w3==mc2_1: 4/4`）；`b15_k8` GSM8K **`1/4`** exact（expected L28 truncated-model near-tie argmax + EP4 reduction non-determinism，`mc2_1` 与 `mc2_0` 间亦存在）；`32/32` 请求完成 `256/256` tokens，各档 L28 AL `>=` Wave 2A v2。*(审计要求：需为近并列 argmax 差异建立可重复归因)* |

---

## 六、门禁淘汰 / 默认关闭项与踩坑复盘

| 候选优化 / 方案 | 目标假设 | 实测 / 硬约束证据 | 未过门禁原因 | 最终处置 |
|---|---|---|---|---|
| **原纯 Triton TopK**（`topk_lse_v2` 初版） | 用单一纯 Triton kernel 融合 `TopK + LogSumExp` | NPU 1 `M=8` 实测 **`102.075 us`** vs stock **`51.813 us`**（仅 **`0.508x`**） | 性能倒退近 2× | **淘汰**，重构为代数拆分版 **A4**（CANN 原生 BF16 `topk` + 2-stage Triton FP32 online `logsumexp`） |
| **A5-1 `VLLM_ASCEND_MQSMLA_WRAP_V3=1`** | 4 级二进制回绕 `w8/w4/w2/w1` 覆盖 `cmp_len=16..25`（4 个 `.so` 存于 `mqsmla_wrap_cache_v3/`） | NPU 0 逐位一致且 `cmp=8/12/20` 加速 `1.95x–3.17x`（`215.7->78.8` / `182.1->57.5` / `78.9->40.5 us`）；但真实 4 卡 Prose 区间（`cmp≈16`）为 **`802.3 vs 766.3 us/step`**（较 V2 慢 **`+35.9 us/step`**） | 真实区间额外 3 次加法指令开销超过去重复访存收益 | **保留独立开关、默认关闭**（`0`），生产继续沿用 V2 |
| **Wave 2B B1：`LMHead` BF16 `FRACTAL_NZ` (`format=29`)** | 将 LMHead 权重转为 NZ 内部格式，目标 `402 -> <=330 us`（2 次约 `-0.16 ms`） | NPU 0 实测 `M=7/8/16` 仅 **`391.5 -> 380.0 us`**（**`1.03x`**，2 次合计仅省 `~23 us`）；且 A5 提示 `allow_internal_format=False` | 远未达 `<=330 us` 门禁，收益与内部格式风险不匹配 | **直接裁剪** |
| **TP4 / EP4 拓扑** | 尝试切分头维度降低单卡负载 | 底层 `ops/mixed_quant_sparse_flash_mla_metadata.py:580` 硬限制 `num_heads_q == 64` | 算子 ABI 硬约束，不支持 TP4 | **放弃 TP4**，固定 `TP=1 / DP4 / EP4` |
| **Wave 3 B1：`VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE=1/0`** | 通过 `x_active_mask` 抑制空闲 DP 专家侧计算与通信 | `IDLE avg DispatchV3` `2744.8 -> 2369.8 us`（`-375 us`），但 `GroupedMatmul` `2776.2 vs 2783.7 us`、`IDLE GroupedMatmul` `2703.3 vs 2704.1 us`、`SwigluGroupQuant` `1774.3 vs 1773.3 us` 几乎不变；端到端 `MC2=1` `−5/+18μs`（`b0` Prose `+28μs`）、`MC2=0` `−2/−28μs` | 静态捕获 `[ep_world * W * top_k]` 缓冲区与 96 专家权重访存不受 `x_active_mask` 影响，未形成跨数据集稳定端到端收益 | **`KEEP_OFF`**（沿用 Clean 未覆盖状态，不强制设为 `0` 或 `1`） |
| **Wave 3 B2-TailZero：`VLLM_ASCEND_A5_MQSMLA_TAIL_ZERO=0`** | 对 `MQSMLA` 尾部填充置零以降低无效计算 | 隔离微基准 `cmp=16` 虽有 `+3.77 ms` 收益，但真实 `ori/cmp=64..128` 全链路 Profile 由 **`827→910μs`** | 向量流水竞争导致负收益 | **`KEEP_OFF`**（保持默认 `0`） |
| **Wave 3 A1.2：`VLLM_ASCEND_A5_TREE_MARKOV_FUSE=0`** | 融合马尔可夫转移评分以进一步压缩小核 | 存在 **`1-ULP`** 差异 | 不满足 bit-exact 门槛 | **`EXPERIMENTAL`**（保持默认 `0`） |

> [!TIP]
> 本轮踩坑启示：**微基准特定区间加速 ≠ 真实端到端收益**（如 A5-1 V3 在 `cmp=8/12/20` 大幅领先，但在真实分布 `cmp≈16` 回退 `+35.9 us/step`）；所有算子优化必须同时通过 **NPU 逐位精度/毒化门禁 + 真实 4 卡端到端区间 Profiling 对账**。

---

## 七、独立验收结论（Codex Acceptance Engineer）

### 7.1 历史签收：Wave 2A v2（归档）

完整签收意见见 [05_acceptance_verdict.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave2_handoff/05_acceptance_verdict.md)。结论为 **`CONDITIONAL_PASS`**（工程性能 PASS，批准冻结 Wave 2A v2；A3 满血实机 TPOT 净胜待同环境复测闭环）。

| 验收项 | 状态 | 关键核验依据 |
|---|---|---|
| A1 `TREE_DSA_OVERLAP` | ✅ **PASS** | 副流承载 `505.9 us/step`，主流差距收窄至 `+103.4 us`，输入量化复用生效 |
| A4 `TREE_TOPK_LSE_V2` | ✅ **PASS** | `M=1/8` 加速 `1.38x/1.46x`，`id_eq=True`，`max_err <= 9.5e-7`；`LogSoftmaxV2` 清零，净省 `79.9 us/step`（`25.60%`） |
| A5-2 `STATIC_SMLA_META` | ✅ **PASS** | 两类 Metadata 核合计 `79.8 -> 22.6 us/step`，较 `b0` 减少 `57.2 us/step` |
| 环境一致性与稳定性 | ✅ **PASS** | 首跑污染数据作废，修正后 `TensorMove` 恢复 `14.3 us/step`；`32/32` 请求成功，L28 AL 与 Phase 3B 一致，7 卡零残留 |
| 整机性能与 `b0` 无回归 | ✅ **PASS** | `b0` 相对 Phase 3B 基本持平；`b15_k8` 较 Phase 3B 显著降低 `-0.524 / -0.508 ms` |
| 裁剪项核验 | ✅ **PASS** | 原纯 Triton TopK（`0.508x`）、A5-1 V3（`+35.9 us`）、B1 LMHead NZ（`380.0 us`）均已正确淘汰/默认关闭/裁剪 |
| A3 满血实机 TPOT 净胜 | ⚠️ **条件项** | A3 满血 AL 与 A5 L28 `step_ms` 属跨环境折算，GSM8K 余量较窄（`+2.94 pp` / `-2.44%`），待同环境满血复测闭环 |

### 7.2 最新签收：Wave 3A Clean（现行冻结依据）

完整签收意见见 [06_wave3_acceptance_verdict.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave3_handoff/06_wave3_acceptance_verdict.md)。

**最终结论：`工程验收：CONDITIONAL_PASS ｜ Stretch：MISS ｜ Wave 4：建议启动。`** — **批准 Wave 3A Clean 有条件冻结，拒绝 B1/B2 合入默认生产配方。**

| 验收项 | 判定 | 独立审计依据 |
|---|---|---|
| G1：`b0` 回退 `≤0.3%` | **PASS** | Prose `+0.053%`，GSM8K `−0.107%` |
| G2：五项优化生效且 bit-exact | **CONDITIONAL** | `A2/A1.1/B3` 双重证据完整，`F1` 缺单卡明细，`F2` 缺独立生效及精度证据 |
| G3：FULL Graph、稳定性、默认关闭 | **CONDITIONAL** | `32/32` 成功，零失败；缺完整捕获回放日志及全部新增开关默认值清单 |
| G4：`B1/B2` 实证裁决 | **PASS** | 负向及无显著收益实验均如实保留 |
| G5：性能归因与配方 | **PASS（定性）** | 结构性瓶颈方向明确，尚不能逐项闭合剩余耗时 |
| Stretch：`≤12.5ms` 且 `R≤1.14x` | **MISS** | 两数据集均未达到双指标（距 `12.5ms` 差 `662μs / 521μs`） |

**Wave 3 逐项优化签核**：

| 优化 | 裁决 | 核心依据 |
|---|---|---|
| **F1** (`TREE_SKIP_LINEAR_METADATA`) | **`FREEZE_ON*`** | Slot mapping `−60.8μs`，Window indices `−3.9μs` |
| **F2** (`TREE_REPLAY_FASTPATH`) | **`FREEZE_ON*`** | 纳入 Clean 实测组合，待补独立证据 |
| **A2** (`TREE_REUSE_SCRATCH_SLOTS`) | **`FREEZE_ON`** | `12→3` launches，四卡 `−57.4μs`，Graph parity PASS |
| **A1.1** (`TREE_LSE_NORM_FUSE`) | **`FREEZE_ON`** | 14 个 Cast/Sub 消除，`max_err=0`，预计 `−18.41μs` |
| **B3** (`TREE_POST_REJECT_FUSE`) | **`FREEZE_ON`** | 单卡 `2.95×`，9 项对抗测试及 16 次动态回放通过 |
| **B1** / `MC2=0、1` | **`KEEP_OFF`** | 未形成跨数据集稳定端到端收益 |
| **B2-TailZero** | **`KEEP_OFF`** | 全链路 `827→910μs`，向量流水竞争导致负收益 |
| **A1.2** (`TREE_MARKOV_FUSE`) | **`EXPERIMENTAL`** | 存在 `1-ULP` 差异，不满足 bit-exact 门槛 |

> \* `F1/F2` 可冻结组合配置，正式签核须补齐 G2 证据。解除 `CONDITIONAL_PASS` 条件还需补齐 FULL Graph 回放及新增开关默认值证据，并对 `b15` 输出一致率（Prose `3/4`、GSM8K `1/4`）建立可重复的近并列 argmax 差异归因，避免将算子级 bit-exact 等同于端到端确定性。

---

## 八、Wave 4A（跨 BS=1/4/8 Profiling 剖析与 P0-1/P1-2 落地）

### 8.1 代码提交、开关与 Gate A 验证（`YzTongNiar/vllm-ascend` 分支 `dsv41_tree_a5`）

基于 Wave 3A Clean 冻结提交 **`bbe9c21`**，Wave 4A 拆分为两个可独立回滚的 commit（合计 **`7 files changed, +191/-34`**），双开关在源码中均保持**默认 `0`（OFF）**：

| 编号 / Commit | 文件数与 Diffstat | 提交信息 / 涉及文件 | 开关（默认值） | Verifier 裁决与启用条件 |
|---|---|---|---|---|
| **P0-1** `7644c18` | `5 files, +154/-23` | `perf(a5-tree): fuse request validity into packed indices and joint topk`<br>• `vllm_ascend/worker/v2/spec_decode/tree/chain_pack.py`<br>• `vllm_ascend/ops/triton/spec_decode/tree/a5_packed_pages.py`<br>• `vllm_ascend/ops/triton/spec_decode/tree/a5_joint_topk.py`<br>• `vllm_ascend/models/deepseek_v41/indexer.py`<br>• `vllm_ascend/attention/dsa_v41.py` | `VLLM_ASCEND_A5_TREE_VALID_MASK=1`（默认 `0`） | **`ENABLE_CONDITIONAL`** — 批准已验证配置灰度启用，优先候选 |
| **P1-2** `a1d7bcd` | `2 files, +37/-11` | `fix(a5-mc2): preserve partial target mask for prefix-packed graph replay`<br>• `vllm_ascend/ascend_forward_context.py`<br>• `vllm_ascend/worker/v2/spec_decode/tree/full_graph.py` | `VLLM_ASCEND_A5_MC2_PARTIAL_TARGET=1`（默认 `0`） | **`ENABLE_CONDITIONAL`** — 仅在 `VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE=0` 且严格前缀布局下必须配套开启，以防止覆盖上游 `platform.py:714-717` 的 partial mask |

- **Gate A（NPU 0 单元与状态转换验证，4/4 PASS）**：
  1. 全部 7 个修改 `.py` 文件 `py_compile`：**PASS**。
  2. `a5_packed_pages`（`build_a5_tree_ori_indices` + `build_a5_tree_cmp_short_indices` C1 `RATIO=1` & C2 `RATIO=2`）在 `full(2) -> partial(1) -> dummy(0)` 及脏缓冲区预填充（`999`）下：真实 `req0` 输出逐位一致，填充 `req1` 与 dummy 100% 写入 `length=0, index=-1`：**PASS**。
  3. `apply_a5_idle_dp_mc2_mask` 在 `32 -> 16 -> 0 -> 32` 切换下缓存一致性与前缀有效掩码精确：**PASS**。
  4. `a5_joint_topk.merge_a5_tree_indexer_topk`（Triton `_score_private_kernel` + `_merge_private_kernel`，长上下文）在 `full(2) -> partial(1) -> dummy(0)` 下：真实 `req0` 逐位一致，填充/dummy 100% 写入 `length=0, index=-1`：**PASS**。

### 8.2 跨 BS=1/4/8 端到端实测对比（L28 4 卡 `NPU 0..3`，`1650.0 MHz`，`MAX_NUM_SEQS=8`，0 失败）

> 评测集：`ais_bench` 古文背诵（`dsv41_prose_perf`），全部配置 0 请求失败（**L28 4 卡实测值 Measured**）。

| BS | 配置 / 变体 | ITL avg (`ms`) | ITL p50 (`ms`) | ITL p90 (`ms`) | ITL max (`ms`) | TPOT p50 (`ms`) | E2EL p50 (`ms`) | Throughput (`tok/s`) | AL (`L28`) | 关键说明 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `b0`（Wave 3A ref） | `11.0` | `11.1` | `11.3` | `14.4` | `10.0` | `2718.1` | `—` | `1.085` | 链式基线 |
| 1 | `b15_k8`（Wave 3A） | `13.1` | `13.2` | `13.4` | `40.8` | `12.0` | `3216.0` | `—` | `1.103` | `R_p50 = 1.189x` |
| 1 | **`w4a_p01`**（P0-1 only） | `13.0` | `13.1` | `13.4` | `18.8` | `12.4` | `3336.9` | `77.15` | `1.06` | 无回退 |
| 1 | **`w4a_p01_p12_k0`**（P0-1+P1-2，`MC2_ACTIVE=0`） | `13.1` | `13.2` | `13.4` | `18.9` | `12.4` | `3318.8` | `78.27` | `1.08` | 无回退 |
| 4 | `b0`（Wave 3A ref） | `16.0` | `16.0` | `16.2` | `184.2` | `15.4` | `4275.0` | `—` | `1.034` | 链式基线 |
| 4 | `b15_k8`（Wave 3A，DP4 `(0,1,1,2) gear=2`） | `20.2` | `20.5` | `20.9` | `157.4` | `17.2` | `4611.4` | `—` | `1.211` | `R_p50 = 1.281x`；部分填充 rank `MqsmlaKernel` `3,600–4,061 us`，C1 L20-27 `334–347 us` |
| 4 | **`w4a_p01`**（P0-1 only） | `17.7` | **`18.0`**（`-2.5 ms / -12.2%`） | `18.4` | `274.5` | **`16.2`**（`-1.0 ms`） | `4520.7` | `215.43` | `1.11` | 核心收益来源 |
| 4 | **`w4a_p01_p12_k0`**（P0-1+P1-2，`MC2_ACTIVE=0`） | `17.9` | **`18.0`**（`-2.5 ms / -12.2%`） | **`18.3`**（`-2.6 ms`） | `267.0` | **`15.3`**（`-1.9 ms / -11.0%`） | **`4225.2`**（`-386.2 ms`） | **`228.44`** | `1.19` | TPOT/E2EL 点估计优于 `b0`（`15.4 ms` / `4275.0 ms`）；ITL p50 仍慢 `12.5%` |
| 8 | `b0`（Wave 3A ref，`gear=3`） | `27.4*` | `18.0` | `18.4` | `18892.6` | `17.4` | `—` | `—` | `1.047` | 冷 JIT 尖峰 |
| 8 | `b15_k8`（Wave 3A warm，均衡 `(2,2,2,2) gear=2`） | `18.1` | `17.9` | `19.7` | `224.8` | `15.7`（`-9.8%` vs `b0`） | `4391.4` | `408.60` | `1.157` | `R_p50 = 0.994x`；尾步 52–56 `MqsmlaKernel` 尖峰 `4,124–4,189 us` |
| 8 | `w4a_p01`（`gear=3` 不均衡 `(2,3,2,1)`） | `31.3*` | `21.2` | `21.7` | `18455.4*` | `17.9` | `23158.5*` | `86.76*` | `1.17` | 命中冷 `gear=3` JIT 尖峰（`TTFT max = 18620.5 ms`） |
| 8 | **`w4a_p01_p12_k0`**（warm `gear=3` `(2,3,2,1)`） | `20.8` | **`20.8`**（`-0.4 ms` vs `w4a_p01 gear=3`） | `21.1` | `321.9` | `19.1` | `5308.1` | `375.97` | `1.13` | 零 19s 冷编译尖峰（`TTFT avg 416.2 ms`） |

> 注：\* 标记项受冷 `gear=3` JIT 编译尖峰影响（`w4a_p01` BS=8 `TTFT max = 18620.5 ms`、`ITL max = 18455.4 ms`），不可与热态 `gear=2` 直接横向比较。Greedy Parity（`temperature=0.0`）：`BS=4` 仅校验 `text_head` `4/4` 一致，`BS=8` 为 `4/8` 一致。

### 8.3 16-Rank 稳态 Profiling 对比（20-step 中段窗口，`us/step`）

- **`BS=4` 关键改善**：部分填充 rank 的 `MqsmlaKernel` 从 **`3,600–4,061 us` → `725–755 us`**（C1 L20-27 **`334–347 us` → `17.9–21.0 us`**，约 **`18×`** 加速）；满载 rank `DispatchV3` 从 **`3,979 us` → `1,080 us`**（**`-2.90 ms`**），空闲 rank `DispatchV3` 从 **`5,527 us` → `2,986–3,104 us`**；`npu_steady` 从 **`19,785–20,021 us` → `17,840–18,163 us`**（**`-2.0 ms/step`**）。
- **`BS=8`（`gear=3`）关键改善**：全部 4 个 rank（含 3 个部分填充 rank 及全部尾步）`MqsmlaKernel` 稳定在 **`743–798 us`**（`all_max <= 1,288 us` vs Wave 3A 尾步 `4,189 us`）；`p12_k0` 进一步削减 `gmm` 约 **`160 us`**、`npu_steady` 约 **`130–150 us`**（`21.12 → 20.99 ms`）。

| Run / Rank | Gear (`GMM M`) | `npu_steady` (`us`) | `MqsmlaKernel` (`us`) | `mq_all_max` (`us`) | `GroupedMatmul` (`us`) | `DispatchV3` (`us`) | `CombineV3` (`us`) | C1 Layers L20-27 (`us`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Wave 3A `b15_k8/bs4` dp1/dp2 (PARTIAL)** | 2 (`768`) | `19,785–19,984` | **`3,600–4,061`** | **`4,061`** | `5,418–5,597` | `1,342–1,595` | `1,164–1,242` | **`334–347`** |
| **Wave 3A `b15_k8/bs4` dp0 (idle) / dp3 (full)** | 2 (`768`) | `19,841–20,021` | `240 / 716` | `757` | `5,327 / 5,570` | **`5,527 / 3,979`** | `1,544 / 1,287` | `7.8 / 18.5` |
| **`w4a_p01/bs4` dp0 (2 real)** | 2 (`768`) | **`17,883`** | **`748`** | `1,230` | `5,731` | **`1,080`** | `1,524` | **`18.1–21.2`** |
| **`w4a_p01/bs4` dp1/dp3 (1+1 PARTIAL)** | 2 (`768`) | **`17,840–17,908`** | **`725–747`** | `1,096` | `5,944–6,043` | **`1,214–1,287`** | `1,228–1,275` | **`17.9–21.0`** |
| **`w4a_p01/bs4` dp2 (0 real, idle)** | 2 (`768`) | `18,157` | `240` | `244` | `5,878` | **`3,104`** | `1,455` | `7.5–8.2` |
| **`w4a_p01_p12_k0/bs4` dp0 (idle)** | 2 (`768`) | `18,163` | `239` | `245` | `5,742` | **`2,986`** | `1,647` | `7.5–8.2` |
| **`w4a_p01_p12_k0/bs4` dp1/dp2/dp3** | 2 (`768`) | **`17,910–17,976`** | **`732–755`** | `1,288` | `5,907–6,043` | **`1,078–1,310`** | `1,294–1,409` | **`18–21`** |
| **`w4a_p01/bs8` dp0..3 (`2,3,2,1`)** | 3 (`1152`) | `21,011–21,250` | **`743–798`** | `1,263` | `7,957–8,169` | `1,121–1,483` | `1,565–1,718` | **`18.6–20.8`** |
| **`w4a_p01_p12_k0/bs8` dp0..3 (`2,3,2,1`)** | 3 (`1152`) | **`20,945–21,008`** | **`748–787`** | `1,223` | `7,757–8,122` | `1,061–1,589` | `1,442–1,799` | **`18.6–20.8`** |

### 8.4 流级重叠与容器算子 ABI 关键发现（Wave 4A Profiling & NPU 0 Probe）

> [!NOTE]
> 以下为本轮新增的**流级并发归因**与**容器底层 ABI 实测事实**，直接决定了 Wave 4B / Wave 5 的优化优先级边界：

- **流级并发归因（Stream-Level Overlap）**：
  - Stream 193 Shared Expert `SwigluGroupQuant(32, 4608)`（`3.72 ms`）已与 Stream 196 `GMM1`（`3.79 ms`）并行重叠，不是孤立串行瓶颈。
  - 主流 MoE `SwigluGroupQuant(768, 4608)` 仅占 `169.5 us/step`（`6.06 us/call`）。
- **容器 NPU 0 ABI 探测（`torch_npu 2.13.0.post1+dev20261216`）**：
  - **`npu_grouped_matmul_swiglu_quant_v2`**：拒绝 W4A8 MXFP4（报错 `ERR01003`，`x_dtype` 不接受 `Float8_e4m3fn`）→ **延后至 Wave 4B**。
  - **`npu_rms_norm_dynamic_mx_quant`**：逐位一致（`q_max_diff=0.0, s_eq=True`），耗时 **`37.3 → 16.6 us`**，仅适用于单消费者路径。

### 8.5 Wave 4A 独立验收签核（Codex Verifier: `CONDITIONAL_PASS`）

完整签收意见见 [06_verifier_signoff.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave4_handoff/06_verifier_signoff.md)（独立验证线程 `01a2a187-ed08-7d60-8712-5ca47df9b912`，`gpt-6.3-astra`，`effort=high`）。

- **最终裁决**：**`CONDITIONAL_PASS`** — 允许默认关闭合入、批准受控灰度启用，**暂不批准全量默认开启**。
- **审计边界说明**：Verifier 因本地只读沙箱启动失败及远端读取审批限制，未能直接核阅 Frozen Spec 原文、七文件 diff 与原始 profiling 文件，本次结论基于所提交变更说明与实验记录的逻辑审查及数值复核。
- **MC2 Mask 机制确认**：上游 `platform.py:714-717` 已写入 `mc2_mask[:num_actual_tokens] = True; mc2_mask[num_actual_tokens:] = False` 并调用失效接口；`MC2_ACTIVE=""` 保持上游行为，**仅当显式开启 `VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE=0` 时必须配套 `VLLM_ASCEND_A5_MC2_PARTIAL_TARGET=1`** 防止覆盖 partial mask。
- **逐项发布裁决**：`P0-1` **`ENABLE_CONDITIONAL`**、`P1-2` **`ENABLE_CONDITIONAL`**（限定 `MC2_ACTIVE=0` 且严格前缀成立）、`P0-2/P0-3/P0-4a/P0-4b/P1-1` **`KEEP_OFF`**、Wave 4B 其余事项 **`DEFER_4B`**。
- **解除默认 OFF 的待闭环条件**：
  1. 固定路由、同 `gear`、充分预热下的 `BS=8` 重复 A/A 与 A/B，比对完整 token IDs、首次分叉位置与 logits（当前仅验证 BS=4 `text_head` `4/4`、BS=8 `4/8`）及均衡 DP4 `gear=2` A/B。
  2. 补测 PyTorch fallback 分支、`_A5_IDLE_DP_ZERO_ATTN=0` 时 dummy `num_nodes` 归零与 `attn_scale` 二值语义、以及上游原地重写同一 buffer 后 P1-2 缓存键不变与前缀校验失败回退。

---

## 九、Wave 4B / Wave 5 优化路线图

```mermaid
flowchart LR
    W3A["Wave 3A Clean (bbe9c21)\nb15_k8: 13.162 / 13.021 ms\nb10_k6 A3 TPOT: -6.11% / -4.71%"] --> W4A["Wave 4A (CONDITIONAL_PASS)\nP0-1 (7644c18) + P1-2 (a1d7bcd)\nBS=4 ITL p50: 20.5 -> 18.0 ms (-12.2%)\nBS=8 gear=3 Mqsmla: <=1,288 us"]
    W4A --> W4B["Wave 4B｜闭环验收与融合探索\nBS=8 full token/logits + 均衡 gear=2 A/B\nnpu_rms_norm_dynamic_mx_quant 单消费者\nW4A8 MXFP4 SwigluQuant 路径适配"]
    W4B --> W5["Wave 5｜DP 均衡与关键路径攻坚\n消除负载不均 / gear 升档\n~5.7–6.0 ms GMM 与 Dispatch 等待裁剪\n完整 61 层端到端验证"]
```

> 说明：原 Wave 3 工程优化（`F1/F2/A2/A1.1/B3`）与 Wave 4A 关键修复（`P0-1` 部分填充有效掩码融合、`P1-2` 前缀打包 MC2 partial mask 保护）均已完成合入。后续优先级按 Verifier 签核意见调整如下：

1. **Wave 4B（第一优先级：精度与受控启用闭环 + 算子适配）**：
   - 在固定路由、同 `gear`、充分预热条件下完成 `BS=8` 完整 token IDs / 首次分叉 / logits 对比及均衡 DP4 `gear=2` A/B，补齐 PyTorch fallback、`_A5_IDLE_DP_ZERO_ATTN=0` dummy 及 P1-2 原地重写 buffer / 前缀失败回退测试，为双开关转默认开启提供依据。
   - 评估单消费者路径接入 `npu_rms_norm_dynamic_mx_quant`（bit-exact，`37.3 -> 16.6 us`）。
   - 跟进 `npu_grouped_matmul_swiglu_quant_v2` 不支持 W4A8 MXFP4（`ERR01003`）的替代方案或底层升级。
2. **Wave 5（关键路径性能攻坚与满血模型迁移）**：
   - 解决 DP4 负载不均（如 `(2,3,2,1)` 触发 `gear=3` 升档）问题。
   - 围绕约 `5.7–6.0 ms`（`BS=4`）的 `GroupedMatmul` 与 `DispatchV3` 等待开展关键路径裁剪（含异构 DP Token Padding / 动态 GroupedMatmul / 空专家跳过）。
   - 执行完整 61 层端到端业务验证（AL / TPOT / E2EL / 输出一致性 / 多轮方差）。

---

## 十、可一键复现的冻结启动环境变量模板（Wave 3A Clean 默认配方 & Wave 4A 灰度开关）

> 以下为 **Wave 3A Clean Production Recipe** 冻结配置（对应 `dp4_wave3a_clean`），已在 `Ascend950DT_9582` 前 4 张健康卡（`0,1,2,3`）上通过 `32/32` 请求验证。Wave 4A 新增开关在源码中默认 `0`，仅在受控灰度测试时显式开启。

```bash
# 1. 设备与并行拓扑（严格避开 Alarm 状态 NPU 4；底层硬限制 TP=1）
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export TOPOLOGY=dp4                     # TP=1 / DP4 / EP4

# 2. Phase 1: 算子赛马优选
export VLLM_ASCEND_A5_OP_RACE=b
export OP_RACE=b

# 3. Phase 2: 绑核 / 多流重叠 / 异步调度 / 消除 335.5 MB 冗余 TensorMove
export ENABLE_CPU_BINDING=true
export MULTISTREAM_OVERLAP=true
export ASYNC_SCHEDULING=1               # 启动参数同时传入 --async-scheduling
export VLLM_ASCEND_A5_FIX_MTP_COPY=1

# 4. Phase 3: 空闲 DP 卡 dummy run 零长度注意力短路
export VLLM_ASCEND_A5_IDLE_DP_ZERO_ATTN=1

# 5. Phase 3B: MqsmlaKernel 尾列 4 步循环回绕（沿用 V2，默认关闭 V3）
export VLLM_ASCEND_A5_MQSMLA_WRAP=1
export VLLM_ASCEND_MQSMLA_WRAP_V3=0     # A5-1 V3 在 cmp≈16 慢 +35.9 us，保持关闭

# 6. Wave 2A: A1 双流重叠 + A4 代数拆分 TopK+LSE + A5-2 静态 SMLA Metadata 永久缓存
export VLLM_ASCEND_A5_TREE_DSA_OVERLAP=1
export VLLM_ASCEND_TREE_TOPK_LSE_V2=1
export VLLM_ASCEND_STATIC_SMLA_META=1

# 7. Wave 3A Clean: 5 项冻结开关（F1 + F2 + A2 + A1.1 + B3）
export VLLM_ASCEND_A5_TREE_SKIP_LINEAR_METADATA=1   # F1
export VLLM_ASCEND_A5_TREE_REPLAY_FASTPATH=1        # F2
export VLLM_ASCEND_A5_TREE_REUSE_SCRATCH_SLOTS=1    # A2
export VLLM_ASCEND_A5_TREE_LSE_NORM_FUSE=1          # A1.1
export VLLM_ASCEND_A5_TREE_POST_REJECT_FUSE=1       # B3

# 8. Wave 4A: P0-1 / P1-2（源码默认 0，CONDITIONAL_PASS，仅受控灰度时显式开启）
# export VLLM_ASCEND_A5_TREE_VALID_MASK=1           # P0-1 (7644c18): 消除 BS=4/8 部分填充 Mqsmla 劣化
# export VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE=0        # 仅在需要显式置 0 测试 MC2 掩码时启用
# export VLLM_ASCEND_A5_MC2_PARTIAL_TARGET=1        # P1-2 (a1d7bcd): 配套 MC2_ACTIVE=0 防覆盖 platform.py:714-717

# 9. Wave 3 门禁拒绝 / 实验性开关（保持默认关闭或未覆盖）
# unset VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE           # 默认不覆盖，沿用上游 platform.py:714-717 行为
export VLLM_ASCEND_A5_MQSMLA_TAIL_ZERO=0            # B2-TailZero: KEEP_OFF（全链路 827→910μs）
export VLLM_ASCEND_A5_TREE_MARKOV_FUSE=0            # A1.2: EXPERIMENTAL（1-ULP 差异）

# 10. 关键运行/评测参数参考
# - 模式：FULL_DECODE_ONLY（Wave 1-3A: BS=1, MAX_NUM_SEQS=2；Wave 4A: BS=1/4/8, MAX_NUM_SEQS=8）
# - --speculative-config '{"method":"dspark","num_speculative_tokens":7}'
# - 推荐树规格：b10_k6（BS=1 双数据集 A3 TPOT 折算收益最佳：-6.11% / -4.71%）
# - --additional-config '{"enable_cpu_binding":true,"multistream_overlap_shared_expert":true,"combine_quant_mode":4,"tree_spec_config":{"enabled":true,"budget":10,"topk":6}}'
# - 切换档位：b0 (禁用树或 budget=0), b8_k4 (budget=8,topk=4), b10_k6 (budget=10,topk=6, 推荐甜点), b15_k8 (budget=15,topk=8)
```

---

## 十一、关联本地文档索引

- Wave 4A 四卡验收与 Profiling 证据：[05_wave4a_acceptance_evidence.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave4_handoff/05_wave4a_acceptance_evidence.md)
- Wave 4A 独立验证签核意见：[06_verifier_signoff.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave4_handoff/06_verifier_signoff.md)
- Wave 3 四卡证据包：[05_wave3_evidence_bundle.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave3_handoff/05_wave3_evidence_bundle.md)
- Wave 3 独立验收签收意见：[06_wave3_acceptance_verdict.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave3_handoff/06_wave3_acceptance_verdict.md)
- 配套文档（算子改动清单与完整前向流程）：[dsv41_a5_tree_ops_and_forward_flow.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/docs/dsv41_a5_tree_ops_and_forward_flow.md)
- Wave 2 独立验收签收意见：[05_acceptance_verdict.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave2_handoff/05_acceptance_verdict.md)
- 远端 Wave 2A 原始汇总 JSON：`/home/t00886357/dsv41_tree/aisbench_eval/results/dp4_wave2a_v2/wave2a_v2_summary.json`
- Phase 3B Profiling 摘要：[00_mindie_profiling_digest.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave2_handoff/00_mindie_profiling_digest.md)
- Wave 2 主执行计划：[03_wave2_master_plan.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave2_handoff/03_wave2_master_plan.md)
- A3 满血接收长度基线：[dsv41_a3_tree_acceptance_length.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/docs/dsv41_a3_tree_acceptance_length.md)
- A1 补丁说明：[04_fw_a1_patch.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave2_handoff/04_fw_a1_patch.md)
- A4 算子设计说明：[04_op_a_a4.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave2_handoff/04_op_a_a4.md)
- A5 / B1 算子与门禁说明：[04_op_b_a5_b1.md](file:///d:/Gemini-WorkSpace/DSV4.1树投机A5/wave2_handoff/04_op_b_a5_b1.md)
