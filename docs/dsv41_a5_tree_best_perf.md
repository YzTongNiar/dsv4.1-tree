# DeepSeek-V4.1 Ascend A5 树投机当前最优性能数据

- **更新日期**：2026-12-23
- **当前唯一最优代码版本**：`YzTongNiar/vllm-ascend`，分支 `dsv41_tree_a5`，HEAD **`a1d7bcd`**
  - 包含全部已合入优化：Wave 1–3A 基座（`bbe9c21`）+ Wave 4A P0-1（`7644c18`）+ Wave 4A P1-2（`a1d7bcd`）
  - 配套上游补丁：`patches/vllm_a5_idle_dp_zero_attn.patch`（`IDLE_DP_ZERO_ATTN` 12 行钩子）
- **验证硬件与拓扑**：Ascend 950DT（`Ascend950DT_9582`，96 GB HBM，实测主频 `1650.0 MHz`），前 4 张健康卡（`NPU 0,1,2,3`），**`TP=1 / DP4 / EP4`**
- **评测模型与工具**：`DeepSeek-V4.1-Flash-1214-L28`（减层权重），`num_speculative_tokens=7`，`FULL_DECODE_ONLY`，`ais_bench`（全部 0 failures）

> **口径说明**：
> - **L28 4 卡实测（Measured）**：全部 `step_ms` / `ITL` / `TPOT` / `E2EL` / `Throughput` / `L28 AL` 均来自 L28 4 卡实机 `ais_bench` 计时日志。
> - **A3 折算 TPOT（Projected）**：`A3_TPOT = L28_step_ms / A3_AL`（基于 A3 满血权重接收长度的跨环境折算，不等同于满血权重实机实测 TPOT）。
> - **单版本数据覆盖说明**：所有优化均已在单一版本 `a1d7bcd` 内合入；BS=1 四档位双数据集数据测自同基座 `bbe9c21`（`a1d7bcd` 已实测 BS=1 零回退：`13.1 ms` vs `13.2 ms`），BS=8 均衡 `gear=2` 与非均衡 `gear=3` 均如实单列以便区分 DP4 路由影响。

---

## 一、核心结论一览

| 并发场景 | 推荐档位 | 核心实测性能（L28 4 卡） | 相对链式基线 `b0` 表现 |
|---|---|---|---|
| **BS=1** | **`b10_k6` (`W=11`)** *(甜点)* | 古文 `12.432 ms/step`；GSM8K `12.316 ms/step` | `R_step = 1.0917× / 1.1043×`；A3 折算 TPOT **`-6.11% / -4.71%`** |
| **BS=1** | **`b15_k8` (`W=16`)** *(主力)* | 古文 `13.162 ms/step`；GSM8K `13.021 ms/step` | `R_step = 1.1558× / 1.1675×`；A3 折算 TPOT **`-5.57% / -3.82%`** |
| **BS=4** | **`b15_k8` (`w4a_p01_p12_k0`)** | ITL p50 **`18.0 ms`**；TPOT p50 **`15.3 ms`**；E2EL p50 **`4225.2 ms`**；**`228.44 tok/s`** | **L28 实测 TPOT（`15.3` vs `15.4 ms`）与 E2EL（`4225.2` vs `4275.0 ms`）反超 `b0`** |
| **BS=8** | **`b15_k8` (均衡 `gear=2`)** | ITL p50 **`17.9 ms`**；TPOT p50 **`15.7 ms`**；E2EL p50 **`4391.4 ms`**；**`408.60 tok/s`** | **ITL 持平（`0.994×`），L28 实测 TPOT 净降 `-9.8%`**（`15.7` vs `17.4 ms`） |

---

## 二、BS=1 最优性能（双数据集：`MAX_NUM_SEQS=2`，`N=4`）

| 档位（验证宽度 `W`） | 古文 `step_ms` *(实测)* | 古文 `ITL p50` | 古文 `R_step` | 古文 `A3_AL` / 折算 TPOT *(Projected)* | GSM8K `step_ms` *(实测)* | GSM8K `ITL p50` | GSM8K `R_step` | GSM8K `A3_AL` / 折算 TPOT *(Projected)* |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `b0` (`W=8`, 链式基线) | `11.388 ms` | `11.20 ms` | `1.0000×` | `4.627` / `2.461 ms`（基线） | `11.153 ms` | `11.10 ms` | `1.0000×` | `4.677` / `2.385 ms`（基线） |
| `b8_k4` (`W=9`) | `12.046 ms` | `12.00 ms` | `1.0578×` | 净胜仅需 `+5.78%` AL | `11.936 ms` | `11.90 ms` | `1.0702×` | 净胜仅需 `+7.02%` AL |
| **`b10_k6` (`W=11`, BS=1 甜点)** | **`12.432 ms`** | **`12.40 ms`** | **`1.0917×`** | **`2.311 ms`（`-6.11%`）** | **`12.316 ms`** | **`12.30 ms`** | **`1.1043×`** | **`2.272 ms`（`-4.71%`）** |
| **`b15_k8` (`W=16`, 主力档)** | **`13.162 ms`** | **`13.10 ms`** | **`1.1558×`** | `5.663` / **`2.324 ms`（`-5.57%`）** | **`13.021 ms`** | **`13.00 ms`** | **`1.1675×`** | `5.677` / **`2.294 ms`（`-3.82%`）** |

> `step_ms = (E2EL_avg - TTFT_avg) / (Drafts / Success)`；`b15_k8` 双数据集 `R_step`（`1.1558× / 1.1675×`）均显著低于 A3 盈亏平衡线（`1.2239× / 1.2138×`）。

---

## 三、多并发 BS=1 / 4 / 8 最优性能（`MAX_NUM_SEQS=8`，古文 `dsv41_prose_perf`，L28 实测）

| 全局 BS | 配置 / 档位 | DP4 负载与 Gear | ITL avg (`ms`) | ITL p50 (`ms`) | ITL p90 (`ms`) | ITL max (`ms`) | TPOT p50 (`ms`) | E2EL p50 (`ms`) | 吞吐 (`tok/s`) | L28 AL | 说明 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | `b0`（链式） | `(0,0,1,0)` gear=1 | `11.0` | `11.1` | `11.3` | `14.4` | `10.0` | `2718.1` | — | `1.085` | 基线 |
| **1** | **`b15_k8` (`w4a_p01`)** | `(0,0,1,0)` gear=1 | **`13.0`** | **`13.1`** | `13.4` | **`18.8`** | `12.4` | `3336.9` | `77.15` | `1.06` | `a1d7bcd` 零回退 |
| **1** | **`b15_k8` (`w4a_p01_p12_k0`)** | `(0,0,1,0)` gear=1 | `13.1` | `13.2` | `13.4` | `18.9` | `12.4` | `3318.8` | **`78.27`** | `1.08` | `MC2_ACTIVE=0` 零回退 |
| **4** | `b0`（链式） | 不均衡 gear=2 | `16.0` | `16.0` | `16.2` | `184.2` | `15.4` | `4275.0` | — | `1.034` | 基线 |
| **4** | **`b15_k8` (`w4a_p01`)** | `(2,1,0,1)` gear=2 | **`17.7`** | **`18.0`** | `18.4` | `274.5` | `16.2` | `4520.7` | `215.43` | `1.11` | P0-1 消除 `+3 ms` 异常 |
| **4** | **`b15_k8` (`w4a_p01_p12_k0`)** | `(0,1,2,1)` gear=2 | `17.9` | **`18.0`** | **`18.3`** | `267.0` | **`15.3`** | **`4225.2`** | **`228.44`** | `1.19` | **TPOT/E2EL 反超 `b0`** |
| **8** | `b0`（链式） | `(3,2,2,1)` gear=3 | `27.4*` | `18.0` | `18.4` | `18892.6*` | `17.4` | — | — | `1.047` | 含首次冷 JIT 尖峰 |
| **8** | **`b15_k8`（均衡 gear=2）** | **`(2,2,2,2)` gear=2** | **`18.1`** | **`17.9`** | `19.7` | `224.8` | **`15.7`** | **`4391.4`** | **`408.60`** | `1.157` | **`R_p50=0.994×`，TPOT `-9.8%`** |
| **8** | `b15_k8` (`w4a_p01_p12_k0`, gear=3 热态) | `(2,3,2,1)` gear=3 | `20.8` | `20.8` | `21.1` | `321.9` | `19.1` | `5308.1` | `375.97` | `1.13` | 零 19s 冷尖刺（`TTFT=416.2 ms`） |

> 注：`*` 表示首次命中新 gear 触发冷 JIT 编译；均衡路由 `(2,2,2,2)` 保持 `gear=2`（`M=768`），非均衡 `(2,3,2,1)` 会升档至 `gear=3`（`M=1152`）。

---

## 四、当前最优版本 NPU 稳态算子画像（`b15_k8`，4 卡 `20-step` / `5-step` 稳态窗）

- **BS=4（`w4a_p01_p12_k0`，`gear=2`, `M=768`）**：
  - `npu_steady`：`17.91–18.16 ms/step`
  - `MqsmlaKernel`（31 calls）：空闲 rank `239 us`；真实/半填充 rank **`732–755 us`**（L20–27 C1 层 `18–21 us`，全过程 `all_max <= 1,288 us`）
  - `GroupedMatmul`：`5.74–6.04 ms`；`DispatchV3`：`1.08–1.31 ms`（活跃 rank）/ `2.99 ms`（空闲 rank）；`CombineV3`：`1.29–1.65 ms`
- **BS=8（均衡 `gear=2`, `M=768`，Stream 196 主路 `15.36 ms`）**：
  - `GroupedMatmul`：`6.08 ms`（GMM1 `3.79` + GMM2 `2.10` + Draft `0.19`）
  - Dense / Quant / Norm：`QuantBMMV3 1.13` + `TBMM 0.58` + `HcPre 0.72` + `DynamicMxQuant 1.10` + `RMSNorm 0.32–0.78` + `InplacePartialRotaryMul 0.37` + `Router 0.33`
  - EP4 通信：`DispatchV3 1.00–1.60 ms` + `CombineV3 1.33 ms`
  - `MqsmlaKernel`：`0.69–0.75 ms`；Tree-Build（Stream 263）：`1.05 ms`；3 层 Draft（Stream 270）：`0.94 ms`
  - *(Stream 193 Shared Expert `SwigluGroupQuant(32, 4608)` `3.72 ms` 与 Stream 196 `GMM1` 并行重叠，不在串行关键路径上。)*

---

## 五、最优配置启动配方（`YzTongNiar/vllm-ascend@a1d7bcd`）

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export MODE=tree TOPOLOGY=dp4
export BUDGET=15 TOPK=8              # BS=1 甜点可改为 BUDGET=10 TOPK=6
export MAX_NUM_SEQS=8                # 单并发测速可用 2，多并发用 8
export ENABLE_CPU_BINDING=true
export MULTISTREAM_OVERLAP=true
export ASYNC_SCHEDULING=1

# Wave 1–3A 已冻结基座开关
export VLLM_ASCEND_A5_OP_RACE=b
export VLLM_ASCEND_A5_FIX_MTP_COPY=1
export VLLM_ASCEND_A5_IDLE_DP_ZERO_ATTN=1
export VLLM_ASCEND_A5_MQSMLA_WRAP=1
export VLLM_ASCEND_A5_MQSMLA_TAIL_ZERO=0
export VLLM_ASCEND_A5_TREE_DSA_OVERLAP=1
export VLLM_ASCEND_TREE_TOPK_LSE_V2=1
export VLLM_ASCEND_STATIC_SMLA_META=1
export VLLM_ASCEND_MQSMLA_WRAP_V3=0
export VLLM_ASCEND_A5_TREE_SKIP_LINEAR_METADATA=1
export VLLM_ASCEND_A5_TREE_REPLAY_FASTPATH=1
export VLLM_ASCEND_A5_TREE_REUSE_SCRATCH_SLOTS=1
export VLLM_ASCEND_A5_TREE_LSE_NORM_FUSE=1
export VLLM_ASCEND_A5_TREE_POST_REJECT_FUSE=1
export VLLM_ASCEND_A5_TREE_MARKOV_FUSE=0

# Wave 4A 受控启用开关（源码默认 0，多并发/部分填充场景建议开启）
export VLLM_ASCEND_A5_TREE_VALID_MASK=1       # P0-1 (7644c18)：消除半填充/尾步 MqsmlaKernel 暴涨
export VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE=0    # 配合 P1-2 使用；不开启时留空
export VLLM_ASCEND_A5_MC2_PARTIAL_TARGET=1    # P1-2 (a1d7bcd)：保护部分填充 MC2 mask
```

---

## 六、关联详版文档

- 全阶段优化点与实验演进明细：[dsv41_a5_tree_opt_summary.md](./dsv41_a5_tree_opt_summary.md)
- 算子分类清单与前向流程图：[dsv41_a5_tree_ops_and_forward_flow.md](./dsv41_a5_tree_ops_and_forward_flow.md)
