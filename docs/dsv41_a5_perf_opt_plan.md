# DSV4.1 Tree Speculative Decoding — Ascend A5 PR 端到端性能优化计划

> **Baseline Commit**: `fa2d9c39e19305cc84f6f5a861748838e1df755d` (Branch: `dsv41_tree_a5`, pushed to `https://github.com/YzTongNiar/vllm-ascend`)
> **Hardware**: Ascend A5 PR (`Ascend950PR_958d`), remote container `141.61.41.212 / dsv41_tree_tyz`, healthy subsets: 4-card `0,1,3,5` (`TP1/DP4/EP4`, L28) & 2-card `5,6` (`TP1/DP2/EP2`, L15), single-card profiling on `NPU 5`
> **Paradigm Reference**: `D:\gemini-workspace\工作范式\README.md` + `mindie-optimize` + `mindie-sim` (`S0 structural_probe` + `formula-score` screening) + `mindie-agent exp` (`campaign=dsv41-a5-tree-opt`)

---

## 1. P0 问题定型与冻结基线（Frozen Baseline `fa2d9c3`）

- **任务类型**: **Type B + Type C**（自定义 Ascend A5 PR 树投机核 + FULL Graph / 调度框架端到端联合调优）
- **冻结基线实测数据（L28 4-card `0,1,3,5` DP4/EP4，36/36 lockstep pre-captured FULL graphs，`fallback=0`）**:

| 场景 (L28 DP4/EP4) | Chain-7 (`W=8`) | Tree `B15/K8` (`W=16`) | Tree `B10/K6` (`W=11`) | Tree `B8/K4` (`W=9`) | `B15/K8` 相对 Chain-7 |
|---|---:|---:|---:|---:|---:|
| **BS1 prose** (`est_step_ms`) | 36.984 ms | 47.194 ms | 41.264 ms | 38.618 ms | **1.276x (+10.21 ms)** |
| **BS1 gsm** (`est_step_ms`) | 39.733 ms | 50.254 ms | 45.726 ms | 42.157 ms | **1.265x (+10.52 ms)** |
| **BS12 prose** (`3/r`) | 53.218 ms | 56.005 ms | — | — | **1.052x (+2.79 ms)** |
| **BS48 prose** (`12/r`) | 51.638 ms | 69.423 ms | 64.233 ms | 58.536 ms | **1.344x (+17.79 ms)** |
| **BS48 gsm** (`12/r`) | 65.053 ms | 82.108 ms | 74.823 ms | 70.605 ms | **1.262x (+17.06 ms)** |

- **L15 2-card (`5,6` DP2/EP2) 快速迭代代理基线**:
  - `BS1 prose`: Chain-7 `25.700 ms` | `B15/K8` `33.039 ms` (`1.286x`, `+7.34 ms`) | `B10/K6` `29.670 ms` (`1.155x`) | `B8/K4` `27.818 ms` (`1.082x`)
  - `BS24 prose (12/r)`: Chain-7 `37.132 ms` | `B15/K8` `44.143 ms` (`1.189x`, `+7.01 ms`) | `B10/K6` `39.541 ms` (`1.065x`) | `B8/K4` `37.412 ms` (`1.008x`)
  - `BS24 gsm (12/r)`: Chain-7 `46.191 ms` | `B15/K8` `57.289 ms` (`1.240x`, `+11.10 ms`) | `B10/K6` `50.965 ms` (`1.103x`) | `B8/K4` `47.872 ms` (`1.036x`)

---

## 2. MindIE-Sim S0 Roofline + 真机 A5 算子微剖析归因

### 2.1 MindIE-Sim S0（`Ascend950PR_9579`, `deepseek-v4.1-flash` 40L, `DP4/EP4`, `BS1`）

| Config | S0 `span_ms` | 相对 `p7` | `hbm_shared` | `vector_alu` | `hccl` | `host_dispatch` | `cube` | 证据级别 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bs1_p7` (`W=8`) | 46.640 ms | 1.000x | 41.13 ms (88.2%) | 2.02 ms | 1.73 ms | 0.99 ms | 0.77 ms | S0 (`structural_probe`) |
| `bs1_p8` (`W=9`) | 49.052 ms | **1.052x** | 43.49 ms (88.7%) | 2.04 ms | 1.77 ms | 0.98 ms | 0.77 ms | S0 (`structural_probe`) |
| `bs1_p10` (`W=11`) | 54.359 ms | **1.166x** | 48.68 ms (89.6%) | 2.03 ms | 1.86 ms | 1.01 ms | 0.78 ms | S0 (`structural_probe`) |
| `bs1_p15` (`W=16`) | 63.118 ms | **1.353x** | 57.15 ms (90.6%) | 2.07 ms | 2.07 ms | 1.03 ms | 0.79 ms | S0 (`structural_probe`) |

> [!IMPORTANT]
> **S0 物理洞察**：A5 PR 上 BS1 的斜率 (`p7 -> p8/p10/p15`: `1.052x / 1.166x / 1.353x`) 与实测 L28 (`1.044x / 1.116x / 1.276x`) 高度同向，核心物理下界是 **HBM 带宽（88%–91%，主要受 MoE 随 token 数激活的唯一专家数驱动）**。而树投机额外引入的 **树算子冗余启动 + 重复元数据/BlockTable/Sink 转换 + 9-kernel Joint Top-K + 惰性 Post/Query Graph + Draft 元数据重建 + 20+ 次 per-step D2D 拷贝** 构成了 **3–8 ms 可直接消除的软件与算子开销**！

### 2.2 真机 Ascend 950PR_958d 算子微剖析（NPU 5，实测微秒 `results/a5_op_microprofile.json`）

| 算子 / 路径 | BS1 `W=8` | BS1 `W=16` | BS12 `W=8` | BS12 `W=16` | 每步调用次 (L28/L40) | **总计开销 (L28 / L40)** | 核心优化机会 |
|---|---:|---:|---:|---:|---:|---:|---|
| **`merge_a5_tree_indexer_topk`** | **462.8 us** | **426.7 us** | **432.9 us** | **433.8 us** | 4–8 (长上下文) | **1.7–3.5 ms** | **P0 头号热点**：9+ kernel (`6144`小block反量化 + `1536`小block gather + bmm + cat + 520元素全量topk) → 单核 UB 融合打分 + 增量 Top-512 合并，目标 **< 80 us (5x+)** |
| **`build_a5_verify_block_table`** | **29.3 us** | **25.2 us** | **20.7 us** | **20.6 us** | **28 / 40** (每层!) | **0.6–1.2 ms** | 跨同组 SWA/Long 层 `shared` 缓存复用，消除 90%+ 冗余拷贝 |
| **`build_a5_scratch_write_slots`** | **23.4 us** | **22.2 us** | **24.3 us** | **22.4 us** | **32 / 46** (每层!) | **0.7–1.1 ms** | SWA 跳过未用的 `coords_2d`；跨层共享 `lane_offset + local_u` 偏移并批处理/轻量算子 |
| **`attn_sink.detach().float().contiguous()`** | ~15–20 us | ~15–20 us | ~15–20 us | ~15–20 us | **28 / 40** (每层!) | **0.4–0.8 ms** | 在 module 上预缓存 `_a5_sinks_fp32`，彻底清零 |
| **`qli/qsli_metadata` 重建** | ~30–50 us | ~30–50 us | ~30–50 us | ~30–50 us | 4–8 (长上下文) | **0.2–0.4 ms** | 按 `(cu_q, seqused_k, ratio, is_cand_src)` 跨层缓存复用 |
| **`commit_packed_scratch_rows_direct`** | 19.6 us | 18.1 us | **100.2 us** | **100.1 us** | 1 (PostGraph) | **0.10 ms** | 合并 `build_accepted_index_slots` + 宽向量拷贝/共享描述符，与 `fold_indexer_cache` 联动 |
| **`build_ancestors`** | 45.9 us | 44.3 us | **73.0 us** | **74.9 us** | 1 | **0.07 ms** | 向量化 + 消除多余同步/视图 |
| **Framework/Graph/Draft 开销** | — | — | — | — | 每步 | **~2.0–4.5 ms** | `precapture_a5` 预捕获 `TreePostGraph`/`TreeQueryGraph`；`set_tree_chain_layout` 去 4x `.clone()`；`_stage_target`/Post/Query 融合拷贝；修复 `speculator.py:341` `supports_decode_metadata_update`；`TreeBuilder`/`TreeRejectionSampler` 优化 |

---

## 3. 端到端优化目标（KPI & 验收门槛）

1. **正确性零妥协（Hard Gate）**：
   - `cpu_check.py`: **131/131 PASS**
   - 单卡 A5 树算子 + NPUGraph Parity (`test_a5_tree_parity.py` & `qa-verifier` 扩展 Oracle): **`max_abs == 0.0`（确定性索引/Commit/TopK 精确匹配，FP32/BF16 注意力误差 `<= 1e-3`）**
   - 长上下文（`>1100` tokens，触发真实 C1/C2 QLI+QSLI+Joint-TopK+Folded Commit）与贪婪解码输出 **100% 文本/token 一致**
   - 全部优化均受独立特征开关控制（默认可切换 `0/1` 做严格 AB/BA 消融）
2. **单卡算子赛马目标**：
   - `merge_a5_tree_indexer_topk`: `430 us -> <= 90 us`（**>= 4.5x**，通过 `mindie-sim formula-score --hardware Ascend950PR_9579` 检验）
   - Per-step 树元数据/索引/写槽/Commit 总耗时（L28 等效）: `~3.8 ms -> <= 0.8 ms`（**>= 4.5x**）
3. **端到端 AB/BA 目标（相对冻结基线 `fa2d9c3`，L28 DP4/EP4）**：
   - **BS1 `B15/K8` prose**: `47.19 ms -> <= 43.0 ms`（`-9%+`，逼近 S0 HBM 物理下界）；`B8/K4`: `38.62 ms -> <= 36.8 ms`（`R_step <= 1.00x` Chain-7!）
   - **BS48 (`12/r`) `B15/K8` prose**: `69.42 ms -> <= 62.5 ms`（`-10%+`）；`B8/K4`: `58.54 ms -> <= 54.5 ms`（`-7%+`，相对 Chain-7 `R_step <= 1.05x`，配合树接收长度实现显著净 TPOT 收益）
   - **长上下文 (`ctx > 1100`) `B15/K8`**: Joint-TopK 融合 + QLI/QSLI 元数据缓存带来额外 **2.5–3.5 ms/step** 净降幅！

---

## 4. 四路 Codex 并发编排与文件所有权隔离矩阵

全部 4 个 Codex 子 Agent 均运行在各自独立的 `git worktree`（基于 `fa2d9c3`），严格遵守**零文件写冲突**原则；**Gemini 主会话作为唯一远端 NPU 执行器、MindIE-Sim 筛查官与主干集成者**。

| Agent 角色 | Worktree & 分支 | 独占可写文件范围（Strict Ownership） | 核心使命 | 特征开关 |
|---|---|---|---|---|
| **Horse A (`op-race-a`)**<br>算子优化赛马 A | `worktrees\op_race_a`<br>`opt/op-race-a` | `vllm_ascend/ops/triton/spec_decode/tree/a5_joint_topk.py`<br>`vllm_ascend/ops/triton/spec_decode/tree/a5_packed_pages.py`<br>`vllm_ascend/ops/triton/spec_decode/tree/node_commit.py`<br>`vllm_ascend/ops/triton/spec_decode/tree/node_pool.py`<br>`vllm_ascend/ops/triton/fold_indexer_cache.py` | **底层 Triton/A5 树内核极限融合与向量化**：<br>1. 重写 `merge_a5_tree_indexer_topk` 为单核/双核 UB 融合 MXFP4 反量化+点积+增量 Top-512 合并（消灭 6144+1536 小块与 520 全量 topk）<br>2. 融合 `commit_packed_scratch_rows_direct` + `build_accepted_index_slots` + `fold_indexer_cache` 宽向量拷贝<br>3. 优化 `build_a5_scratch_write_slots`（可选 skip `coords_2d`）、`build_a5_tree_ori_indices`、`build_ancestors` | `VLLM_ASCEND_TREE_A5_OP_A` |
| **Horse B (`op-race-b`)**<br>算子优化赛马 B | `worktrees\op_race_b`<br>`opt/op-race-b` | `vllm_ascend/attention/dsa_v41.py`<br>`vllm_ascend/models/deepseek_v41/indexer.py`<br>`vllm_ascend/models/deepseek_v41/mixed_quant_attention.py`<br>`vllm_ascend/worker/v2/spec_decode/tree/builder.py`<br>`vllm_ascend/worker/v2/spec_decode/tree/scoring.py`<br>`vllm_ascend/worker/v2/spec_decode/tree/rejection_sampler.py`<br>`vllm_ascend/ops/triton/spec_decode/tree/greedy_reject.py`<br>`vllm_ascend/ops/triton/spec_decode/tree/expand.py` | **跨层计算提升 + Attention/Indexer/Draft 热路径重构**：<br>1. `_forward_tree_a5` 跨同组层缓存 `ori_bt`、`flat_slots` 偏移、预缓存 `_a5_sinks_fp32`，消除每层重复构建<br>2. `select_tree_a5` 跨层缓存 `qli_meta`/`qsli_meta`/`cu_q`/`seqused_k`/`idx_bt`，并实现**免反量化/BF16-Q 或轻量融合路径**（与 Horse A 赛马对比 Joint-TopK 延迟与精度！）<br>3. C2 `pool_projected_tree` 与 `TreeBuilder`/`MarkovScorer`/`greedy_tree_reject_triton` 降 launch 与融合 | `VLLM_ASCEND_TREE_A5_OP_B` |
| **Arch Opt (`arch-opt`)**<br>端到端架构与图管线优化 | `worktrees\arch_opt`<br>`opt/arch-opt` | `vllm_ascend/worker/v2/spec_decode/tree/full_graph.py`<br>`vllm_ascend/worker/v2/spec_decode/tree/chain_pack.py`<br>`vllm_ascend/worker/v2/spec_decode/tree/commit.py`<br>`vllm_ascend/worker/v2/spec_decode/tree/speculator.py`<br>`vllm_ascend/worker/v2/aclgraph_utils.py`<br>`vllm_ascend/worker/v2/model_runner.py` | **FULL Graph / 内存Staging / Draft 元数据零拷贝重构**：<br>1. `precapture_a5` 同步预捕获 `TreePostGraph`（+ 可选 `TreeQueryGraph`）实现零运行期捕获抖动<br>2. 消除 `set_tree_chain_layout` 4x `.clone()`，将 `_stage_target` / `TreePostGraph.replay` / `TreeQueryGraph.replay` 20+ 零碎小拷贝批处理/零拷贝化<br>3. 优化 `speculator.py` DSpark/Tree draft 路径（评估并安全启用 in-place decode metadata update 或轻量 metadata 刷新）与 `prepare_engram` 重叠 | `VLLM_ASCEND_TREE_A5_ARCH` |
| **QA Verifier (`qa-verifier`)**<br>独立验证、Oracle、仿真与验收官 | `worktrees\qa_verifier`<br>`opt/qa-verifier` | **仅限** `tests/opt_bench/**`（**严禁修改 `vllm_ascend/**` 任何生产代码！**） | **独立裁判与自动化验证基建**：<br>1. 编写单卡 A5 独立 Oracle + 确定性 AB/BA 算子赛马基准 `tests/opt_bench/a5_op_race_harness.py`（支持 `flag=0` vs `flag=1` 成对交替 AB/BA + MAD 统计 + 精度断言 + JSON 输出）<br>2. 编写 `mindie-sim formula-score` 自动公式评分脚本 `tests/opt_bench/sim_formula_screen.py`（针对 `merge_a5_tree_indexer_topk` / `commit` / `slots` 给出 A5 MFU/MBU roof 判据）<br>3. 编写端到端阶段剖析脚本 `tests/opt_bench/step_stage_breakdown.py` & 对抗式 Diff 审计清单 | N/A (Read-only auditor) |

---

## 5. MindIE-Sim 加速迭代与远端 NPU 闭环协议（`工作范式` §2.2 & §3）

1. **快速筛查（0 卡秒消耗，本地 + 远端 CPU）**：
   - 每个 Codex Agent 提交补丁时，必须在 `tests/opt_bench/` 或其工作区生成结构化 `test_request.json`（含修改摘要、待测目标、对应 `formula.json` 供 `mindie-sim formula-score --hardware Ascend950PR_9579` 打分）。
   - Gemini 先跑 `cpu_check.py` (131/131) + `mindie-sim formula-score` 筛除理论负收益或寄存器/UB 溢出风险方案。
2. **单卡 A5 赛马微测（NPU 5，< 2 分钟/轮）**：
   - Gemini 将各 Agent 的 git diff 安全同步到远端隔离目录，调用 `qa-verifier` 的 `a5_op_race_harness.py` 在真机 `NPU 5` 上执行 **AB/BA 成对评测**（`flag=0` vs `flag=1`）+ **FP32/Exact Oracle 检验**，生成结构化 `test_result.json` 回传给对应 Codex 温线程（保持 50m KV Cache 复用）进行 Wave 2 自我修复与极限压榨。
3. **赛马决胜与联合集成（L15 2-card 冒烟 → L28 4-card 终极验收）**：
   - Horse A vs Horse B 在 **重叠热点（如 Joint-TopK）** 上按实测 AB/BA 微秒数 + `max_abs` 决出胜者；**非重叠正收益优化**（如 Horse A 的 Triton 融合 + Horse B 的跨层提升/Sink/Meta缓存 + Arch Opt 的 Graph/Staging/Draft 架构）由 Gemini 合并成统一候选分支，由 `qa-verifier` 执行独立只读 Diff 审计。
   - **严格遵守“单点收益不连乘”原则**：对最终合体分支执行完整 **L15 (`5,6`) + L28 (`0,1,3,5`) 端到端 AB/BA（Baseline `fa2d9c3` vs Optimized）**，记录进 `mindie-agent exp` 账本，校验 NPU 显存/进程 100% 释放，最终 push 到 `https://github.com/YzTongNiar/vllm-ascend`。
