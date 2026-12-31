# dsv4.1-tree — DeepSeek-V4.1 Ascend A5 树投机工程交付总库

本私有仓库保存 DeepSeek-V4.1 Ascend A5 树投机主线 Rebase（`vllm-ascend@upstream/main`）、**MegaTree V2 + Best-First 合入与多轮协同迭代（2026-12-27）** 以及早期 Stage 1/2 交付报告与基础参考数据。

## 文档索引

### 上库重构调研：PR #29569 深度解析与三 PR 架构对比（2026-12-31）

| 文档 | 说明 |
| --- | --- |
| [**docs/pr29569_dsv41_tree_analysis_and_refactor_report.md**](./docs/pr29569_dsv41_tree_analysis_and_refactor_report.md) | **PR #29569 深度解析、架构对比、调用链审计与上库重构指南**：面向初学者的树投机核心原理解析、30 个改动文件分 6 层逐一教学、PR #23324 / #28517 / #29569 及目标架构共 5 张 Mermaid 类图与时序图、端到端调用链一致性与 P0/P1/P2 缺陷审计，以及对齐 #28517 上库规范的 Phase 1–4 重构路线图 |

### 最新交付：MegaTree V2 + Best-First 合入与 R1–R3 多轮迭代（2026-12-27）

| 文档 | 说明 |
| --- | --- |
| [**docs/dsv41_a5_megatree_operator_changes_table_20261227.md**](./docs/dsv41_a5_megatree_operator_changes_table_20261227.md) | **算子改动总表（4 列：类别 / 算子类型 / 原功能 / 新增功能）**：按 `cannbot-dsl` → `tilelang` → `ascendC` → `triton` 排列，覆盖全部新增、修改与复用算子 |
| [**docs/dsv41_a5_megatree_benchmark_results_20261227.md**](./docs/dsv41_a5_megatree_benchmark_results_20261227.md) | **全量测试与验证结果总览**：8 卡 Before → R1 → R2（`B15/K8` & `B23/K8`）→ R3（含同代码链式对照 `after_r3_b0_k7`、纯净「树 vs 链」收益、公共骨干算子拆分，以及 **总并发 `Total BS=1/4/8/12` 与单卡 `per-DP BS=1/2/4/8`（总 `8/16/32/64`）全量纯净「树 vs 链」净收益与拐点实测**）、Profiling 内核演进、单卡微基准、RedRSI 50ms 热更新与 237 项 NPU Triton / 91 项 CPU 门禁 |
| [**docs/dsv41_a5_megatree_optimizations_20261227.md**](./docs/dsv41_a5_megatree_optimizations_20261227.md) | **核心优化点系统梳理**：明确区分「纯树投机专属优化」与「骨干共用算子优化」，涵盖 R1（MegaTree V2 + Best-First）、R2（A5 `clipped_swiglu_triton` + 64-AIV 融合 Markov TopK-LSE + `M<=64` 解锁 + 图外热路径 + `B23` 规律）、R3（原生共享 `RMSNorm+MXFP8`）与 Round 4+ 路线图 |

### 历史基线交付（2026-12-25）

| 文档 | 说明 |
| --- | --- |
| [DSV41_A5_TREE_FINAL_REPORT_20261225.md](./DSV41_A5_TREE_FINAL_REPORT_20261225.md) | Stage 1 Clean-Room Rebase（0 Attention 分叉、0 `vllm` 补丁）+ Stage 2 RedRSI-Serve / CANNBot-DSL 融合 RSI 交付报告 |
| [docs/dsv41_a5_tree_operator_changes_summary_table.md](./docs/dsv41_a5_tree_operator_changes_summary_table.md) | Stage 1/2 全量算子改动汇总总表（`f21167f` 基线） |
| [docs/dsv41_a5_tree_operator_changes_detail.md](./docs/dsv41_a5_tree_operator_changes_detail.md) | Stage 1/2 算子改动分类详表（`f21167f` 基线） |
| [docs/dsv41_a3_tree_acceptance_length.md](./docs/dsv41_a3_tree_acceptance_length.md) | Atlas A3 满血权重树投机与 DSpark 链式基线接收长度（`AL`）原始参考基线 |

## 对应代码仓库与版本锚点

- **vllm-ascend（最新主力分支，含 MegaTree V2 + R1–R3 优化）**：`https://github.com/YzTongNiar/vllm-ascend.git` — 分支 **`dsv41_tree_a5_main_rebase`**
  - **HEAD（2026-12-27）**：`d526a0788f9a611708c89ca9d6e5848fdba08744`（`d526a07`，基于 `f21167f` 依次合入 R1 `ed10d23` / R2 `1de6d5b` / R3 `d526a07`）
  - **Before 基线锚点**：`f21167fdfe85dc64f202255f3e842f62af032ffa`（基于 `upstream/main@32990265`）
- **vllm**：`c966421b26cc6fbb0bbaffdd97eaf24235f0a099`（**0 核心补丁**）
- **vllm-ascend（历史只读锚点）**：`https://github.com/YzTongNiar/vllm-ascend.git` — 分支 **`dsv41_tree_a5`**（HEAD: `a1d7bcd`，永久只读）
