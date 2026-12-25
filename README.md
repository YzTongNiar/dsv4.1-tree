# dsv4.1-tree — DeepSeek-V4.1 Ascend A5 树投机工程交付总库

本私有仓库仅保留**当前最新版本**的 DeepSeek-V4.1 Ascend A5 树投机主线 Rebase（`vllm-ascend@upstream/main`）与 RedRSI-Serve + CANNBot-DSL 粗粒度算子融合最终报告及基础参考数据（早期 `2026-12-22`/`2026-12-23` 旧版交接文档、旧版计划与已退役的 `vllm` 补丁已清理，历史版本可通过 Git log 追溯）。

## 文档索引

| 文档 | 说明 |
| --- | --- |
| [**DSV41_A5_TREE_FINAL_REPORT_20261225.md**](./DSV41_A5_TREE_FINAL_REPORT_20261225.md) | **唯一最新版最终交付报告（2026-12-25）**：Stage 1 Clean-Room Rebase（0 Attention 分叉、0 `vllm` 补丁）+ Stage 2 RedRSI-Serve / CANNBot-DSL 融合 RSI + 同代码基线树/链实测与满血折算收益 + 复现与热更新指南 |
| [docs/dsv41_a5_tree_operator_changes_summary_table.md](./docs/dsv41_a5_tree_operator_changes_summary_table.md) | **全量算子改动汇总总表**：按 `算子类型 / 变更类型(未改动/改动/新增) / 算子 / 位置 / 原始功能 / 实现功能` 一表总览全部 CANNBot-DSL、AscendC/CANN 与 Triton 算子 |
| [docs/dsv41_a5_tree_operator_changes_detail.md](./docs/dsv41_a5_tree_operator_changes_detail.md) | **算子改动分类详表**：按 CANNBot-DSL、AscendC/CANN 与 Triton 分章节详述各算子的原始功能、改动/新增功能、默认状态与实机加速 |
| [docs/dsv41_a3_tree_acceptance_length.md](./docs/dsv41_a3_tree_acceptance_length.md) | Atlas A3 满血权重树投机与 DSpark 链式基线接收长度（`AL`）原始参考基线（用于满血 TPOT 折算） |

## 对应代码仓库与版本锚点

- **vllm-ascend（最新主力 Rebase + RSI 分支）**：`https://github.com/YzTongNiar/vllm-ascend.git` — 分支 **`dsv41_tree_a5_main_rebase`**（HEAD: `f21167fdfe85dc64f202255f3e842f62af032ffa`，基于 `upstream/main@32990265`）
- **vllm**：`c966421b26cc6fbb0bbaffdd97eaf24235f0a099`（**0 核心补丁**）
- **vllm-ascend（历史只读锚点）**：`https://github.com/YzTongNiar/vllm-ascend.git` — 分支 **`dsv41_tree_a5`**（HEAD: `a1d7bcd`，永久只读）
