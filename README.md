# dsv4.1-tree — DeepSeek-V4.1 Ascend A5 树投机工程资料与交接仓库

本私有仓库用于承载 DeepSeek-V4.1 在 Ascend A5（950DT）平台上的零拷贝树投机适配、端到端性能优化、算子主线对齐审计、Rebase-to-Main 实施计划及跨环境交接手册等工程资料。

## 文档索引

| 文档 | 说明 |
| --- | --- |
| [**DSV41_A5_TREE_HANDOFF_20261223.md**](./DSV41_A5_TREE_HANDOFF_20261223.md) | **最新跨环境交接手册（推荐首选入口）**：截至 2026-12-23 阶段进展总结、最优性能基线、5 算子审计结论、Rebase-to-Main 后续分阶段实施路线与新环境快速上手命令 |
| [docs/dsv41_a5_tree_rebase_main_plan.md](./docs/dsv41_a5_tree_rebase_main_plan.md) | **Rebase 至 `upstream/main@f28fa85` 总实施计划**：算子接入/退役矩阵、框架迁移与零 `vllm` 补丁方案、Clean-Room 7-Commit Stack、33 环境变量治理总表及 Gate 0–3 验收门禁 |
| [docs/dsv41_a5_tree_swa_csa_qli_qsli_engram_audit.md](./docs/dsv41_a5_tree_swa_csa_qli_qsli_engram_audit.md) | **SWA / CSA / QLI / QSLI / Engram 5 算子主线适配核查报告**：容器 CANN `9.3.0.P253` 与 `f28fa85` 真实 ABI 核验、底层免改结论、外围适配要点及 4 条 5 分钟 NPU 冒烟验证清单 |
| [docs/dsv41_a5_tree_hc_engram_audit.md](./docs/dsv41_a5_tree_hc_engram_audit.md) | HC_Pre / HC_Post / MegaMHC 与 Engram 树投机适配专项审计 |
| [docs/dsv41_a5_tree_best_perf.md](./docs/dsv41_a5_tree_best_perf.md) | **当前最优性能基线**（`dsv41_tree_a5@a1d7bcd`，L28 4 卡 TP1/DP4/EP4，BS=1/4/8 实测与链式对照） |
| [docs/dsv41_a5_tree_opt_summary.md](./docs/dsv41_a5_tree_opt_summary.md) | Wave 1–4A 全部优化点与端到端收益归因汇总 |
| [docs/dsv41_a5_tree_ops_and_forward_flow.md](./docs/dsv41_a5_tree_ops_and_forward_flow.md) | A5 树投机完整前向流程与相对链式基线的算子改造清单 |
| [DSV41_A5_TREE_HANDOFF_20261222.md](./DSV41_A5_TREE_HANDOFF_20261222.md) | 初始阶段交接手册（镜像、权重搜索、初始 4 卡拉起命令参考） |
| [docs/dsv41_a5_pr_tree_adaptation_plan.md](./docs/dsv41_a5_pr_tree_adaptation_plan.md) | Ascend A5 PR 零拷贝树投机适配架构方案与里程碑设计 |
| [docs/dsv41_a5_perf_opt_plan.md](./docs/dsv41_a5_perf_opt_plan.md) | 端到端性能优化计划（MindIE-Sim S0 + 真机微剖析 + 4 路 Codex 赛马编排与 AB/BA 验收口径） |
| [docs/DSV4.1_A5_op_requirements.md](./docs/DSV4.1_A5_op_requirements.md) | DSV4.1 Ascend A5 算子规格与需求参考 |
| [docs/dsv41_a3_tree_acceptance_length.md](./docs/dsv41_a3_tree_acceptance_length.md) | Atlas A3 树投机与 DSpark 链式基线接收长度（`AL`）及 TPOT 对比（GSM8K / 古诗背诵 `t0`） |

## 对应代码仓库与版本锚点

- **vllm-ascend（历史锚点，永久只读）**：`https://github.com/YzTongNiar/vllm-ascend.git` — 分支 **`dsv41_tree_a5`**（HEAD: `a1d7bcd`）
- **vllm-ascend（Rebase 目标基线）**：`https://github.com/vllm-project/vllm-ascend.git` — 分支 **`main`**（目标锁定: `f28fa85`，2026-12-23；新建移植分支 `dsv41_tree_a5_main_rebase`）
- **vllm**：当前容器 `c0b6f74be`（+ `patches/vllm_a5_idle_dp_zero_attn.patch`）→ **Rebase 目标锁定 `f990bbe3`（0 核心补丁）**
