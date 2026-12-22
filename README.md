# dsv4.1-tree — DeepSeek-V4.1 Ascend A5 树投机工程资料与交接仓库

本私有仓库用于承载 DeepSeek-V4.1 在 Ascend A5 平台上的零拷贝树投机适配、端到端性能优化、验证方案及环境交接手册等工程资料。

## 文档索引

| 文档 | 说明 |
| --- | --- |
| [DSV41_A5_TREE_HANDOFF_20261222.md](./DSV41_A5_TREE_HANDOFF_20261222.md) | **主交接手册**：代码基线、完整软硬件环境配置、启动命令、单卡与 L28 4卡 DP4/EP4 实测性能、MindIE-Sim S0 归因、风险项与 P0–P3 ToDoList |
| [docs/dsv41_a5_pr_tree_adaptation_plan.md](./docs/dsv41_a5_pr_tree_adaptation_plan.md) | Ascend A5 PR 零拷贝树投机适配架构方案与里程碑设计 |
| [docs/dsv41_a5_perf_opt_plan.md](./docs/dsv41_a5_perf_opt_plan.md) | 端到端性能优化计划（MindIE-Sim S0 + 真机微剖析 + 4 路 Codex 赛马编排与 AB/BA 验收口径） |
| [docs/DSV4.1_A5_op_requirements.md](./docs/DSV4.1_A5_op_requirements.md) | DSV4.1 Ascend A5 算子规格与需求参考 |
| [docs/dsv41_a3_tree_acceptance_length.md](./docs/dsv41_a3_tree_acceptance_length.md) | Atlas A3 树投机与 DSpark 链式基线接收长度（`AL`）及 TPOT 对比（GSM8K / 古诗背诵 `t0`） |

## 对应代码仓库与分支

- **vllm-ascend**: `https://github.com/YzTongNiar/vllm-ascend.git` — 分支 **`dsv41_tree_a5`**（HEAD: `1d7f8c7`）
- **vllm**: `https://github.com/YzTongNiar/vllm.git` — 分支 **`dsv41_pinned`**（HEAD: `c0b6f74`）
