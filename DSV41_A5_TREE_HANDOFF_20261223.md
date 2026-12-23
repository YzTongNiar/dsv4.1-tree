# DeepSeek-V4.1 Ascend A5 树投机阶段进展总结与 Rebase 主线交接手册（2026-12-23）

> **用途**：跨环境接续推进手册。在新环境拉取本仓库后，可依据本文档及 `docs/` 下配套专题文档，零断点启动 `vllm-ascend` `upstream/main`（`f28fa85`）的 Clean-Room Rebase 实施、5 算子冒烟验证与四卡端到端验收。

---

## 一、代码仓库与精确版本锚点

| 仓库 | 分支 / Ref | 精确 Commit SHA | 状态与角色 |
| --- | --- | --- | --- |
| `YzTongNiar/vllm-ascend` | `dsv41_tree_a5` | `a1d7bcda8d64840c532c667e82e3562ae5755f14` (`a1d7bcd`) | **已推送、工作区干净；永久只读历史锚点（禁止 force-push/改写）** |
| `vllm-project/vllm-ascend` (`upstream`) | `upstream/main` | `f28fa856f0f43f9a365360d741903729b417719f` (`f28fa85`, 2026-12-23) | **下一阶段 Rebase 目标基线** |
| `vllm-project/vllm` | 当前容器检出 / 目标 pin | 当前 `c0b6f74be`（+12 行补丁）→ **目标 `f990bbe307ffeeecf9cdcde976cbbed038ed6cf1`** | `upstream/main` `.github/vllm-main-verified.commit` 锁定；**Rebase 目标 `vllm` 核心 0 补丁** |
| `YzTongNiar/dsv4.1-tree` | `main` | 本次提交 | 工程文档、性能基线、算子审计、Rebase 总计划与验收规范总库 |

### 已验证软硬件环境基线（供新环境对齐）

- **硬件**：Ascend 950DT（`Ascend950DT_9582`, 96 GB HBM, `1650 MHz`），当前 4 卡主力拓扑 **`TP=1 / DP=4 / EP=4`**（注：当前 `195.121.25.9` NPU 4 为 Alarm 状态，严格绑定 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`）。
- **基础软件栈**：`CANN 9.3.0.P253`、`torch 2.13.0+cpu`、`torch_npu 2.13.0.post1+dev20261216`、`triton-ascend 3.6.0+dev20261215`。
- **关键算子包（已确认版本与导出能力）**：
  - `deep-gemm-ascend 0.1.6`（`deep_gemm`）+ `deep_gemm_pod 0.1.6`（已导出 `mega_mhc`、`SymmBuffer`、`transform_weights_for_mega_moe`、`fp8_fp4_mega_moe`）
  - `deep-ep-ascend 1.1.0`、`cann_ops_transformer 1.0.0`、`cann_ops_nn 1.0.1`、`tile_kernels 2.2.0`、`ops`（packaged DSL）
  - `flash_mla` Python 模块在当前镜像中**未安装**（`None`）；`ops-transformer/experimental/attention/compressor_v2` **尚未接入** `upstream/main@f28fa85` 或 `CANN 9.3.0.P253`。

---

## 二、当前阶段已完成进展（截至 2026-12-23）

### 2.1 Wave 1–4A 端到端优化与落仓（全部收口于 `dsv41_tree_a5@a1d7bcd`）

已完成 4 轮多 Agent 并行攻关并全部推送至 `YzTongNiar/vllm-ascend@dsv41_tree_a5`：
- `fa2d9c3` / `f054535` / `1d7f8c7`：完成 A5 零拷贝树投机适配、跨层 metadata hoist、Post/Query 预捕获图、零拷贝 staging 与独立验证 oracle。
- `bbe9c21`（Wave 1–3A）：落地 `F1/F2/A2/A1.1/B3/DSA-Overlap/TopK-LSE-v2`（全量树侧 Triton 融合算子与多流重叠）。
- `7644c18`（Wave 4A P0-1）：将 `req_valid` 掩码融合进 `a5_packed_pages` 与 `a5_joint_topk`，彻底修复 BS=4 部分 padding DP rank 的 `MqsmlaKernel` 异常（`3,600–4,061 -> 725–755 us`，C1 L20–27 加速 18×）。
- `a1d7bcd`（Wave 4A P1-2）：prefix-packed ACLGraph replay 保留 `mc2_mask` partial target mask，防止补齐行污染 MC2 路由。

### 2.2 当前最优实测性能基线（`a1d7bcd`，L28 减层，TP1/DP4/EP4）

详细口径与历史对比见 [docs/dsv41_a5_tree_best_perf.md](./docs/dsv41_a5_tree_best_perf.md) 与 [docs/dsv41_a5_tree_opt_summary.md](./docs/dsv41_a5_tree_opt_summary.md)。

| 并发 (BS) | 树投机 `b15_k8` ITL p50 | 树投机 `b15_k8` 折算 TPOT p50 | 链式基线 `b0` TPOT p50 | 当前结论 |
| :---: | :---: | :---: | :---: | --- |
| **BS=1** | `13.40 ms` | `11.5 ms` | `10.17 ms` | `R_step = 1.318x`；需 `AL_tree >= 4.22`（相对 `AL_chain = 3.20`）或借助主线 `MegaMoE/MegaMHC` 压低单步耗时实现净胜 |
| **BS=4** | `18.0 ms` | **`15.3 ms`** | `15.4 ms` | **已净胜链式基线**（`-0.1 ms / -0.65%`；Wave 4A P0-1 使 ITL 从 `20.5 -> 18.0 ms`, `-12.2%`） |
| **BS=8** | `20.9 ms` | **`17.9 ms`** | `18.8 ms` | **已净胜链式基线**（`-0.9 ms / -4.79%`，尾部 `<= 1,288 us`） |

### 2.3 上游主线差异核查与 5 大算子适配审计（全部定论）

已完成 `upstream/main@f28fa85` 深度扫描与 4 份专题架构/审计方案：
1. **为什么第一优先级必须 Rebase 到 `upstream/main@f28fa85`**：
   - `upstream/main` 已落地解决我们当前头号瓶颈的主线算子栈：**`DeepGEMM MegaMoE`（`fp8_fp4_mega_moe`）**、**`DeepGEMM MegaMHC`（`mega_mhc`）**、**`DeepGEMM LMHead`（`bf16_gemm_nt`）**、**`input_projections.c2_project`**、**`kv_compress_epilog_v2`**、升级版 **`cann_ops_transformer.ops.quant_lightning_indexer`**，以及原生 **`multistream_dsv4_dsa_overlap` / `multistream_overlap_shared_expert` / `multistream_engram_overlap` / `combine_quant_mode=4`**。
   - 继续在旧分叉上重复造轮子收益极低且背离主线。
2. **SWA / CSA / QLI / QSLI / Engram 专项审计结论**（详报告见 [docs/dsv41_a5_tree_swa_csa_qli_qsli_engram_audit.md](./docs/dsv41_a5_tree_swa_csa_qli_qsli_engram_audit.md)）：
   - **5 类算子底层重计算 Kernel 均无需改造**，可以 100% 保持与 `upstream/main` 相同的 Attention 算子后端；
   - **5 类算子外围逻辑均需针对树拓扑与新 ABI 适配**：
     - **SWA & CSA**：复用主线默认 A5 packed cache 的 `ops.mixed_quant_sparse_flash_mla`（不切 FlashMLA），树侧传 `ori_sparse_indices/ori_topk_length` + `cmp_sparse_indices/cmp_topk_length` + `seqused_*_kv=None` + `split_kv=False`；cache 写入切至 `_C_ascend.kv_compress_epilog_v2`；**P0 重点核验 C2 Compressor `pool_projected(..., prev_rows, prev_row_indices)` 的兄弟分支隔离**。
     - **QLI**：随主线切换至 **`cann_ops_transformer.ops.quant_lightning_indexer`**（`quant_mode=5`, `descale_*.view(torch.float8_e8m0fnu)`），沿用 Prefix-only（`mask_mode=0, seqused_k=prefix_lens//ratio, return_value=True`）+ `a5_joint_topk` 合并树内私有祖先。
     - **QSLI**：保持主线 **`ops.quant_sparse_lightning_indexer_dsl`**（`quant_mode=1`，不可误改为 `5`），核验 folded cache 布局与主线 `write_mxfp4_indexer_cache(folded=...)` 逐字节一致。
     - **Engram**：已直接源码确认 `upstream/main:engram/layer.py` **无 causal depthwise Conv1d**（纯 `wkv` + 逐 token `hbm_engram_gate`/`fused_engram_gate`），故 Lookup/EDP/VMM/RDMA/Dequant/Gate **100% 复用主线**；仅需将前端 `tree_hash_ids`、`_bind_tree_hash`、slotless lookback 与 accepted-only 提交迁移到主线新版 `EngramModelState` + `engram_lifecycle.py`。
   - **HC_Pre / HC_Post / MegaMHC**：已审计确认均属逐 token 算子，零树改造即可复用（详见 [docs/dsv41_a5_tree_hc_engram_audit.md](./docs/dsv41_a5_tree_hc_engram_audit.md)）。

---

## 三、下一阶段核心工作计划（Rebase-to-Main 执行路线）

> **最高优先级红线（不可违背）**：
> 1. **Attention 后端零分叉**：禁止使用与 `upstream/main` 不同的 Attention 算子后端。**100% 退役** `ops/tree_race_b/mqsmla_wrap.py`（3,713 行）、`ops/tree_race*` 与全部 5 个 race/wrap 开关。
> 2. **Clean-Room 正向移植**：基于 `upstream/main@f28fa85` 新建分支 `dsv41_tree_a5_main_rebase`（使用 `git worktree`），按逻辑分层提交，不对旧历史硬做 `git rebase`；永久保护 `dsv41_tree_a5@a1d7bcd`。
> 3. **`vllm` 核心零补丁**：升级 `vllm` 至 `f990bbe3`，将 12 行 `apply_a5_idle_dp_zero_attn` 补丁全部迁回 `vllm_ascend` 插件侧。

详细算子、框架与验收规范见 [docs/dsv41_a5_tree_rebase_main_plan.md](./docs/dsv41_a5_tree_rebase_main_plan.md)。

### Step 0 — 新环境切入后第一时间执行（约 15 分钟）

1. **固定双仓干净底座**：
   ```bash
   # 1) vllm 切至 upstream/main 锁定版本（零本地 patch）
   git -C /path/to/vllm fetch origin
   git -C /path/to/vllm worktree add --detach ../vllm-f990bbe3 f990bbe307ffeeecf9cdcde976cbbed038ed6cf1

   # 2) vllm-ascend 基于 upstream/main@f28fa85 新建 Clean-Room 移植分支
   git -C /path/to/vllm-ascend fetch upstream main
   git -C /path/to/vllm-ascend worktree add -b dsv41_tree_a5_main_rebase ../vllm-ascend-main-rebase f28fa856f0f43f9a365360d741903729b417719f

   # 3) 重编 _C_ascend（确保 kv_compress_epilog_v2 / mega_post_sfa_gate / engram_* 就绪）
   cd ../vllm-ascend-main-rebase
   COMPILE_CUSTOM_KERNELS=1 pip install -v -e . --no-deps --no-build-isolation
   ```
2. **先跑 4 条最小 NPU ABI 冒烟测试（5 分钟排雷，优先级 P0）**（详见 [docs/dsv41_a5_tree_swa_csa_qli_qsli_engram_audit.md](./docs/dsv41_a5_tree_swa_csa_qli_qsli_engram_audit.md) 第三章）：
   - **Smoke 1（最高优先）**：实测 `cann_ops_transformer.ops.quant_lightning_indexer` 的 `(quant_mode=5, mask_mode=0, return_value=True, candidate_topk_blocks=2048, candidate_block_size=8)` 在 `prefix_len ∈ [0, 511, 512, 513, 16385]` 下的实机兼容性与尾块行为。
   - **Smoke 2**：核验主线 `write_mxfp4_indexer_cache(folded=...)` vs `fold_indexer_cache.py` 逐字节等价 + QSLI（`quant_mode=1, mask_mode=0, return_value=True`）+ `a5_joint_topk` 联合排序。
   - **Smoke 3**：小树 `R -> (A->C, B->D)` 在 `prefix_len % ratio == ratio - 1` 边界下验证 `kv_compress_epilog_v2` + `mixed_quant_sparse_flash_mla` + C2 `prev_rows/prev_row_indices` 零兄弟串分支。
   - **Smoke 4**：验证 `tree_hash_ids` + 新版 `EngramModelState` + `multistream_engram_overlap` + FULL ACLGraph 连续 replay 零脏读与拒绝回滚。

### Step 1–4 — 分阶段实施与 Bring-up 路线图

| 阶段 | 核心交付 | 依赖与约束 | 退出门禁 |
| --- | --- | --- | --- |
| **Phase 0（底座与守卫）** | 锁定 `vllm@f990bbe3` + `vllm-ascend@f28fa85`、重编 `_C_ascend`、落地 Attention 零分叉静态审计脚本、验证主线原生 chain (`b0` / `dspark`) 正常 | Tree OFF；零 `vllm` core patch | **Gate 0 预检**：原生 DSV4.1 链式单卡/四卡正常，`_C_ascend` & `deep_gemm_pod` 符号冒烟通过 |
| **Phase 1（单卡 Eager 算子+框架打通）** | 移植 `worker/v2/spec_decode/tree/` + 纯树 Triton 算子（`a5_packed_pages`, `a5_joint_topk`, `topk_lse_v2`, `fused_compact_query`, `node_commit`, `node_pool`, `greedy_reject`, `expand`）；对接主线 `qsmla` / `cann_ops_transformer` QLI / `ops` QSLI / `kv_compress_epilog_v2` / `c2_project` / `pool_projected` / `Engram tree_hash_ids`；**彻底剔除 `tree_race*` / `mqsmla_wrap.py` 及 A3/Qwen 死代码** | 仅主线默认 A5 packed attention + Main MC2；关闭 ACLGraph 与 MegaMoE | **Gate 1（Eager）**：`b0` 与原生 chain 逐 token 100% 一致；`b15_k8` 逐节点 logits/接受路径/KV 与逐路径串行 oracle 零偏差，零兄弟分支泄漏 |
| **Phase 2（单卡 FULL ACLGraph + 配置收敛）** | 接入 `FULL_DECODE_ONLY` Target 图与 Tree Post/Query 预捕获图；把 12 行 `idle_dp` 补丁迁回 `vllm_ascend`；按顺序分级验证 `REPLAY_FASTPATH -> SKIP_LINEAR_METADATA -> REUSE_SCRATCH_SLOTS`；将 33 个历史环境变量收敛至 `additional_config.tree_spec_decode` + `<= 2` 调试开关 | 复用主线 `self.update_stream` 与静态持久化 buffer | **Gate 1（Graph）**：FULL ACLGraph 与 Eager 逐 token 100% 一致，稳态重捕获=0，热路径新增 D2H=0，Zero-Copy 零整段 KV copy |
| **Phase 3（4 卡 TP1/DP4/EP4 + Main MC2）** | 保留 DP metadata sync，恢复 Wave 4A P0-1 (`req_valid`) 与 P1-2 (`partial target mask`)；验证 `[8,8,8,8] / [8,3,1,0] / [8,0,0,0] / [0,0,0,0]` 及 `idle -> active` 切换 | 统一 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`（排除 NPU 4） | **Gate 2（C1 基准）**：无 HCCL hang，四卡均衡 `<=5%`，BS=1/4/8 性能不劣于历史 `a1d7bcd` |
| **Phase 4（主线高性能融合栈：MegaMHC / LMHead / MegaMoE / Overlap）** | 按固定顺序逐项打开并回归：`P4.1 MegaMHC -> P4.2 DeepGemmLMHead -> P4.3 DeepGEMM MegaMoE (EP4 SymmBuffer + partial/idle 矩阵) -> P4.4 multistream_overlap_shared_expert -> P4.5 multistream_dsv4_dsa_overlap -> P4.6 multistream_engram_overlap -> P4.7 enable_cpu_binding` | 对齐 `DeepSeek_V41_Flash_FP8_A5_Mixed.yaml`；若 `0.1.6` MegaMoE 零行通信异常则整个 EP 组回退 Main MC2 | **Gate 2（最终三方对照）+ Gate 3 落仓**：BS=4/8 TPOT 净胜 `upstream/main` 原生链式，全力冲击 BS=1 TPOT 净胜；MindIE C7 确认非原生 Attention kernel = 0；双仓推送并同步 `manifest.json` |

---

## 四、本仓库完整资料导航

| 类别 | 文档路径 | 适用时机 |
| --- | --- | --- |
| **最新交接总览** | [DSV41_A5_TREE_HANDOFF_20261223.md](./DSV41_A5_TREE_HANDOFF_20261223.md) | **新环境首选入口** |
| **Rebase 总实施细则** | [docs/dsv41_a5_tree_rebase_main_plan.md](./docs/dsv41_a5_tree_rebase_main_plan.md) | 执行 Clean-Room Commit Stack、算子/框架逐文件移植、33 环境变量治理、Gate 0–3 验收与 CI 审计时查阅 |
| **5 算子核查报告** | [docs/dsv41_a5_tree_swa_csa_qli_qsli_engram_audit.md](./docs/dsv41_a5_tree_swa_csa_qli_qsli_engram_audit.md) | 核对 SWA/CSA/QLI/QSLI/Engram 主线 ABI 与执行 4 条 5 分钟冒烟验证时查阅 |
| **HC/MegaMHC 审计** | [docs/dsv41_a5_tree_hc_engram_audit.md](./docs/dsv41_a5_tree_hc_engram_audit.md) | 接入 `MegaMHC` 与 Engram 前核对不变量 |
| **历史最优性能锚点** | [docs/dsv41_a5_tree_best_perf.md](./docs/dsv41_a5_tree_best_perf.md) | Gate 2 对比历史 `a1d7bcd` 性能底线时查阅 |
| **Wave 1–4A 优化汇总** | [docs/dsv41_a5_tree_opt_summary.md](./docs/dsv41_a5_tree_opt_summary.md) | 追溯已验证优化点与收益归因时查阅 |
| **算子改造与前向流程** | [docs/dsv41_a5_tree_ops_and_forward_flow.md](./docs/dsv41_a5_tree_ops_and_forward_flow.md) | 核对树投机完整前向数据流与各 Triton 算子功能时查阅 |
| **早期环境交接手册** | [DSV41_A5_TREE_HANDOFF_20261222.md](./DSV41_A5_TREE_HANDOFF_20261222.md) | 查阅初始镜像、权重路径与早期 AISBench 启动命令模板 |
