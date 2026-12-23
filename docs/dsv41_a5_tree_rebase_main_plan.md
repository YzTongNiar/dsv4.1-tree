# DeepSeek-V4.1 Ascend A5 树投机 Rebase 至 `upstream/main` 总实施计划

> **整合来源**：汇总 3 路 Codex（`gpt-6.3-astra`, `high`）架构方案（算子接入 / 框架适配 / 总体验收与代码规范）及 SWA/CSA/QLI/QSLI/Engram 专项核查结论。  
> **目标基线**：`vllm-project/vllm-ascend@f28fa85`（2026-12-23）+ `vllm@f990bbe3`（`.github/vllm-main-verified.commit`）  
> **移植分支**：`dsv41_tree_a5_main_rebase`（Clean-Room 正向重建）  
> **历史回滚锚点**：`YzTongNiar/vllm-ascend` 分支 `dsv41_tree_a5@a1d7bcd`（永久只读，严禁改写）

---

## 一、三条不可违背的架构红线

1. **Attention 后端零分叉（一票否决）**：所有树投机实现必须 100% 复用 `upstream/main` 原生 Attention 算子及其默认调度路径（A5 packed cache: `dsa_v41.py` -> `mixed_quant_attention.qsmla` -> `ops.mixed_quant_sparse_flash_mla`；QLI -> `cann_ops_transformer.ops.quant_lightning_indexer`；QSLI -> `ops.quant_sparse_lightning_indexer_dsl`；Cache Write -> `_C_ascend.kv_compress_epilog_v2`）。**100% 退役 `mqsmla_wrap.py`、`tree_race*` 及一切自定义 Attention wrapper**。
2. **`vllm` 核心零补丁**：升级 `vllm` 至 `f990bbe3`，完全消除当前 `c0b6f74be` 上的 12 行 `apply_a5_idle_dp_zero_attn` 侵入式补丁，由 `vllm_ascend` V2 插件侧统一管理 idle DP 上下文。
3. **Clean-Room 移植 + 逻辑分层提交**：基于 `f28fa85` 新建 `git worktree` 分支正向移植已验证能力，**禁止对旧分支做机械式历史 `git rebase`**，避免把 743 行旧 `dsa_v41.py` 增量、5,200+ 行 race 实验代码及 A3/Qwen 历史包袱带入主线。

---

## 二、算子接入与退役决策矩阵（Operator Integration）

**总体架构**：**Main Native Operators（算子执行权归主线）+ Tree Metadata / Scratch Adapter（数据组织权归树侧）**。

### 2.1 算子分类表

| 类别 | 模块 / 算子 | 决策 | 执行路径 / 接入要求 |
| --- | --- | :---: | --- |
| **必须退役（100% 删除）** | `ops/tree_race_b/mqsmla_wrap.py` (3,713 行)、`ops/tree_race.py`、`ops/tree_race_a/`、`ops/tree_race_b/` | **Retire** | 连同 `VLLM_ASCEND_A5_MQSMLA_WRAP` / `MQSMLA_WRAP_V3` / `MQSMLA_TAIL_ZERO` / `OP_RACE` / `C2_OPT` / `GATE_OPT` 全量清除，零引用、零 lazy import |
| **A3/Qwen 历史包袱** | `dsa_v41_tree.py`、`dsa_v41_tree_1pass.py`、`dsa_v41_tree_p0.py`、`o1_private.py`、`o3.py`、`native_{attention,compressor,indexer}.py`、`gdn_tree_triton.py`、`conv_state.py`、`tree_conv.py` | **Drop / Prune** | 不迁移任何独立后端或非 DSV4.1 代码；仅在审计确认确有纯元数据工具被引用时按最小粒度提取 |
| **主线 Attention & Cache** | SWA + CSA、QLI、QSLI、Cache Write、C2 Projection、QKV/O-Proj/Gate | **Replace-by-Main** | 唯一路径：`ops.mixed_quant_sparse_flash_mla`、`cann_ops_transformer.ops.quant_lightning_indexer`（`quant_mode=5`, `descale_*.view(float8_e8m0fnu)`）、`ops.quant_sparse_lightning_indexer_dsl`（`quant_mode=1`）、`torch.ops._C_ascend.kv_compress_epilog_v2`、`input_projections.c2_project`、`mega_post_sfa_gate` |
| **主线计算/通信融合栈** | Main MC2、`DeepGemmExperts` (`fp8_fp4_mega_moe`)、`mega_mhc`、`bf16_gemm_nt` LMHead、Engram Lookup/Dequant/Gate | **Replace-by-Main** | Phase 1–3 用 Main MC2；Phase 4 按 `MegaMHC -> DeepGemmLMHead -> MegaMoE -> MultiStream Overlap` 渐进启用并验证 EP4 partial/idle 矩阵 |
| **FlashMLA 可选后端** | `dsa_v41_flashmla.py` (`FLASHMLA_MEGA_ATTN_DSV41`, 528B/288B) | **Defer** | 当前容器未安装 `flash_mla`，950DT 默认配方使用 packed cache；Phase 1–4 不切换，禁止 Tree 单独启用 FlashMLA |
| **纯树侧 Triton 辅助算子** | `a5_packed_pages.py`、`a5_joint_topk.py`、`node_commit.py`、`topk_lse_v2.py`、`fused_compact_query.py`、`node_pool.py`、`greedy_reject.py`、`expand.py`、`tree_hash_ids` | **Keep / Adapt** | 保留祖先索引构建、P0-1 `req_valid` 融合、Prefix + 树内私有祖先联合 TopK、Draft 评分/拒绝、Accepted-only 提交与 Engram 树父链 Hash；`fold_indexer_cache.py` 优先被主线 `write_index_cache(..., folded=...)` 替代 |

### 2.2 关键算子对齐细节

1. **SWA + CSA 接入**：树侧构建 `ori_sparse_indices` / `ori_topk_length` / `cmp_sparse_indices` / `cmp_topk_length` / 扩展 `ori_block_table` & `cmp_block_table`，传 `seqused_ori_kv=None, seqused_cmp_kv=None` 与 `split_kv=False`（固定图结构），走主线 `ops.mixed_quant_sparse_flash_mla`。
2. **C2 Compressor 分支隔离（高风险）**：利用主线 `compressor.pool_projected(kv, scores, metadata, prev_rows=prev_rows, prev_row_indices=prev_row_indices, normalize=True)` 契约——当同时传入 `prev_rows` 与 `prev_row_indices` 时，主线会跳过自动 ring 回写，天然隔离未接受兄弟分支；最终由 `node_commit.py` 仅提交 accepted path。
3. **DeepGEMM MegaMoE 与 EP4 Partial/Idle DP**：
   - 必须保证 `0 <= T_valid <= T_carrier <= SymmBuffer capacity`，禁止局部 `if count == 0: return` 跳过 EP collective。
   - 在 `deep_gemm_pod 0.1.6` 实测覆盖 `[16,16,16,16] / [16,16,16,0] / [16,0,0,0] / [64,32,16,0] / [0,0,0,0]` 及 `满载 -> 部分 -> 空闲 -> 满载` 切换；若发现零行通信不支持，统一采用主线认可的固定 carrier padding 或整个 EP 组回退 Main MC2。
   - `VLLM_ASCEND_A5_MC2_PARTIAL_TARGET` 仅服务于 MC2 路径，**不得**向 `SymmBuffer` / MegaMoE 泄漏。
4. **`_C_ascend` 重编译要求**：跨版本 Rebase 必须执行一次 clean 编译 `COMPILE_CUSTOM_KERNELS=1 pip install -v -e . --no-deps --no-build-isolation`，并验证 `torch.ops._C_ascend.kv_compress_epilog_v2`、`mega_post_sfa_gate` 及 `deep_gemm_pod` 全量符号。

---

## 三、框架适配设计（Framework Adaptation）

### 3.1 消除 `vllm` 核心 12 行补丁

`vllm@f990bbe3` 的 `_dummy_run()` 同时包住 `execute_model(dummy_run=True)` 与 `speculator.propose(dummy_run=True)`。在 `vllm_ascend/worker/v2/model_runner.py` 覆写 `_dummy_run` 外层上下文管理器（`with runtime_idle_dp_context(enabled=is_idle_dp and not is_profile): ...`，`try/finally` 恢复），区分运行时 idle、profile、warmup 与 capture，完全替代原 `vllm` 仓库中两处 6 行补丁。验收标准：`git -C vllm-f990bbe3 diff --exit-code f990bbe3` 为零。

### 3.2 模块与逐文件迁移边界

| 主线文件 / 模块 | 迁移策略 | 核心要点 |
| --- | --- | --- |
| `worker/v2/spec_decode/__init__.py` | 最小扩展 | 沿用 Core 已支持的 `dflash` 方法，通过 `additional_config.tree_spec_decode.enabled` 路由到 `AscendTreeSpeculator`；启用时 `can_reuse_speculator()` 返回 `False` |
| `worker/v2/spec_decode/tree/*` | 分类迁移/重构 | 保留 `builder`, `node_pool`, `acceptance`, `scoring`, `metrics`；重点重构 `speculator`, `chain_pack`, `shared_metadata`, `kv_binding`, `kv_layout`, `full_graph`, `commit`, `state_rollback`, `mixed_batch`；**丢弃 `qwen_query_graph.py`, `qwen_state_graph.py`, `dflash2_builder.py`, `worker/v1/spec_decode/*`, `patch_v2/*`** |
| `worker/v2/model_runner.py` & `aclgraph_utils.py` | 主线为主，最小合入 | 保留主线 `update_stream`、`draft_attn_layer_names`、`persistent_draft_names`；Tree 关闭时 100% 恢复主线行为 |
| `attention/dsa_v41.py` | 严控增量 | 严禁搬运 HEAD 743 行旧增量；保持 `mixed_quant_attention.py`、`packaged_attention.py`、`input_projections.py` 与 `f28fa85` 零差异；仅在 `dsa_v41.py` 保留最小树 metadata/scratch 编排入口 |
| `models/deepseek_v41/{model,cache_config,compressor,indexer,decoder_replay_state,engram_lifecycle}.py` | 主线为主 | 全面继承主线 `MegaMHC` / `MegaMoE` / `DeepGemmLMHead` / `uses_a5_packed_cache()` (`LBNHC`/`LBHNC`) / `engram_lifecycle`；在 `engram/model_state.py` 迁回 `tree_hash_ids` 与 `_bind_tree_hash` |
| `ascend_forward_context.py` | 主线为主 | 仅提取必要的 idle DP 与 `token_valid`（P1-2 MC2 partial target mask）语义 |

### 3.3 关键框架不变量

1. **请求逻辑进度与物理树节点分离**：`vllm@f990bbe3` 使用 `computed_delta = query_len - num_rejected` 推进请求长度，**绝不能把物理树节点数直接记入逻辑进度**；Tree `rejection_sampler.py` 必须输出符合 Core 契约的 `num_sampled` / `num_rejected` 且确保 `postprocess_sampled()` 只更新一次。
2. **三级 Mask 严格分层**：
   - `req_valid[r] = r < num_actual_reqs`（P0-1，融合进 `a5_packed_pages` / `a5_joint_topk`）
   - `token_valid[t] = req_valid[owner[t]] & node_valid[t] & scheduled_valid[t]`（P1-2，供 MC2 路由屏蔽）
   - `commit_valid[t] = token_valid[t] & accepted_path[t]`（仅接受路径提交 KV / C2 ring / Engram lookback）
3. **DP 同步初期不跳过**：Tree 初期强制 `skip_dp_metadata_sync = False`（不复用 `dspark` 的 `_should_skip_dp_metadata_sync`），确保全组 rank 的图模式、collective 顺序与 `DecoderReplayState` 同步一致。
4. **ACLGraph 与多流事件链**：`update_stream(metadata_ready) -> main/DSA(target_forward -> target_done) -> Tree(accept/commit -> committed_state_ready) -> Draft(Post -> Query -> scratch_reusable)`，禁用全设备 `synchronize()`。

---

## 四、Clean-Room Commit Stack 与 33 个环境变量治理

### 4.1 推荐 7 个原子提交（`dsv41_tree_a5_main_rebase`）

| # | Commit 标题 | 交付范围 |
| :---: | --- | --- |
| 1 | `test: establish upstream attention parity guards` | 静态 Attention 零分叉扫描脚本、运行时指纹、负向测试与受保护路径清单 |
| 2 | `feat: add validated tree speculative configuration` | `additional_config.tree_spec_decode` schema、参数校验、默认 `enabled=false` |
| 3 | `feat: implement device-side tree draft and verification` | 树拓扑、节点池、候选评分、`topk_lse_v2`、greedy/rejection sampler 与独立 oracle |
| 4 | `feat: integrate zero-copy tree KV, C2, indexer and Engram metadata` | `a5_packed_pages`、`a5_joint_topk`、`node_commit`、C2 `prev_rows` 隔离、`tree_hash_ids`、对接主线 `qsmla`/`QLI`/`QSLI`/`kv_compress_epilog_v2` |
| 5 | `perf: support ACLGraph tree decode and DP4/EP4 coordination on A5` | `FULL_DECODE_ONLY` + Post/Query 预捕获图、插件侧 idle DP 管理、P0-1/P1-2、MegaMoE/MegaMHC/多流适配 |
| 6 | `test: add tree decoding correctness and performance coverage` | UT（`tests/ut/{spec_decode,worker,attention,ops}/`）、单卡等价性、四卡回归与后端零分叉审计集成 |
| 7 | `docs: add A5 tree decoding recipes and acceptance results` | Triton 文档（`vllm_ascend/ops/triton/docs/<op>.md`）、950DT 配方、三方性能报告与回滚说明 |

### 4.2 全部 33 个历史环境变量逐名治理总表

> 目标：**33 个旧环境变量全部取消运行时读取**（0 兼容别名）；必要配置收敛至 `additional_config.tree_spec_decode`，已验证正确性/核心机制转默认主路径，新增调试环境变量 `<= 2` 个。

| 治理分类 | 数量 | 历史环境变量全名 | 最终归宿 |
| --- | :---: | --- | --- |
| **彻底删除（禁止的 Attention / Race 实验）** | 9 | `VLLM_ASCEND_A5_MQSMLA_WRAP`, `VLLM_ASCEND_MQSMLA_WRAP_V3`, `VLLM_ASCEND_A5_MQSMLA_TAIL_ZERO`, `VLLM_ASCEND_A5_OP_RACE`, `VLLM_ASCEND_A5_C2_OPT`, `VLLM_ASCEND_A5_GATE_OPT`, `VLLM_ASCEND_A5_B_LAYOUT`, `VLLM_ASCEND_TREE_A5_OP_A`, `VLLM_ASCEND_TREE_A5_OP_B` | 无（彻底删除；C2/Gate/Attention 全走主线原生实现） |
| **彻底删除（历史 A3 / 临时调优实验）** | 11 | `VLLM_ASCEND_A5_DSPARK_OPT`, `VLLM_ASCEND_A5_FIX_MTP_COPY`, `VLLM_ASCEND_TREE_A5_ARCH`, `VLLM_ASCEND_TREE_O1_LONG`, `VLLM_ASCEND_TREE_O1_LONG_64K`, `VLLM_ASCEND_TREE_O1_PRIVATE`, `VLLM_ASCEND_TREE_O1_SHORT`, `VLLM_ASCEND_TREE_O2_SWA`, `VLLM_ASCEND_TREE_O3_OPT`, `VLLM_ASCEND_TREE_O4_BARRIER`, `VLLM_ASCEND_TREE_O6_ASYNC_PREFIX` | 无（硬件能力由主线 `HardwareCapability.DSV41_PACKED_CACHE` 识别；旧 A3 O1–O6 实验不再带入） |
| **转为默认主路径（启用树投机自动生效）** | 10 | `VLLM_ASCEND_A5_TREE_VALID_MASK`, `VLLM_ASCEND_A5_MC2_PARTIAL_TARGET`, `VLLM_ASCEND_A5_IDLE_DP_ZERO_ATTN`, `VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE`, `VLLM_ASCEND_A5_TREE_LSE_NORM_FUSE`, `VLLM_ASCEND_A5_TREE_MARKOV_FUSE`, `VLLM_ASCEND_A5_TREE_POST_REJECT_FUSE`, `VLLM_ASCEND_TREE_TOPK_LSE_V2`, `VLLM_ASCEND_A5_TREE_REPLAY_FASTPATH`, `VLLM_ASCEND_A5_TREE_SKIP_LINEAR_METADATA` | 并入树投机默认主路径（其中 `REPLAY_FASTPATH`、`SKIP_LINEAR_METADATA`、`REUSE_SCRATCH_SLOTS` 在 Phase 2 分步打开验收后固化为默认行为，不再暴露旧 env） |
| **复用主线配置** | 2 | `VLLM_ASCEND_A5_TREE_DSA_OVERLAP`, `VLLM_ASCEND_A5_TREE_REUSE_SCRATCH_SLOTS` | `DSA_OVERLAP` 直接跟随主线 `additional_config.multistream_dsv4_dsa_overlap`；`REUSE_SCRATCH_SLOTS` 验收通过后并入默认图生命周期 |
| **收敛为正式诊断开关（`<= 2`）** | 1 | `VLLM_ASCEND_TREE_TELEMETRY` | 如确需冷捕获/元数据诊断，统一收敛至 `<= 2` 个正式调试开关（默认关闭），正式性能测试禁止开启 |

---

## 五、分层验收门禁（Gate 0 → Gate 3）与 GO / NO-GO 签核

### Gate 0 — 构建、静态规范、Attention 零分叉与单测

- `vllm@f990bbe3` 工作树零 diff；`origin/dsv41_tree_a5 == a1d7bcd` 未被篡改；`_C_ascend` clean 编译通过。
- **静态审计**：`git grep` 零命中 `mqsmla_wrap|tree_race|VLLM_ASCEND_MQSMLA_|tests/opt_bench/`；受保护主线文件（`mixed_quant_attention.py`, `packaged_attention.py`, `input_projections.py`）零 diff；AST 审计无 monkey patch / 动态 import 绕过 / 新增 `torch.library` 替代 Attention 注册。
- `ruff check .`、`ruff format --check .`、`mypy vllm_ascend`、Triton 文档及 `pytest tests/ut/` 全绿。

### Gate 1 — 单卡确定性与等价性（`ASCEND_RT_VISIBLE_DEVICES=0`）

- `upstream/main` 原生 chain vs Rebase `b0`：逐 token ID 100% 一致。
- `b0` Eager vs `FULL_DECODE_ONLY`：逐 token ID 100% 一致。
- `b15_k8` greedy / rejection vs 独立 CPU/PyTorch oracle：接受路径、接受长度、输出 token 零偏差；Eager vs FULL ACLGraph 一致。
- **Zero-Copy & Attention 运行时双重审计**：Eager Hook + ACLGraph Replay NPU trace 确认非原生 Attention kernel = 0、热路径新增 D2H = 0、提交路径完整 KV copy = 0。

### Gate 2 — 四卡性能与 MindIE-Agent C7 Profiling（`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`, TP1/DP4/EP4, L28）

三方同口径 timed AISBench（每组至少 5 轮交错测量，性能采集与 profiling 分开）：
- **A 组**：`upstream/main@f28fa85` 原生 chain（上游标准配置）
- **B 组**：历史 `dsv41_tree_a5@a1d7bcd` `b15_k8` 归档基线（BS=1 `13.40/11.5 ms`, BS=4 `18.0/15.3 ms`, BS=8 `20.9/17.9 ms`）
- **C0 / C1 / C2 组**：Rebase `b0` / Rebase `b15_k8`（Mega OFF / Mega ON）

**通过标准**：
- **历史保底**：发布配置在 BS=1/4/8 上 ITL & TPOT 均不劣于 B 组（`a1d7bcd`）。
- **上游竞争力**：BS=4/8 TPOT 确认净胜 A 组；BS=1 全力冲击净胜 A 组（未达成时如实披露 `R_step` 与 `AL_tree,parity`）；C0 相对 A 组回归 `<= 1%`。
- **MindIE C7 门槛**：非原生 Attention kernel = `0`、稳态重捕获 = `0`、意外 Eager fallback = `0`、新增完整 KV copy = `0`、四 rank 耗时不均衡 `(max-min)/mean <= 5%`、稳态显存增长 = `0`。

### Gate 3 — 双仓落仓与回滚预案

- `YzTongNiar/vllm-ascend`（新分支 `dsv41_tree_a5_main_rebase`）：正式代码、UT、E2E、Triton 文档。
- `YzTongNiar/dsv4.1-tree`（`main`）：验收脚本、33 变量台账、AISBench 配置、C7 报告与关联 SHA 的 `manifest.json`。
- **分级回滚**：1) 关闭 `tree_spec_decode.enabled` 退回主线链式；2) 切回 `f28fa85` 原生 wheel；3) 逆序 `git revert` 问题提交。**严禁以切回自定义 Attention 后端换取性能。**
