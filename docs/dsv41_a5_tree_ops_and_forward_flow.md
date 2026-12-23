# DSV4.1 Ascend A5 树投机算子改动清单与完整前向流程

> **基线与口径说明**  
> - **更新日期**：`2026-12-23`  
> - **代码版本**：远端仓库 `YzTongNiar/vllm-ascend`，分支 `dsv41_tree_a5`（Wave 1–3A 基线 HEAD：`bbe9c21` → Wave 4A HEAD：`a1d7bcd`，含 `7644c18` 与 `a1d7bcd`）  
> 本文档在参考基线 [DSV4.1_A5_op_requirements.md](file:///d:/Gemini-WorkSpace/DSV4.1%E6%A0%91%E6%8A%95%E6%9C%BAA5/docs/DSV4.1_A5_op_requirements.md)（`dsv41-a5-port` 分支，基于交付版 `490ef1c31`、`csrc/` 相对 `0414b7c3d` 零改动、`vllm@c0b6f74be` 无源码改动）之上，合并已冻结的 **Wave 1–2 性能攻关版本（`dp4_wave2a_v2`）**、**Wave 3A Clean 有条件冻结版本（`dp4_wave3a_clean`，独立验收 `CONDITIONAL_PASS`）** 经远端代码、`git diff`、[05_wave3_evidence_bundle.md](file:///d:/Gemini-WorkSpace/DSV4.1%E6%A0%91%E6%8A%95%E6%9C%BAA5/wave3_handoff/05_wave3_evidence_bundle.md) 与 [06_wave3_acceptance_verdict.md](file:///d:/Gemini-WorkSpace/DSV4.1%E6%A0%91%E6%8A%95%E6%9C%BAA5/wave3_handoff/06_wave3_acceptance_verdict.md) 实证锁定的全部新增/改造算子，并增量集成 **Wave 4A（`P0-1` + `P1-2`）** 算子与前向流程变更，形成端到端完整算子清单与前向执行流程。
>
> - **源码路径约定**：除显式写出 `vllm_ascend/...` 或 `vllm` 前缀外，短路径默认从 `vllm_ascend/` 起算。
> - **五类实现框架严格口径**：`Ascend C（CANN / _C_ascend / aclnn）`、`cannbot-dsl（AIC/AIV + AICPU）`、`Triton`、`TileLang`、`PyTorch / NPU-Native / 混合实现`。**特别澄清**：A5 外部 `ops.*` 算子包与本轮新增 `mqsmla_wrap.py` 均基于 **`cannbot-dsl`**（AIC/AIV + AICPU）实现，**并非 `TileLang`**；当前生产主路径（`dp4_wave2a_v2` / `dp4_wave3a_clean` / Wave 4A）中 **`TileLang` 启用数为 0**，仅实验赛马分支 `vllm_ascend/ops/tree_race_a/kernels.py` 含 `TileLang` 实现且默认关闭。
> - **三层相对链式（`b0`）变化口径**：
>   - **`复用链式基线`**：算子或内核本体未改，仅在树侧调整调用参数、输入槽位、执行时机或上层封装。
>   - **`树投机改造/新增（dsv41-a5-port 基线）`**：为支持 A5 零拷贝树投机相对链式新增或修改本体（含沿用树通用/A3 实现与 A5 专属实现）。
>   - **`树投机性能攻关改造/新增（Wave 1–4A）`**：在 A5 上为压低 ITL 与树投机相对链式差值而新增或改造的算子、自定义 Op、内核增强与框架快路径（注意：Wave 3A 与 Wave 4A 全部新增开关源码默认均为 `0` 或空，按配方显式开启）。

---

## 一、总体统计与开关速查矩阵

### 1.1 上游基线 `dsv41-a5-port`（25 项功能项）

为保持与 [DSV4.1_A5_op_requirements.md](file:///d:/Gemini-WorkSpace/DSV4.1%E6%A0%91%E6%8A%95%E6%9C%BAA5/docs/DSV4.1_A5_op_requirements.md) 可追溯对齐，先列出上游基线的 25 项统计（按功能项计）：

| 相对链式的变化 | 基线功能项数 | 说明 |
|---|---:|---|
| 新增（A5 专属） | 6 | `dsv41-a5-port` 全新编写（5 项 Triton + 1 项混合实现） |
| 新增（沿用树通用/A3） | 7 | 相对链式多出、沿用仓库已有树投机实现 |
| 修改 | 1 | 基线第 10 项：Engram `_hash_ids_kernel` 本体增加父链回溯 |
| 复用（本体未改） | 11 | 沿用链式算子本体，树侧调参/槽位/时机（第 04 项 Python 绑定暴露 `split_kv`） |
| **基线合计** | **25** | 覆盖 A5 树投机基础功能路径 |

| 实现框架（基线 25 项） | 项数 | 主要职责 |
|---|---:|---|
| `Ascend C（CANN / _C_ascend / aclnn）` | 2 | MXFP8/MXFP4 打包 KV 写入、部分 RoPE 旋转（另有外围通用 CANN/aclnn 骨干见 2.4 节） |
| `cannbot-dsl（AIC/AIV + AICPU）` | 4 | 单次双 KV 稀疏 MLA、MXFP4 QLI/QSLI 长上下文检索及 AICPU 调度元数据 |
| `Triton` | 15 | 构树、输入准备、Engram 哈希、私有页槽位与尾列索引、C2 压缩/提交、MXFP4 量化/反量化、拒绝采样、直拷提交与折叠刷新 |
| `TileLang` | 0 | `dsv41-a5-port` 基线及外部 `ops.*` 均无调用 |
| `PyTorch / NPU-Native / 混合实现` | 4 | PyTorch 2 项（DSpark 草稿、Markov 校正与打分）+ 混合 2 项（联合 Top-512、状态压紧重排） |
| **基线合计** | **25** | — |

### 1.2 Wave 1–2 性能攻关增量（基线冻结版 `dp4_wave2a_v2`）

本轮在 `dsv41-a5-port` 基线之上新增/改造 **7 项生产主路径机制**（均已默认开启）并留存 **2 项实验备选分支**（默认关闭）：

| 编号 | 算子 / 机制 | 实现框架 | 归类与影响范围 | 默认开关 | 状态 |
|---|---|---|---|---|---|
| W1 | `vllm_ascend/ops/tree_race_b/mqsmla_wrap.py`（V2 尾列回绕） | `cannbot-dsl`（AIC/AIV） | 树投机性能攻关新增/改造（替代基线第 03 项外部调用，双路径收益） | `VLLM_ASCEND_A5_MQSMLA_WRAP=1`（`VLLM_ASCEND_MQSMLA_WRAP_V3=0`） | **生产默认启用** |
| W2 | `ops.mixed_quant_sparse_flash_mla_metadata` 静态预热缓存（A5-2） | `cannbot-dsl`（AICPU）上层调用改造 | 树投机性能攻关改造（算子本体未改，基线第 04 项升级） | `VLLM_ASCEND_STATIC_SMLA_META=1` | **生产默认启用** |
| W3 | `vllm_ascend/ops/triton/spec_decode/tree/topk_lse_v2.py`（A4） | `Triton` + `Ascend C`（`aclnnTopkV2`）混合 | 树投机性能攻关新增（树专属，替代基线第 23 项默认 `log_softmax + topk`） | `VLLM_ASCEND_TREE_TOPK_LSE_V2=1` | **生产默认启用** |
| W4 | `vllm_ascend/ops/tree_race_b/kernels.py`（Race B 受限 HF32） | `PyTorch / NPU-Native`（`MatMulV3` HF32） | 树投机性能攻关新增（双路径收益，接入 Router / C2 / DSpark） | `VLLM_ASCEND_A5_OP_RACE=b` | **生产默认启用** |
| W5 | `torch.ops.vllm.a5_copy_mtp_hidden_rows` | `PyTorch / NPU-Native` 自定义 Op | 树投机性能攻关新增（防 ACLGraph 全量 `TensorMove`） | `VLLM_ASCEND_A5_FIX_MTP_COPY=1` | **生产默认启用** |
| W6 | `dsa_v41.py:_multistream_tree_preprocess_a5`（A1 双流重叠） | `PyTorch / NPU-Native` 编排改造 | 树投机性能攻关改造（树专属，补齐链式 `dsv4_dsa_overlap_stream()`） | `VLLM_ASCEND_A5_TREE_DSA_OVERLAP=1` | **生产默认启用** |
| W7 | `_A5_IDLE_DP_ATTN_SCALE` 静态零长度门控（Idle-DP） | `PyTorch / NPU-Native` 编排改造 | 树投机性能攻关改造（多 DP 专属，保持 FULL ACLGraph 静态拓扑） | `VLLM_ASCEND_A5_IDLE_DP_ZERO_ATTN=1` | **生产默认启用** |
| E1 | `mqsmla_wrap.py` V3 变体（4 级二进制回绕 `8w/4w/2w/w`） | `cannbot-dsl`（AIC/AIV） | 实验备选（`cmp≈16` 较 V2 慢 `+35.9 us/step`） | `VLLM_ASCEND_MQSMLA_WRAP_V3=1` | 默认关闭 |
| E2 | `vllm_ascend/ops/tree_race_a/kernels.py`（Race A 融合投影） | `TileLang` + `Triton` | 实验赛马备选（综合延迟与编译开销不如 Race B） | `VLLM_ASCEND_A5_OP_RACE=a` | 默认关闭 |

### 1.3 Wave 3A 性能攻关增量（有条件冻结配方 `dp4_wave3a_clean`，验收 `CONDITIONAL_PASS`）

Wave 3A 在 `dp4_wave2a_v2` 之上叠加 **5 项冻结启用项**（**源码默认均为 `0` 或空**，仅在 `dp4_wave3a_clean` 配方中显式开启），并保留 **3 项门控关闭 / 实验留档项**：

| 编号 | 算子 / 机制 | 实现框架 | 归类与影响范围 | 配方开关（源码默认） | 验收裁决 |
|---|---|---|---|---|---|
| **F1** | `dsa_v41.py` 跳过线性槽位与窗口元数据 | `PyTorch / 框架编排`（Metadata fast path） | 树投机性能攻关改造（纯 A5 树 decode 旁路） | `VLLM_ASCEND_A5_TREE_SKIP_LINEAR_METADATA=1`（默认 `0`） | **`FREEZE_ON*`** |
| **F2** | `full_graph.py` 编译化 `GraphMetadata` 更新计划与 `BS=1` `_stage_target` 展开 | `PyTorch / 框架编排`（Replay fast path） | 树投机性能攻关改造（图重放快路径） | `VLLM_ASCEND_A5_TREE_REPLAY_FASTPATH=1`（默认 `0`） | **`FREEZE_ON*`** |
| **A2** | `a5_packed_pages.py` + `dsa_v41.py:_a5_write_slots`（9 静态面缓存） | `Triton` + Host 静态缓存 | 树投机性能攻关改造（树专属，替代每层重复发射槽位核） | `VLLM_ASCEND_A5_TREE_REUSE_SCRATCH_SLOTS=1`（默认 `0`） | **`FREEZE_ON`** |
| **A1.1** | `topk_lse_v2.py`（`_bf16_lse_stage2_fused_scores`） | `Triton` | 树投机性能攻关增强（树专属，升级 W3 Stage2） | `VLLM_ASCEND_A5_TREE_LSE_NORM_FUSE=1`（默认 `0`） | **`FREEZE_ON`** |
| **B3** | `fused_compact_query.py` + `kv_layout.py` + `full_graph.py:TreeQueryGraph` | `Triton` | 树投机性能攻关新增（树专属新算子，替代基线 25 碎片化 PyTorch 搬运） | `VLLM_ASCEND_A5_TREE_POST_REJECT_FUSE=1`（默认 `0`） | **`FREEZE_ON`** |
| **B1** | `ascend_forward_context.py` + `platform.py` 状态缓存 MC2 mask | `PyTorch / 框架编排` | 门控关闭实验（无跨数据集稳定端到端收益） | `VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE={empty, 1, 0}`（默认空） | **`KEEP_OFF`** |
| **B2-TailZero** | `mqsmla_wrap.py` UB SIMD 尾列归零变体 | `cannbot-dsl`（AIC/AIV） | 门控关闭实验（Vector 流水竞争导致全链路变慢） | `VLLM_ASCEND_A5_MQSMLA_TAIL_ZERO=0`（默认 `0`） | **`KEEP_OFF`** |
| **A1.2** | `scoring.py` Markov 融合试验 | `PyTorch` | 实验留档（存在 `1-ULP` 差异，不满足 bit-exact） | `VLLM_ASCEND_A5_TREE_MARKOV_FUSE=0`（默认 `0`） | **`EXPERIMENTAL`** |

> \* **验收说明**：`F1`、`F2` 已获独立验收批准冻结进 Clean 组合配置，正式无条件签核须补齐 F1/F2 单卡精度与 F2 四卡生效独立证据（详见 3.2 节与第七节）。

### 1.4 Wave 4A 增量（`P0-1` + `P1-2`，`bbe9c21` → `a1d7bcd`）

Wave 4A 在 `dsv41_tree_a5` 分支 `bbe9c21` 之上新增 **2 笔提交**（源码默认均为 `0`，状态均为 `ENABLE_CONDITIONAL`）：

| 编号 / Commit | 改动规模 | 涉及算子 / 机制 | 实现框架 | 开关（源码默认） | 状态与核心效果 |
|---|---|---|---|---|---|
| **P0-1**（`7644c18`） | 5 文件，`+154/-23` | `chain_pack.py` + `a5_packed_pages.py` + `a5_joint_topk.py` + `indexer.py` + `dsa_v41.py`：请求有效性融合进打包索引与联合 TopK | `Triton` + `PyTorch / 框架编排` | `VLLM_ASCEND_A5_TREE_VALID_MASK=1`（默认 `0`） | **`ENABLE_CONDITIONAL`**；修复部分填充 DP rank 上陈旧索引重放并移除 2 个独立 mul 核；`BS=4` C1 L20-27 `MqsmlaKernel` `334–347 us` → `17.9–21.0 us`（~18×） |
| **P1-2**（`a1d7bcd`） | 2 文件，`+37/-11` | `ascend_forward_context.py` + `full_graph.py`：前缀打包图重放保留部分目标 MC2 mask | `PyTorch / 框架编排` | `VLLM_ASCEND_A5_MC2_PARTIAL_TARGET=1`（默认 `0`） | **`ENABLE_CONDITIONAL`**；在严格前缀有序不变量下传 `active_tokens = n_real * self.width`，防止 `VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE=0` 覆盖上游 `platform.py:714-717` 部分掩码 |

---

## 二、五大框架算子全景改动清单

### 2.1 `cannbot-dsl（AIC/AIV + AICPU）`

> 本轮最关键的框架分类纠偏：A5 外部 `ops.*` 算子包及本轮新增 `mqsmla_wrap.py` 均为 **`cannbot-dsl`**，绝非 `TileLang`。`ops.mixed_quant_sparse_flash_mla` 在 Wave 1–2 中已从“复用未改”升级为“**独立新增改造版（`mqsmla_wrap.py`）并默认启用**”。

| 序号 / ID | 模块 | 算子或函数 | 相对链式变化 | 实现要点与树侧改动 |
|---|---|---|---|---|
| **W1**（升级自基线 03） | 双 KV 稀疏注意力（**V2 默认**） | `vllm_ascend/ops/tree_race_b/mqsmla_wrap.py`（`MqsmlaKernelWrap___call__` / `mixed_quant_sparse_flash_mla`） | **树投机性能攻关新增/改造（`cannbot-dsl` AIC/AIV，双路径收益）** | 由 `VLLM_ASCEND_A5_MQSMLA_WRAP=1` 控制，通过 `vllm_ascend/ops/packaged_attention.py:_get_dsl_ops` 路由替换外部 `ops.mixed_quant_sparse_flash_mla`（对系统 `/usr/local/...` 零修改）。解决原生 `MqsmlaKernel` 在 `_addr_compute_local_side` / `_addr_compute_group_side` 对尾列直接 `vmin(..., last)` 重复读取最后一个有效索引导致的 L2/HBM bank 冲突：采用 4 步 `range_constexpr(4)` 向量减法回绕（`vge`/`vsub`/`vselect`）将尾列均匀分散至 `[0, width-1]` 合法已写区（避免越界读 `0xFF` 毒化内存）。通过 `compiled.save()` / `cannbot_dsl.load()` 预编译 4 个 `.so`（`cmp{0,1}_ol1_cl{0,1}_lse0_{local,local32}.so`，缓存于 `mqsmla_wrap_cache/`，加载 `0.016s`，`bit_exact=True, max_diff=0.00e+00`），树路径差值改善 **`-90.2%`**。树侧仍传入追加固定尾列的 `verify_bt[n_req, W+1]` 与 `ori_sparse_indices`/`cmp_sparse_indices`，置 `seqused_ori_kv=None`、`seqused_cmp_kv=None`。 |
| **E1**（实验备选） | 双 KV 稀疏注意力（V3 变体） | `vllm_ascend/ops/tree_race_b/mqsmla_wrap.py`（V3 分支） | 实验备选（默认关闭） | `VLLM_ASCEND_MQSMLA_WRAP_V3=1` 时启用，4 级二进制回绕 `8w/4w/2w/w`，预编译 `.so` 存于 `mqsmla_wrap_cache_v3/`。在 `cmp=8/12/20` 加速 `1.95x–3.17x`，但在真实 `cmp≈16` 区间较 V2 慢 `+35.9 us/step`，保留开关默认关闭。 |
| **B2-TailZero**（门控关闭） | 双 KV 稀疏注意力（UB SIMD 尾列归零） | `vllm_ascend/ops/tree_race_b/mqsmla_wrap.py`（TailZero 分支） | 门控关闭实验（`KEEP_OFF`，默认 `0`） | 开关 `VLLM_ASCEND_A5_MQSMLA_TAIL_ZERO=0`。尽管孤立 `cmp=16` 微测取得 `+3.77 ms` 收益，但在真实 `ori/cmp=64..128` 下因 Vector 流水竞争导致全链路 `827 -> 910 us`，裁决 `KEEP_OFF`。 |
| **W2**（升级自基线 04） | MLA 调度元数据（A5-2） | `ops.mixed_quant_sparse_flash_mla_metadata`（`cannbot-dsl` AICPU）+ `vllm_ascend/attention/dsa_v41.py:prewarm_a5_smla_metadata` / `_get_a5_static_smla_metadata` | **树投机性能攻关改造（算子本体未改，上层调用改造）** | 基线已于 `ops/packaged_attention.py`、`mixed_quant_attention.py:build_smla_metadata` 暴露并透传 `split_kv=False`，且 `_a5_smla_length_rows` 零初始化以防脏 HBM 规划越界 S2 tile 触发 Page Fault。本轮 `VLLM_ASCEND_STATIC_SMLA_META=1` 在 BS=1 下将 `split_kv=False` 的静态 `smla_meta` 于 `TreeTargetGraph.__init__` 预热 eager `forward()` 阶段永久缓存并持有 `(dummy_len, canonical_qsl, metadata)` 强引用，彻底移出 FULL ACLGraph，使 AI_CPU `_Z23_mqsmla_metadata_kernel` 从 **`3.1/step` 降至 `1.1/step`**（仅余 DFlash 1 次）。 |
| 基线 05 | 长上下文检索（QLI / QSLI） | `ops.quant_lightning_indexer`、`ops.quant_sparse_lightning_indexer`（`cannbot-dsl`） | 复用链式基线（上层新增 `select_tree_a5` 入口） | A5 原生 MXFP4 闪电索引器（Cube 原生 FP4 E2M1 + AIV ReLU/加权归约/流式 TopK）。`models/deepseek_v41/indexer.py:select_tree_a5` 将 `seqused_k` 严格限定为已提交历史前缀 `prefix_lens // ratio`，设 `mask_mode=0`、`cmp_residual_k=None`、**`return_value=True`**（链式无需返回分数），隔离未验收兄弟节点，供基线第 24 项与私有祖先联合重排。 |
| 基线 06 | 检索调度元数据 | `ops.quant_lightning_indexer_metadata`、`ops.quant_sparse_lightning_indexer_metadata`（`cannbot-dsl` AICPU） | 复用链式基线 | 生成 `int32[1024]` LI/LD 分核调度元数据。纯树解码跳过线性索引元数据，在 `select_tree_a5` 内按树边界 `cu_seqlens_q`、`seqused_k` 和 `mask_mode=0` 构造匹配树布局的调度参数。 |

### 2.2 `Triton`

| 序号 / ID | 模块 | 算子或函数 | 相对链式变化 | 功能与树侧改动 |
|---|---|---|---|---|
| **W3**（A4，替换基线 23 默认打分） | 候选选取（BF16 TopK + 在线 FP32 LSE） | `vllm_ascend/ops/triton/spec_decode/tree/topk_lse_v2.py`（`_bf16_lse_stage1`、`_bf16_lse_stage2`、`fast_logsumexp_triton`、`select_candidates_topk_lse_v2`） | **树投机性能攻关新增（Triton + CANN 原生 BF16 `aclnnTopkV2` 混合，树专属）** | 开关 `VLLM_ASCEND_TREE_TOPK_LSE_V2=1`，接入 `vllm_ascend/worker/v2/spec_decode/tree/scoring.py:select_candidates`（链式 `b0` 不走 `scoring.py`）。利用代数恒等式免去 `[M, 129280]` BF16→FP32 展开及 `~18 MB` `log_probs` 读写；直接对 BF16 执行 CANN 硬件 `VMRGSORT` `logits.topk(k)`，再由 48 核 2-stage Triton 在线 FP32 `logsumexp`（带 `-inf` 防 NaN 及按 `(device, stream, m, splits)` 隔离的静态 ACLGraph workspace）计算标量 `lse`，兼顾 `keep_origin_chain=False/True`（无需二次 `gather`）。实测 `M=1: 31.0→22.5 us (1.38x)`、`M=8: 56.1→38.5 us (1.46x)`，`LogSoftmaxV2` 清零，端到端净省 **`-79.9 us/step`**。 |
| **A1.1**（Wave 3A，增强 W3） | 候选选取（Stage2 LSE + Cast + Sub 融合） | `vllm_ascend/ops/triton/spec_decode/tree/topk_lse_v2.py`（`_bf16_lse_stage2_fused_scores`） | **树投机性能攻关增强（Triton，树专属，`FREEZE_ON`）** | 开关 `VLLM_ASCEND_A5_TREE_LSE_NORM_FUSE=1`（源码默认 `0`，Wave 3A Clean 显式开启）。将 Stage2 LSE 归约、BF16→FP32 Cast 与 `vals - lse` Sub 融合进单核 `_bf16_lse_stage2_fused_scores`，四卡实测 `0.0 -> 7.0 calls/step`（`16.1 us`），消除 14 个 Cast+Sub launches/step。单卡 `NPU 0`：`M=1` `22.55 -> 21.07 us`、`M=8` `39.22 -> 36.40 us`，预计 `-18.41 us/step`，`max_err=0.000e+00`，`keep_origin_chain=False/True` PASS。 |
| **A2**（Wave 3A，升级基线 11 调用） | **A5 私有槽位静态面复用** | `vllm_ascend/ops/triton/spec_decode/tree/a5_packed_pages.py` + `dsa_v41.py:_a5_write_slots` | **树投机性能攻关改造（Triton + Host 静态缓存，树专属，`FREEZE_ON`）** | 开关 `VLLM_ASCEND_A5_TREE_REUSE_SCRATCH_SLOTS=1`（源码默认 `0`，Wave 3A Clean 显式开启）。缓存全部 9 个静态 SWA/C1 平面的不可变 `(flat_slots, coords_2d)`，仅保留 3 个动态 C2 奇偶发射。单卡 `NPU 0`：`12 -> 3` launches，`61.83 -> 20.24 us`（`-41.59 us` 孤立测得），parity `A->B->A` NPUGraph replay 100% bit-exact PASS；四卡实测 `_build_a5_scratch_slots` `11.8 -> 2.9 calls/step`（`78.6 -> 21.2 us`，**`-57.4 us/step`**）。 |
| **B3**（Wave 3A，替换基线 25 碎片化搬运） | **融合拒绝后路径压紧** | `vllm_ascend/ops/triton/spec_decode/tree/fused_compact_query.py` + `kv_layout.py` + `full_graph.py:TreeQueryGraph`（`_fused_compact_plan_and_pos_kernel`、`_fused_compact_rows_inplace_kernel`、`_fused_compact_two_rows_kernel`） | **树投机性能攻关新增（Triton，树专属新算子，`FREEZE_ON`）** | 开关 `VLLM_ASCEND_A5_TREE_POST_REJECT_FUSE=1`（源码默认 `0`，Wave 3A Clean 显式开启）。`_fused_compact_plan_and_pos_kernel` 采用 1D per-request grid（`1.0 call/step`，`3.5 us`）；`_fused_compact_rows_inplace_kernel` 采用列分块 UB-staged 别名安全原地拷贝（`3.9 calls/step`，`17.0 us`），2-张量场景提供 `_fused_compact_two_rows_kernel` 快路径。替代 15+ 个碎片化 PyTorch 算子并彻底消除 `ScatterNdUpdate`（`4.9 -> 0.0`，`21.6 -> 0.0 us`）。单卡 `NPU 1`：`43.2 -> 14.6 us`（`2.95x`，`block_d=256`），9 项对抗测试（`all_accept`、`all_reject`、`non_contiguous`、`inplace_overlap`、`reverse_overlap`、`partial`、`inactive`、`multi_req`、`short_req`）+ 16 次动态输入 NPUGraph replay 100% bit-exact PASS。 |
| 基线 07 | 候选选取（历史可选） | `fast_topk_logsumexp_triton`、`fused_select_candidates`（`ops/triton/spec_decode/tree/fused_tree_ops.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，沿用树） | 由 `VLLM_TREE_P1_SCORE_MODE` 控制的历史可选融合打分核，默认关闭（当前生产主路径启用 W3 `topk_lse_v2.py`）。 |
| 基线 08 | 树剪枝与拓扑生成 | `prune_and_finalize_tree_layout_triton`（`ops/triton/spec_decode/tree/fused_layout.py`）；逐层展开 `expand_tree_level_fast`（`fused_layout.py` / `expand.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，沿用树） | 按累计路径分数将多层展开候选裁剪至 Budget（如 15/10/8 个非根节点），一次性产出 `parents`、`depths`、`ancestors`、`first_child`、`next_sibling` 及可见性信息。 |
| 基线 09 | 树输入准备 | `fused_tree_spec_prep_kernel`（`ops/triton/v2/spec_decode/fused_spec_prep.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，沿用树） | 单内核融合构造树验证所需的 `input_ids`、请求映射、逻辑位置与物理槽位，使同深度兄弟共享逻辑 RoPE 位置且互不冲突。 |
| 基线 10 | Engram 哈希 | `_engram_req_index_kernel`、`_hash_ids_kernel`、`tree_hash_ids`（`ops/triton/engram_hash.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，**修改本体**） | 保留 `_engram_req_index_kernel`；修改 `_hash_ids_kernel` 本体增加 `parents` / `tree_mode` 参数并新增 `tree_hash_ids` 入口，沿父链回溯（越过根后读历史），防止展平兄弟 token 混入 n-gram 哈希。 |
| 基线 11 | **A5 私有槽位生成** | `_build_a5_scratch_slots_kernel`（`ops/triton/spec_decode/tree/a5_packed_pages.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，**A5 专属**） | 按尾部物理 scratch 页号与行分区偏移（`lane_stride`）生成 `flat_slots`（int64）和 `coords_2d[N, 2]`（int32）；BS12 预留仅 ~10.1 MiB（较独享整页降幅 ~83%）；C2 非发射位置输出 `-1` 跳过写入。 |
| 基线 12（**Wave 4A `P0-1` 改造**） | **A5 固定尾列可见性索引** | `_build_a5_fixed_tail_indices_kernel`（`build_a5_tree_cmp_short_indices` C1/C2 与 SWA 回退）与 `_fixed_tail_rows_kernel`（`build_a5_tree_ori_indices` SWA，`a5_packed_pages.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，**A5 专属**；**Wave 4A `7644c18` 增强**） | 为 SWA（宽 128）与短上下文 CMP（宽 512，支持 C1/C2）生成稀疏逻辑索引：历史取 `[0, prefix)`，树祖先映射到固定尾列 `W * storage_bs + req_lane_offset + anc_local`，`max_kv // ratio <= 512` 时跳过 QLI/QSLI。**Wave 4A（`VLLM_ASCEND_A5_TREE_VALID_MASK=1`）**：为上述两核新增 `NumNodes, AttnScale, N_REQ, HAS_NUM_NODES, HAS_ATTN_SCALE` 参数，逐行计算 `valid = req_ok & (num_nodes[req] > 0) & (attn_scale != 0)`，以 `valid` 门控间接 `Ancestors` 的 `tl.load`，同时保持 `tl.store` mask 覆盖**全部物理行/列**并写出 `Lengths[row] = tl.where(valid, length, 0)` 与 `Indices = tl.where(valid & (pos < end), slot, -1)`；修复部分填充 DP rank 上旧 `start=0, depth=0` 在 `RATIO=1` SWA/C1 层产生 `end = 0+0+1 = 1` 导致陈旧索引重放的问题（此前 C1 L20-27 `MqsmlaKernel` 从 `18.5 us` 暴涨至 `334–347 us`）。 |
| 基线 13 | C2 树压缩 | `_pool_c2_tree_kernel`（`ops/triton/compressor/compressor_triton.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，沿用树） | 2:1 长程压缩层（C2）从只读历史环形缓冲与树祖先投影配对加权汇聚，验证期间不污染已提交历史。 |
| 基线 14 | C2 树提交 | `_commit_c2_tree_kernel`（`ops/triton/compressor/compressor_triton.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，沿用树） | 验收后按胜出路径与前缀长度写回 C2 奇偶环残余投影，落选分支零残留。 |
| 基线 15 | MXFP4 索引 K 写入 | `_write_mxfp4_indexer_cache_kernel`（`write_mxfp4_indexer_cache`，`ops/triton/quantize_mxfp4_indexer.py`） | 复用链式基线 | 量化索引 K 为 MXFP4（64 B/行）+ E8M0 scale（4 B/行）写入索引页。树侧改传尾部 scratch `coords_2d`（C2 非发射行为 `-1`），且**验证期不写 8 行折叠视图**。 |
| 基线 16 | MXFP4 索引 Q 量化 | `_quantize_mxfp4_indexer_kernel`（`quantize_mxfp4_indexer`，`ops/triton/quantize_mxfp4_indexer.py`） | 复用链式基线 | 将索引 Q 动态量化为 MXFP4 + E8M0 scale，为前缀 QLI/QSLI 与私有祖先联合打分提供一致量化口径。 |
| 基线 17（**Wave 4A `P0-1` 改造**） | **A5 MXFP4 反量化、祖先取行与联合 TopK 核** | `_dequant_mxfp4_rows_kernel`、`_gather_dequant_ancestors_kernel`、`_score_private_kernel`、`_merge_private_kernel`（`ops/triton/spec_decode/tree/a5_joint_topk.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，**A5 专属**；**Wave 4A `7644c18` 增强**） | 将量化 Q 及尾部 scratch 中每节点 `<= max_q` 个已发射私有祖先 MXFP4 K/scale 反量化为 FP32 并产出固定尾列逻辑槽位号。**Wave 4A（`VLLM_ASCEND_A5_TREE_VALID_MASK=1`）**：扩展 `_score_private_kernel`、`_merge_private_kernel` 及 `merge_a5_tree_indexer_topk` 的 PyTorch 回退路径，接入相同 `valid_req = (num_nodes[req] > 0) & (attn_scale != 0)` 门控，确保长上下文 C1/C2 路径对填充/dummy 请求同样输出 `length=0, selected=-1`。 |
| 基线 18 | 树拒绝采样 | `greedy_tree_reject_kernel`（`ops/triton/spec_decode/tree/greedy_reject.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，沿用树） | 沿 `first_child` / `next_sibling` 逐层比对草稿与目标采样 token，选出唯一接收路径、终点节点、接受长度与额外目标 token（支持 `t0` `argmax` 与非零温度 `categorical_sample`）。 |
| 基线 19 | **A5 打包私有行直拷提交** | `commit_packed_scratch_rows_direct`（`ops/triton/spec_decode/tree/node_commit.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，**A5 专属**） | 按 12 字段描述符字节流直拷 SWA（544 B）、CMP（320 B）、Index K（64 B）、Index scale（4 B）四平面回正式历史页，支持 eager 与 `TreePostGraph`。 |
| 基线 20 | **A5 获选索引坐标生成** | `build_accepted_index_slots_kernel`（`ops/triton/spec_decode/tree/node_commit.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，**A5 专属**） | 按 `winner`、祖先表、深度与页表生成固定形状 `[n_req * max_q, 2]` 已提交索引行坐标（未接收/非发射位填 `-1`），供 `TreePostGraph` 驱动折叠刷新。 |
| 基线 21 | 8 行折叠索引刷新 | `_fold_indexer_rows`（`fold_indexer_cache_rows`，`ops/triton/fold_indexer_cache.py`） | 复用链式基线 | 8 行 MXFP4 索引 K + scale 交织折叠为 544 B/组 QSLI 视图（`k_cache_folded`）。链式前向实时刷新；树侧改为**提交后（Post-Commit）增量刷新**。 |
| 辅助沿用 | 图提交 / KV 搬运辅助 | `graph_commit.py`、`kv_transport.py` | 树投机改造/新增（沿用树） | 配合树提交与接收路径状态搬运的 Triton 辅助模块（与基线第 25 项 `transport.py` 协同）。 |
| **E2**（实验备选） | Race A 备选 Triton 核 | `vllm_ascend/ops/tree_race_a/kernels.py`（`race_a_router_gate`、`race_a_c2_proj`、`race_a_fused_residual_cast`、`race_a_compact_ori_indices`） | 实验备选（默认关闭） | 仅 `VLLM_ASCEND_A5_OP_RACE=a` 时可选的 FP32 Split-K 投影与辅助融合核；主路径锁定 `OP_RACE=b` 不启用。 |

### 2.3 `TileLang`

| 部署域 | 启用数量 | 算子 / 文件 | 状态与说明 |
|---|---:|---|---|
| **生产主路径（`dp4_wave2a_v2`）** | **0** | 无 | A5 外部 `ops.*` 与我方 `mqsmla_wrap.py` 均基于 **`cannbot-dsl`**，非 TileLang。 |
| 实验赛马分支（`VLLM_ASCEND_A5_OP_RACE=a`） | 1 文件留档 | `vllm_ascend/ops/tree_race_a/kernels.py`（`_compile_tilelang`，`@tilelang.jit`） | 实现带补偿的 BF16 Cube + FP32 Vector 融合投影，用于 Router（`M x 5120 @ [384,5120]^T`）与 C2（`M x 5120 @ [1024,5120]^T`）赛马对比。因 Race B 原生 Ascend Cube HF32 在综合延迟与零编译部署上胜出，主路径锁定 `OP_RACE=b`，该分支仅保留对照、默认关闭。 |

### 2.4 `Ascend C（CANN / _C_ascend / aclnn）`

> **`csrc/` C++ 源码零改动，A5 主路径全部复用链式基线。**  
> **易混淆提示**：仓库 `csrc/` 内虽保留有面向 A3/历史分支的 Ascend C 源码（`compressor_tree_project`、`sparse_attn_sharedkv_tree`、`recurrent_gated_delta_rule_tree`、`sparse_flash_mla`、`quant_lightning_indexer_v2`），但在 **A5 DSV4.1 树投机主路径**中**并未调用**这些算子；A5 实际调用如下：

| 序号 / 类别 | 算子或接口 | 相对链式变化 | 功能与树侧调用调整 |
|---|---|---|---|
| 基线 01（`_C_ascend`） | `torch.ops._C_ascend.kv_compress_epilog_v2`（封装于 `models/deepseek_v41/mixed_quant_attention.py:write_attention_cache`） | 复用链式基线 | 动态量化并打包写入 A5 缓存：SWA 窗口层（`kind="win"`）为 MXFP8（544 B/行），长程压缩层（`kind="cmp"`）为 MXFP4（320 B/行）。Target 验证期改传基线第 11 项尾部行分区私有 scratch 槽位（C2 非发射位置 `-1` 跳过）；DSpark 草稿期按 SWA 层名查共享 KV 组映射避免错写。 |
| 基线 02（`device_op`） | `inplace_partial_rotary_mul`（`device/device_op.py:apply_partial_rotary_inplace`） | 复用链式基线 | 对 Q、KV 与索引 K 指定维度区间原地执行正/逆向部分 RoPE。树侧按树深度（`start + depth`，C2 压缩行 `start + depth - 1`）供 `cos/sin`，使同深度兄弟共享逻辑位置；单次双 KV MLA 后执行逆 RoPE。 |
| 通用 CANN/aclnn 骨干（基线外围） | `DynamicMxQuant`、`QuantBatchMatmulV3`、`TransposeQuantBatchMatMul` | 复用链式基线 | 共享 Q/KV 输入动态 MX 量化，以及 QKV / O / SharedExpert 量化矩阵乘（A1 编排下 `wq_a/wkv` 共享 `DynamicMxQuant`）。 |
| 通用 CANN/aclnn 骨干（基线外围） | `MoeGatingTopKHash`、`MoeDistributeDispatchV3`、`MoeDistributeCombineV3`、`GroupedMatmul`、`SwigluGroupQuant` | 复用链式基线 | MoE 门控 TopK 路由、EP4 All-to-All 分发/聚合、FP4 专家前向及副流重叠 `SharedExpert` 门控激活量化。 |
| 通用 CANN/aclnn 骨干（基线外围） | `aclnnTopkV2` | 复用链式基线（**W3 调用路径改造**） | 原树路径以 FP32 `LogSoftmaxV2 + TopKV2` 执行候选打分；A4（W3）改为直接对 BF16 调用硬件 `VMRGSORT` 的 `aclnnTopkV2`，消除 `LogSoftmaxV2`。 |
| 通用 CANN/aclnn 骨干（基线外围） | `MatMulV3` | 复用链式基线（**W4 作用域配置**） | 服务于 LMHead BF16 计算，以及 Race B（W4）受限作用域 HF32 的 Router / C2 / DSpark 线性投影。 |

### 2.5 `PyTorch / NPU-Native / 混合实现与框架级自定义 Op`

| 序号 / ID | 模块 | 算子或函数 | 相对链式变化 | 实现要点与树侧改动 |
|---|---|---|---|---|
| **W4**（Race B） | 受限作用域 HF32 投影 | `vllm_ascend/ops/tree_race_b/kernels.py`（`race_b_router_gate`、`race_b_c2_proj`、`race_b_dspark_linear`） | **树投机性能攻关新增（PyTorch / NPU-Native，双路径收益）** | 开关 `VLLM_ASCEND_A5_OP_RACE=b`，接入 `model.py`、`fused_moe.py`、`dsa_v41.py`。采用受限作用域（scoped）原生 Ascend Cube HF32 矩阵乘 + 预打包权重缓存（C2 合并两路投影权重为 `[1024, 5120]`），不全局修改 `allow_hf32`。同时服务 `b0` 与树路径，`b0/b15_k8` 分别降时 **`-11.9 / -15.7 ms/step`**。 |
| **W5** | MTP 隐藏态拷贝自定义 Op | `torch.ops.vllm.a5_copy_mtp_hidden_rows`（`vllm_ascend/models/deepseek_v41/model.py`） | **树投机性能攻关新增（PyTorch / NPU-Native 自定义 Op）** | 开关 `VLLM_ASCEND_A5_FIX_MTP_COPY=1`。注册自定义 Op 阻止图编译/ACLGraph 将 `self._mtp_hidden_buffer[:num_tokens].copy_(...)` 劣化为 `[8192, 20480]` 全量 `TensorMove`，净省 **`-413.5 us/step`**。 |
| **W6**（A1） | 树路径 Q/KV 双流重叠 | `dsa_v41.py:_multistream_tree_preprocess_a5` | **树投机性能攻关改造（PyTorch / NPU-Native 双流编排，树专属）** | 开关 `VLLM_ASCEND_A5_TREE_DSA_OVERLAP=1`。补齐链式 `b0` 已有的 `dsv4_dsa_overlap_stream()` 副流能力：Part 1 共享 `wq_a/wkv` 的 `DynamicMxQuant`；Part 2 主流 `q_norm + wq_b.quantize` 与副流 `wkv.matmul` 重叠；Part 3 主流 `wq_b.matmul + q_rope` 与副流 `kv_norm + kv_rope + write_attention_cache(win)` 重叠；于 `_a5_verify_table` 后通过 event 同步。副流重叠 **`505.9 us/step`**。 |
| **W7**（Idle-DP） | 空闲卡静态零长度门控 | `ascend_forward_context.py:_A5_IDLE_DP_ATTN_SCALE` + `apply_a5_idle_dp_zero_attn`（关联 `dsa_v41.py`、`mixed_quant_attention.py`、`full_graph.py`、`vllm` `model_runner.py` / `dflash/speculator.py`） | **树投机性能攻关改造（多 DP 专属）** | 开关 `VLLM_ASCEND_A5_IDLE_DP_ZERO_ATTN=1`。在 ACLGraph 捕获前外置 1-element 静态设备标量 `_A5_IDLE_DP_ATTN_SCALE`（活跃步写 `1`，空闲 dummy 步写 `0`），图内将 `ori_lengths / cmp_lengths` 与其相乘，保持静态图拓扑同时将空闲卡 `MqsmlaKernel` 从 **`4.37 ms` 压至 `0.22 ms/step`**。 |
| **F1**（Wave 3A） | 跳过线性槽位与窗口元数据 | `dsa_v41.py`（旁路 `_build_packed_cache_slot_mapping` 与 `_build_window_indices`） | **树投机性能攻关改造（框架 / Metadata 快路径，`FREEZE_ON*`）** | 开关 `VLLM_ASCEND_A5_TREE_SKIP_LINEAR_METADATA=1`（源码默认 `0`，Clean 显式开启）。纯 A5 树 decode 跳过线性 `_build_packed_cache_slot_mapping`（`12.3 -> 1.5 calls/step`，`68.0 -> 7.2 us`，48-step 窗口内仅余 1 个 prefill 步，decode 为 `0`，`-60.8 us`）与 `_build_window_indices`（`1.0 -> 0.0 calls/step`，`4.1 -> 0.2 us`，`-3.9 us`）。 |
| **F2**（Wave 3A） | 图重放元数据编译快路径 | `full_graph.py`（编译 `GraphMetadata` 更新计划 + 展开 `BS=1` `_stage_target`） | **树投机性能攻关改造（框架 / Replay 快路径，`FREEZE_ON*`）** | 开关 `VLLM_ASCEND_A5_TREE_REPLAY_FASTPATH=1`（源码默认 `0`，Clean 显式开启）。预编译 `GraphMetadata` 更新计划以消除每步 `is_dataclass()` 循环，并展开 `BS=1` `_stage_target`。已纳入 Clean 实测组合，待补独立生效及精度证据。 |
| **P0-1**（Wave 4A，`7644c18`） | 请求有效性直传与零拷贝别名 | `chain_pack.py`（`_PLAN["num_nodes"]`）+ `models/deepseek_v41/indexer.py:select_tree_a5` + `attention/dsa_v41.py:_forward_tree_a5` | **树投机性能攻关改造（框架编排，`ENABLE_CONDITIONAL`）** | 开关 `VLLM_ASCEND_A5_TREE_VALID_MASK=1`（默认 `0`）。`chain_pack.py` 在 `_PLAN` 增加零拷贝别名 `"num_nodes": layout["num_nodes"]`（指向每次重放由 `TreeTargetGraph._stage_target` 原地更新且对 `r >= n_real` 归零的图驻留 `topology["num_nodes"]`）；`dsa_v41.py:_forward_tree_a5` 将 `plan.get("num_nodes")` 与 `_valid_attn_scale` 直传 Triton 构造核并**移除 2 个独立逐元素 mul 核**（`_ori_lengths * _attn_scale`、`_cmp_lengths * _attn_scale`）；`indexer.py:select_tree_a5` 将 `num_nodes, attn_scale` 转发至短上下文 `build_a5_tree_cmp_short_indices` 与长上下文 `merge_a5_tree_indexer_topk`（为 ABI 安全保留 QLI/QSLI `seqused_k.clamp_min(1)` 不变）。 |
| **P1-2**（Wave 4A，`a1d7bcd`） | 前缀打包部分目标 MC2 掩码保留 | `ascend_forward_context.py:apply_a5_idle_dp_mc2_mask` + `full_graph.py:TreeTargetGraph.replay` | **树投机性能攻关改造（框架编排，`ENABLE_CONDITIONAL`）** | 开关 `VLLM_ASCEND_A5_MC2_PARTIAL_TARGET=1`（默认 `0`）。扩展 `apply_a5_idle_dp_mc2_mask(num_tokens, is_dummy, *, active_tokens=None)` 并将解析后的 `k` 纳入 `_A5_MC2_MASK_STATE` 缓存键；`TreeTargetGraph.replay` 在严格前缀有序不变量（`hidden_slice_ok`、连续均匀 `qsl_cpu`）下传入 `active_tokens = n_real * self.width`，避免 `VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE=0` 在部分填充 DP rank 上覆盖上游 `platform.py:714-717` 的部分掩码。 |
| **B1**（门控关闭） | 状态缓存 MC2 活跃掩码 | `ascend_forward_context.py` + `platform.py`（失效钩子） | 门控关闭实验（`KEEP_OFF`，默认空；部分目标掩码冲突已由 Wave 4A **`P1-2`** 修复） | 开关 `VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE={empty, 1, 0}`。`MC2=0` 时 `IDLE avg DispatchV3` 从 `2744.8 -> 2369.8 us`（`-375 us`），但 `GroupedMatmul` / `SwigluGroupQuant` 仍作用于静态缓冲区未缩减，端到端噪声级（`-2` 至 `-28 us`），裁决 `KEEP_OFF`。 |
| **A1.2**（实验留档） | Markov 融合试验 | `scoring.py` | 实验留档（`EXPERIMENTAL`，默认 `0`） | 开关 `VLLM_ASCEND_A5_TREE_MARKOV_FUSE=0`。存在 `1-ULP` 差异，不满足 bit-exact 门槛，默认关闭。 |
| 基线 22 | DSpark 草稿前向 | `compute_draft_logits`、`_project_shared_kv`（`models/deepseek_v41/dspark.py`、`worker/v2/spec_decode/tree/speculator.py`） | 复用链式基线（PyTorch） | 读辅助层配置、校验隐藏状态并按 SWA 层名绑定共享 KV 组，使同深度多分支共用一次草稿骨干前向。 |
| 基线 23 | Markov 校正与候选打分 | `markov_embed`、`markov_bias`、`log_softmax`、`topk`（`worker/v2/spec_decode/tree/scoring.py`、`builder.py`） | 复用链式基线（PyTorch；`log_softmax+topk` 已被 W3 替代） | 将前序 token 低秩 Markov 偏置叠加到草稿 logits，扩展为同深度多父节点并行打分；开启 `VLLM_ASCEND_TREE_TOPK_LSE_V2=1` 后由 W3 完成 `topk + lse`。 |
| 基线 24（**Wave 4A `P0-1` 改造**） | **A5 联合 TopK** | `merge_a5_tree_indexer_topk`（`ops/triton/spec_decode/tree/a5_joint_topk.py`：基线 17 Triton + PyTorch `bmm/relu/cat/topk/gather`） | 树投机改造/新增（`dsv41-a5-port` 基线，**A5 专属混合**；**Wave 4A `7644c18` 增强**） | 在长上下文层（`max_kv // ratio > 512`），合并已提交前缀 QLI/QSLI 512 个胜出分数与当前路径 `<= max_q` 个已发射私有祖先实时打分，直接输出固定尾列逻辑索引喂给 `mqsmla_wrap`。**Wave 4A（`VLLM_ASCEND_A5_TREE_VALID_MASK=1`）**：Triton 核 `_score_private_kernel` / `_merge_private_kernel` 与 PyTorch 回退路径均接入 `valid_req = (num_nodes[req] > 0) & (attn_scale != 0)` 门控，使填充/dummy 请求输出 `length=0, selected=-1`。 |
| 基线 25 | 下一轮状态重排 | `compact_tree_query_along_path`、`gather_tree_cache_rows`、`scatter_tree_cache_rows_`（`worker/v2/spec_decode/tree/transport.py`） | 树投机改造/新增（`dsv41-a5-port` 基线，沿用树混合；Wave 3A 中 `TreeQueryGraph` 路径已由 **B3** Triton 融合算子替代） | PyTorch 计算源/目标行索引，调用 Triton（含 `kv_transport.py`）或 `torch_npu` 将接收路径隐藏态、辅助特征与位置压紧恢复为线性前缀，避免原地别名覆盖；开启 `VLLM_ASCEND_A5_TREE_POST_REJECT_FUSE=1` 后由 **B3** 接管并消除 `ScatterNdUpdate`。 |

---

## 三、Wave 1–3A 核心新增/改造算子原理与实证收益摘要

### 3.1 核心算子机制与收益汇总

| 改造项 | 解决的根因瓶颈 | 核心机制 | 实证效果（冻结口径） |
|---|---|---|---|
| **W1 `mqsmla_wrap.py` V2** | 原生 `MqsmlaKernel` 对不足 128/64 tile 尾列执行 `vmin(..., last)` 反复读取末位索引，引发 L2/HBM bank 冲突 | 4 步 `range_constexpr(4)` 向量减法循环回绕（`vge`/`vsub`/`vselect`），把尾列均匀映射至 `[0, width-1]` 已写合法区；预编译 4 个 `.so`（`0.016s` 加载）零修改替代外部算子 | `bit_exact=True, max_diff=0.00e+00`；树路径差值 **`-90.2%`** |
| **W2 A5-2 静态 `smla_meta`** | BS=1 下每步 ACLGraph 内重复发射 AICPU 元数据规划核 | 预热 eager 阶段永久缓存 `(dummy_len, canonical_qsl, metadata)` 强引用并移出 FULL ACLGraph | `_Z23_mqsmla_metadata_kernel`: **`3.1/step → 1.1/step`** |
| **W3 A4 `topk_lse_v2.py`** | 原路径把 `[M, 129280]` BF16 转 FP32 并写回/重读 `log_probs`（~18 MB 流量） | \(\mathrm{TopK}(\log\mathrm{softmax}(x), k) \equiv (\mathrm{TopK}(x, k).\mathrm{values} - \mathrm{logsumexp}(x),\, \mathrm{TopK}(x, k).\mathrm{indices})\)；硬件 BF16 `topk` + 48 核 2-stage Triton 在线 FP32 `lse` | `M=1: 31.0→22.5 us (1.38x)`、`M=8: 56.1→38.5 us (1.46x)`；端到端 **`-79.9 us/step`**，`LogSoftmaxV2` 清零 |
| **W4 Race B HF32** | Router / C2 / DSpark 投影在 BF16/FP32 路径下计算开销显著 | 受限作用域 Ascend Cube HF32 + 预打包权重缓存（C2 合并 `[1024, 5120]`），不污染全局 `allow_hf32` | `b0/b15_k8`: **`-11.9 / -15.7 ms/step`** |
| **W5 `a5_copy_mtp_hidden_rows`** | ACLGraph/图编译将切片拷贝劣化为 `[8192, 20480]` 全量 `TensorMove` | 注册自定义 Op 隔离图编译器重写 | 净省 **`-413.5 us/step`** |
| **W6 A1 `_multistream_tree_preprocess_a5`** | 树路径此前缺失链式 `b0` 已有的 Q/KV 副流重叠 | 共享 `DynamicMxQuant` 后将 `wq_b` 主流与 `wkv / kv_norm / kv_rope / write_attention_cache(win)` 副流重叠，event 同步 | 副流重叠 **`505.9 us/step`** |
| **W7 Idle-DP 零长度门控** | 多 DP 不均衡时，空闲卡 dummy 步在 FULL ACLGraph 内仍执行满载注意力 | 图外 1-element 静态设备标量 `_A5_IDLE_DP_ATTN_SCALE`（活跃 `1` / 空闲 `0`）与 `ori_lengths / cmp_lengths` 相乘 | 空闲卡 `MqsmlaKernel`: **`4.37 ms → 0.22 ms/step`** |
| **A1.1 `_bf16_lse_stage2_fused_scores`** | W3 Stage2 LSE 归约后仍额外发射 14 次 BF16→FP32 Cast + `vals - lse` Sub | 单 Triton 内核融合 Stage2 LSE 归约 + BF16→FP32 Cast + `vals - lse` Sub（`VLLM_ASCEND_A5_TREE_LSE_NORM_FUSE=1`） | `7.0 calls/step`（`16.1 us`），消除 14 Cast+Sub launches/step；单卡 `M=1` `22.55 -> 21.07 us`、`M=8` `39.22 -> 36.40 us`，预计 **`-18.41 us/step`**，`max_err=0.000e+00` |
| **A2 9 静态面槽位缓存** | 每层重复调用 `_build_a5_scratch_slots` 生成不可变的静态 SWA/C1 私有槽位 | Host 侧缓存 9 个静态 SWA/C1 平面的 `(flat_slots, coords_2d)`，仅保留 3 个动态 C2 parity 发射（`VLLM_ASCEND_A5_TREE_REUSE_SCRATCH_SLOTS=1`） | 单卡 `12 -> 3` launches，`61.83 -> 20.24 us`（`-41.59 us`）；四卡 `11.8 -> 2.9 calls/step`，`78.6 -> 21.2 us/step`（**`-57.4 us/step`**）；`A->B->A` NPUGraph replay 100% bit-exact |
| **B3 `fused_compact_query.py`** | 拒绝后状态压紧分散为 15+ 个 PyTorch 小算子并触发 `ScatterNdUpdate` | `_fused_compact_plan_and_pos_kernel`（1D per-request grid）+ `_fused_compact_rows_inplace_kernel`（列分块 UB-staged 别名安全原地拷贝，2-张量快路径 `_fused_compact_two_rows_kernel`）（`VLLM_ASCEND_A5_TREE_POST_REJECT_FUSE=1`） | 单卡 `43.2 -> 14.6 us`（**`2.95x`**，`block_d=256`）；四卡 `plan` `1.0`（`3.5 us`）+ `rows_inplace` `3.9`（`17.0 us`），`ScatterNdUpdate` **`4.9 -> 0.0`**（`21.6 -> 0.0 us`）；9 对抗用例 + 16 动态 NPUGraph replays 100% bit-exact |
| **F1 跳过线性元数据** | 纯 A5 树 decode 仍调用线性槽位映射与窗口索引构造 | `VLLM_ASCEND_A5_TREE_SKIP_LINEAR_METADATA=1` 在纯树 decode 旁路线性元数据 | `_build_packed_cache_slot_mapping`: `12.3 -> 1.5 calls/step`（`68.0 -> 7.2 us`，decode 为 `0`，**`-60.8 us`**）；`_build_window_indices`: `1.0 -> 0.0 calls/step`（`4.1 -> 0.2 us`，**`-3.9 us`**） |
| **F2 图重放快路径** | 每步 `GraphMetadata.update` 含 `is_dataclass()` 循环且 `BS=1` `_stage_target` 未展开 | `VLLM_ASCEND_A5_TREE_REPLAY_FASTPATH=1` 编译更新计划并展开 `BS=1` `_stage_target` | 纳入 `dp4_wave3a_clean` 实测组合（`FREEZE_ON*`，待补独立证据） |

### 3.2 Wave 3A Clean 四卡端到端实测与独立验收摘要

> 测试拓扑：`root@195.121.25.9:22/dsv41_tree_tyz`，Ascend 950DT（`Ascend950DT_9582`, 96 GB HBM），`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`，`TP=1 / DP4 / EP4`，`ENABLE_CPU_BINDING=true`，`MULTISTREAM_OVERLAP=true`，`ASYNC_SCHEDULING=1`，`IDLE_DP_ZERO_ATTN=1`，`FIX_MTP_COPY=1`，`MQSMLA_WRAP=1`，`TREE_DSA_OVERLAP=1`，`TREE_TOPK_LSE_V2=1`，`STATIC_SMLA_META=1`；`32/32` Requests `0` Failures（256/256 tokens）。

| Suite | Config | Dataset | `step_ms` | `ITL_avg / p50` | `E2EL` | L28 AL | `R_step` vs `b0` | A3 TPOT | A3 TPOT vs `b0` |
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
| **Wave 3A Clean** | `b10_k6` | Prose | `12.432` | `12.30 / 12.40` | `2856.6` | `1.209` | **`1.0917x`** | `2.311 ms` | **`-6.11%`** |
| **Wave 3A Clean** | `b10_k6` | GSM8K | `12.316` | `12.20 / 12.30` | `2787.2` | `1.216` | **`1.1043x`** | `2.272 ms` | **`-4.71%`** |
| **Wave 3A Clean** | `b15_k8` | Prose | **`13.162`** | `13.10 / 13.10` | `3331.3` | `1.088` | **`1.1558x`** | `2.324 ms` | **`-5.57%`** |
| **Wave 3A Clean** | `b15_k8` | GSM8K | **`13.021`** | `12.90 / 13.00` | `2816.4` | `1.263` | **`1.1675x`** | `2.294 ms` | **`-3.82%`** |
| **Wave 3 + MC2=1** | `b0` | Prose/GSM8K | `11.416 / 11.176` | `11.30 / 11.10` | `3078 / 2883` | `1.027 / 1.055` | `1.0000x` | `2.467 / 2.390` | `0.00%` |
| **Wave 3 + MC2=1** | `b15_k8` | Prose/GSM8K | `13.157 / 13.039` | `13.00 / 12.90` | `3328 / 3155` | `1.088 / 1.122` | `1.1525x / 1.1667x` | `2.323 / 2.297` | `-5.83% / -3.88%` |
| **Wave 3 + MC2=0** | `b0` | Prose/GSM8K | `11.371 / 11.155` | `11.30 / 11.10` | `2999 / 2802` | `1.040 / 1.085` | `1.0000x` | `2.458 / 2.385` | `0.00%` |
| **Wave 3 + MC2=0** | `b15_k8` | Prose/GSM8K | `13.160 / 12.993` | `13.10 / 12.90` | `3372 / 2954` | `1.066 / 1.193` | `1.1573x / 1.1648x` | `2.324 / 2.289` | `-5.44% / -4.04%` |

- **活跃卡 Profile 总体收益（`W2A_v2 b15 -> W3A_clean b15`）**：`total_kernels/step` 从 `1667.1 -> 1601.2`（**`-65.9` kernel launches/step**）。
- **独立验收结论（[06_wave3_acceptance_verdict.md](file:///d:/Gemini-WorkSpace/DSV4.1%E6%A0%91%E6%8A%95%E6%9C%BAA5/wave3_handoff/06_wave3_acceptance_verdict.md)）**：工程验收 **`CONDITIONAL_PASS`**（G1 `b0` 回退 Prose `+0.053%`、GSM8K `-0.107%` **PASS**；G2/G3 **CONDITIONAL**，待补 F1/F2 单卡精度、F2 四卡生效、FULL Graph 捕获回放日志及新增开关默认值清单）；Stretch Target（`<=12.5ms` 且 `R<=1.14x`）为 **`MISS`**（`b15_k8` 距 `12.5ms` 为 Prose **`662μs`** / GSM8K **`521μs`**，距 `R<=1.14x` 需降 `180μs` / `307μs`）。推荐树规格为 **`b10_k6`**（双数据集 A3 TPOT 收益最佳，**`-6.11% / -4.71%`**）。
- **输出一致性与剩余结构性开销**：`b0` Prose/GSM8K `4/4` exact vs Wave 2A v2；`b15_k8` Prose `3/4` exact（`w3==mc2_1: 4/4`）；`b15_k8` GSM8K `1/4` exact（L28 截断模型近并列 argmax + EP4 归约非确定性，`mc2_1` 与 `mc2_0` 间亦存在），所有配置 L28 AL >= Wave 2A v2。`b15_k8 - b0` 剩余增量 Prose 为 `13,162 - 11,388 = 1,774μs`（由 `1,957μs` 消除 `9.35%`）、GSM8K 为 `13,021 - 11,153 = 1,868μs`（由 `2,059μs` 消除 `9.28%`）；证据包指向静态 EP4 MoE 缓冲计算（`+1.1 ms`）+ `MQSMLA`（`+255 us`）+ `TreeBuild`（`+280 us`），独立验收保留意见指出尚缺 `b0/b15` 同口径关键路径差分，暂不将该增量认定为理论下限。

### 3.3 Wave 4A（`P0-1` + `P1-2`）实证收益、多流架构与 CANN 2.13 ABI 发现

1. **`P0-1`（`7644c18`, 5 files, `+154/-23`, `VLLM_ASCEND_A5_TREE_VALID_MASK=1`）**：
   - 根因：部分填充 DP rank 上，`start=0, depth=0` 在 `RATIO=1` SWA/C1 层产生 `end = 0+0+1 = 1`，导致重放时写入陈旧索引，`MqsmlaKernel` C1 L20-27 耗时从 `18.5 us` 暴涨至 `334–347 us`。
   - 修复：以零拷贝 `_PLAN["num_nodes"]` 别名配合 `_valid_attn_scale` 融合进 `a5_packed_pages.py` 与 `a5_joint_topk.py`，覆盖全部物理行/列的 `tl.store` mask 将无效请求置 `length=0, index=-1`（并移除 `dsa_v41.py:_forward_tree_a5` 中 2 个独立 mul 核；`indexer.py:select_tree_a5` 保持 QLI/QSLI `seqused_k.clamp_min(1)` 不变以保证 ABI 安全）。
2. **`P1-2`（`a1d7bcd`, 2 files, `+37/-11`, `VLLM_ASCEND_A5_MC2_PARTIAL_TARGET=1`）**：
   - 在 `TreeTargetGraph.replay` 满足严格前缀有序不变量（`hidden_slice_ok`、连续均匀 `qsl_cpu`）时向 `apply_a5_idle_dp_mc2_mask` 传入 `active_tokens = n_real * self.width`，并将解析后的 `k` 计入 `_A5_MC2_MASK_STATE` 缓存键，防止 `VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE=0` 覆盖上游 `platform.py:714-717` 的部分掩码。
3. **验证性能收益（数据锁定）**：

| 场景 | 指标 | 改动前 | Wave 4A 改动后 | 变化 |
|---|---|---:|---:|---:|
| **`BS=4` 部分填充 rank** | `MqsmlaKernel` 总计 | `3,600–4,061 us` | `725–755 us` | 大幅收窄 |
| **`BS=4` 部分填充 rank** | C1 L20-27 `MqsmlaKernel` | `334–347 us` | `17.9–21.0 us` | **`~18×` 加速** |
| **`BS=4` timed** | ITL p50 | `20.5 ms` | `18.0 ms` | **`-12.2%`** |
| **`BS=4` timed** | TPOT p50 | `17.2 ms` | `15.3 ms` | **`-11.0%`** |
| **`BS=8` (`gear=3`)** | 尾部 / 部分填充 `MqsmlaKernel` | `4,189 us`（Wave 3A tail） | `<= 1,288 us` max（稳态 `743–798 us`） | 尾刺显著消除 |

4. **`BS=8` Profiling 实证的多流执行架构**：
   - `Stream 196`：主前向路径（Target Attention、MoE `GMM1`/`Combine` 等）。
   - `Stream 193`：`SharedExpert` 计算流，与 `GMM1` 并行重叠。
   - `Stream 263`：DFlash 建树（tree-build）流。
   - `Stream 270`：3 层草稿模型（3-layer draft model）前向流。
5. **CANN 2.13 ABI 发现（顺延至 Wave 4B）**：`npu_grouped_matmul_swiglu_quant_v2` 拒绝 W4A8 MXFP4 `Float8_e4m3fn` 输入类型，相关融合改造顺延至 Wave 4B。

---

## 四、相对 A3（`DSV4.1算子需求.md`）的淘汰与替换对照

| A3 树投机算子 | A5 现状 | 原因 / 替代方案 |
|---|---|---|
| `gather_tree_rows_fast` | **淘汰** | A3 BS12 每层需重排 ~120 MiB BF16 临时页；A5 采用尾部行分区私有页 + 固定尾列页表零拷贝读取。 |
| `_pack_swa_long_indices`、`_lse_merge`、`lse_merge_and_inv_rope_triton` | **淘汰** | A5 `mqsmla_wrap.py` / `ops.mixed_quant_sparse_flash_mla` 单次原生完成 SWA + CMP 双 KV 注意力。 |
| `o3.py`（`joint`）、`o1_private.py`（O1/O2） | **未启用** | 面向 A3 BF16 布局的特化算子，A5 统一走零拷贝打包路径。 |
| `build_tree_swa_indices_triton`、`build_tree_cmp_short_indices_triton` | **替换** | 替换为基线第 12 项 `_build_a5_fixed_tail_indices_kernel`（固定尾列逻辑地址）。 |
| `gather_indexer_kv_and_scale_triton`、`_post`（INT8 `fast_joint_topk.py`） | **替换** | 替换为基线第 17/24 项 MXFP4 `a5_joint_topk.py`（`merge_a5_tree_indexer_topk`）。 |
| `commit_node_rows_direct` | **替换** | 替换为基线第 19/20 项 `commit_packed_scratch_rows_direct` + `build_accepted_index_slots_kernel` + 第 21 项 `fold_indexer_cache_rows`。 |
| `npu_scatter_nd_update_sk`、`npu_dynamic_quant`、`_quantize_indexer_query_kernel`、`npu_quant_lightning_indexer_v3`、`npu_sparse_flash_mla` | **替换（平台原生）** | 对应 A5 原生 `kv_compress_epilog_v2`、`quantize_mxfp4_indexer`、`write_mxfp4_indexer_cache`、`ops.quant_(sparse_)lightning_indexer`、`mqsmla_wrap.py`（替代外部 `ops.mixed_quant_sparse_flash_mla`）。 |

---

## 五、DSV4.1 Ascend A5 树投机完整前向执行流程

### 5.1 全局 4 阶段端到端架构图（Wave 3A Clean + Wave 4A `P0-1 / P1-2`）

```mermaid
flowchart TD
    S0["上一轮树拓扑 (parents, depths, ancestors, first_child, next_sibling, _PLAN.num_nodes 零拷贝别名)"] --> S1A["Stage 1: fused_tree_spec_prep_kernel (Triton)"]
    S1A --> S1B["Engram tree_hash_ids 父链回溯 (Triton 修改本体)"]
    S1B --> S1B2["F1 Pre-Graph 旁路: 纯树 decode 跳过线性 slot_mapping 与 window_indices"]
    S1B2 --> S1C["F2 编译化 GraphMetadata.update 与展开 BS=1 _stage_target (r>=n_real 的 num_nodes 归零)"]
    S1C --> S1D["apply_a5_idle_dp_zero_attn 写 _A5_IDLE_DP_ATTN_SCALE + P1-2 apply_a5_idle_dp_mc2_mask(active_tokens=n_real*width)"]
    S1D --> S2A["Stage 2: TreeTargetGraph FULL ACLGraph 重放 (Stream 196 主路径 / Stream 193 SharedExpert 重叠 GMM1, A2 复用 9 静态面, P0-1 融合有效性门控)"]
    S2A --> S2B["末层 a5_copy_mtp_hidden_rows (FIX_MTP_COPY=1)"]
    S2B --> S2C["LMHead BF16 MatMulV3 输出 [W, 129280] logits"]
    S2C --> S3A["Stage 3: TreePostGraph - greedy_tree_reject_kernel (Triton)"]
    S3A --> S3B["commit_packed_scratch_rows_direct 直拷 4 平面 (544B/320B/64B/4B)"]
    S3B --> S3C["build_accepted_index_slots_kernel + fold_indexer_cache_rows 增量折叠"]
    S3C --> S3D["_commit_c2_tree_kernel 写回 C2 奇偶环"]
    S3D --> S3E["B3 TreeQueryGraph 融合压紧: _fused_compact_plan_and_pos_kernel + _fused_compact_rows_inplace_kernel (2-tensor 快路径 _fused_compact_two_rows_kernel)"]
    S3E --> S4A["Stage 4 (Stream 270 3层草稿模型): DSpark compute_draft_logits + race_b_dspark_linear + 共享 SWA KV"]
    S4A --> S4B["多父节点 MarkovScorer 校正"]
    S4B --> S4C["A4+A1.1 select_candidates_topk_lse_v2 (BF16 aclnnTopkV2 + _bf16_lse_stage2_fused_scores 融合 Cast+Sub)"]
    S4C --> S4D["Stream 263 DFlash tree-build: expand_tree_level_fast 逐层展开 (深度 1..7)"]
    S4D --> S4E["prune_and_finalize_tree_layout_triton 按 Budget 剪枝并输出新树拓扑"]
    S4E --> S0
```

### 5.2 Target Verify 单层内部双流重叠与双 KV 细粒度流程图

```mermaid
flowchart TD
    IN["层输入 Hidden States + _a5_verify_table + _PLAN.num_nodes + _valid_attn_scale (F1 已跳过线性元数据)"] --> NORM["Input RMSNorm"]
    NORM --> SLOTS["A2 _a5_write_slots: 9 个静态 SWA/C1 面复用缓存, 仅 3 次动态 C2 parity 发射 _build_a5_scratch_slots_kernel"]
    NORM --> P1["A1 Part 1: 共享 wq_a/wkv 的 DynamicMxQuant"]
    P1 --> MAIN2["主流 Part 2 (Stream 196): q_norm + wq_b.quantize"]
    P1 --> AUX2["副流 Part 2 (dsv4_dsa_overlap_stream): wkv.matmul"]
    MAIN2 --> MAIN3["主流 Part 3: wq_b.matmul + q_rope (inplace_partial_rotary_mul)"]
    AUX2 --> AUX3["副流 Part 3: kv_norm + kv_rope + kv_compress_epilog_v2(win) 写尾部 Scratch"]
    SLOTS --> AUX3
    MAIN3 --> SYNC["Event 同步点 (_a5_verify_table 后)"]
    AUX3 --> SYNC
    SYNC --> SWAIDX["P0-1: _fixed_tail_rows_kernel / _build_a5_fixed_tail_indices_kernel 生成 ori_sparse_indices (融合 valid_req, 无效行 length=0 / slot=-1)"]
    SYNC --> IS_CMP{"是否为长上下文层 (C1/C2)?"}
    IS_CMP -->|"否 (仅 SWA)"| META
    IS_CMP -->|"是 (C1/C2)"| C2["race_b_c2_proj (HF32) + _pool_c2_tree_kernel (C2) + kv_compress_epilog_v2(cmp)"]
    C2 --> IDXW["_write_mxfp4_indexer_cache_kernel 写尾部 Scratch (不写折叠视图)"]
    IDXW --> LONG{"max_kv // ratio > 512?"}
    LONG -->|"否 (短上下文)"| CMPSHORT["P0-1: build_a5_tree_cmp_short_indices 跳过 QLI/QSLI (融合 valid_req)"]
    LONG -->|"是 (长上下文)"| SEL["select_tree_a5: quantize_mxfp4_indexer + QLI/QSLI (mask_mode=0, return_value=True, seqused_k.clamp_min(1))"]
    SEL --> JTOPK["P0-1: merge_a5_tree_indexer_topk (_score/_merge_private_kernel 融合 valid_req, 无效行 length=0 / selected=-1)"]
    SWAIDX --> META["A5-2 静态缓存 smla_meta (BS=1 移出图内); VALID_MASK=1 时已移除 2 个独立 lengths*attn_scale mul 核"]
    CMPSHORT --> META
    JTOPK --> META
    META --> MQSMLA["mqsmla_wrap.py (cannbot-dsl V2 尾列回绕, TailZero=0) 单次双 KV 稀疏 Flash MLA"]
    MQSMLA --> INVROPE["inplace_partial_rotary_mul 逆 RoPE + o_proj (QuantBatchMatmulV3)"]
    INVROPE --> GATE["MoE: race_b_router_gate (HF32) + MoeGatingTopKHash"]
    GATE --> DISP["EP4 MoeDistributeDispatchV3"]
    DISP --> EXP_MAIN["Stream 196 主流: FP4 专家 GroupedMatmul (GMM1)"]
    DISP --> EXP_AUX["Stream 193 副流: SharedExpert SwigluGroupQuant + QuantBatchMatmulV3 (重叠 GMM1)"]
    EXP_MAIN --> COMB["EP4 MoeDistributeCombineV3"]
    EXP_AUX --> COMB
    COMB --> OUT["层输出 Hidden States (进入下一层)"]
```

### 5.3 四大阶段逐步算子映射表

#### Stage 1：树输入准备与多 DP 同步

| 步骤 | 输入 → 输出形态 | 调用算子 / 机制与框架 | 为何需要它 | 相比链式 `b0` 的区别 |
|---|---|---|---|---|
| 1.1 树输入打包 | 树拓扑 + 候选 token → `input_ids [W]`、请求映射、逻辑位置、槽位（`W = 1 + budget`） | `fused_tree_spec_prep_kernel`（`Triton`，基线 09） | 单核融合完成树节点展平与物理槽位映射 | 链式按线性顺序递增位置；树侧使同深度兄弟共享逻辑 RoPE 位置且互不冲突 |
| 1.2 Engram 哈希 | `input_ids` + `parents` + 历史窗口 → n-gram 哈希 ID | `tree_hash_ids` / `_hash_ids_kernel` + `_engram_req_index_kernel`（`Triton`，基线 10 修改本体） | 驱动外部记忆查表 | 链式沿连续历史取窗；树侧沿 `parents` 父链回溯越过根再读历史，防止兄弟混入 |
| 1.2b Pre-Graph 线性元数据旁路 | 纯 A5 树 decode → 跳过线性槽位与窗口索引 | `dsa_v41.py`（框架快路径，**F1** `VLLM_ASCEND_A5_TREE_SKIP_LINEAR_METADATA=1`） | 消除纯树 decode 上冗余的线性元数据核发射 | `_build_packed_cache_slot_mapping` `12.3 -> 1.5 calls/step`（decode 为 `0`，`-60.8 us`）；`_build_window_indices` `1.0 -> 0.0`（`-3.9 us`） |
| 1.3 图元数据刷新 | 动态页表与位置 → `GraphMetadata`（静态图槽位）+ 零拷贝 `topology["num_nodes"]` | `GraphMetadata.update` 编译快路径 + 展开 `BS=1` `_stage_target`（**F2** `VLLM_ASCEND_A5_TREE_REPLAY_FASTPATH=1`）+ `chain_pack.py` `_PLAN["num_nodes"]`（**P0-1** `7644c18`） | 消除每步 `is_dataclass()` 循环，每次重放将填充槽位 `r >= n_real` 的 `num_nodes` 原地归零供图内 Triton 核直接读取 | A5 树路径将每步拷贝裁剪至仅 `block_table + cos/sin`，并零拷贝传递请求有效性状态 |
| 1.4 空闲 DP 与部分目标 MC2 门控 | 活跃标记（0/1）+ `active_tokens` → `_A5_IDLE_DP_ATTN_SCALE` `[1]` 与 MC2 mask | `apply_a5_idle_dp_zero_attn`（**W7**）+ `apply_a5_idle_dp_mc2_mask(num_tokens, is_dummy, *, active_tokens=n_real*self.width)`（**P1-2** `a1d7bcd`） | 多 DP 不均衡时屏蔽空闲卡 dummy 步满载注意力，并在前缀有序不变量下保护部分填充 DP rank 的上游 MC2 mask | 空闲卡注意力由 `4.37 ms` 降至 `0.22 ms/step`；`P1-2` 防止 `MC2_ACTIVE=0` 覆盖 `platform.py:714-717` 部分掩码 |

#### Stage 2：Target Model 28 层树验证前向（`TreeTargetGraph` FULL ACLGraph 重放）

| 步骤 | 输入 → 输出形态 | 调用算子 / 机制与框架 | 为何需要它 | 相比链式 `b0` 的区别 |
|---|---|---|---|---|
| 2.1 RMSNorm 与私有槽位 | Hidden `[W, H]` + 尾部 scratch 页号 → `flat_slots [N]`（int64）、`coords_2d [N, 2]`（int32） | Input RMSNorm + `a5_packed_pages.py` / `dsa_v41.py:_a5_write_slots`（**A2** `VLLM_ASCEND_A5_TREE_REUSE_SCRATCH_SLOTS=1` + 基线 11 `_build_a5_scratch_slots_kernel`） | 缓存 9 个静态 SWA/C1 平面不可变槽位，仅保留 3 次动态 C2 parity 发射 | 链式直接写正式历史页；树侧由 `11.8 -> 2.9 calls/step`（`78.6 -> 21.2 us`，`-57.4 us/step`） |
| 2.2 A1 Q/KV 双流预处理与 SWA 写入 | 归一化 Hidden → 旋转后 `Q` + 尾部 scratch SWA MXFP8（544 B/行） | `_multistream_tree_preprocess_a5`（`PyTorch` 双流编排，**W6**）+ `DynamicMxQuant` / `QuantBatchMatmulV3`（`Ascend C`）+ `inplace_partial_rotary_mul`（`Ascend C`，基线 02）+ `kv_compress_epilog_v2(win)`（`Ascend C`，基线 01） | Part 1 共享 `wq_a/wkv` 量化；Part 2/3 将 `wq_b` 与 `wkv / kv_norm / kv_rope / win cache` 重叠，并在 `_a5_verify_table` 后 event 同步 | 补齐链式 `b0` 已有的 `dsv4_dsa_overlap_stream()` 副流能力（副流重叠 `505.9 us/step`）；`cos/sin` 取树深度 `start + depth` |
| 2.3 SWA 可见性索引与验证页表 | `prefix_lens`、`ancestors`、`num_nodes`、`attn_scale` → `ori_sparse_indices`（宽 128）、`verify_bt[n_req, W+1]` | `_fixed_tail_rows_kernel` / `_build_a5_fixed_tail_indices_kernel`（`Triton`，基线 12 + **P0-1** `7644c18`） | 将树祖先映射到固定尾列逻辑地址 `W * storage_bs + req_lane_offset + anc_local`，隔离兄弟与其他请求；`VALID_MASK=1` 时融合 `valid` 门控将无效请求置 `length=0, index=-1` | 链式无固定尾列逻辑页表；修复部分填充 DP rank 陈旧索引重放（避免 `end=0+0+1=1` 触发 C1 L20-27 暴涨） |
| 2.4 C1/C2 压缩与索引 K 写入（长上下文层） | 投影输入 → CMP MXFP4（320 B/行）+ Index K（64 B）/ scale（4 B）写尾部 scratch | `race_b_c2_proj`（`PyTorch / NPU-Native` HF32，**W4**）+ `_pool_c2_tree_kernel`（`Triton`，基线 13）+ `kv_compress_epilog_v2(cmp)`（`Ascend C`，基线 01）+ `_write_mxfp4_indexer_cache_kernel`（`Triton`，基线 15） | 支持 C2 奇偶配对汇聚并写入私有 scratch 槽位（合并 `[1024, 5120]` HF32 权重加速投影） | 链式实时写正式页并实时折叠；树侧只读历史环、写私有 scratch 且**不写 8 行折叠视图** |
| 2.5 长程稀疏索引选择（短/长分支） | 索引 Q + 已提交历史页 + 私有祖先 + `num_nodes`、`attn_scale` → `cmp_sparse_indices`（宽 512） | 短上下文：`build_a5_tree_cmp_short_indices`（`Triton`，基线 12 + **P0-1**）；长上下文：`quantize_mxfp4_indexer`（基线 16）+ `QLI/QSLI`（`cannbot-dsl`，基线 05/06，`mask_mode=0, return_value=True`，保留 `seqused_k.clamp_min(1)`）+ `merge_a5_tree_indexer_topk`（`a5_joint_topk.py`，基线 17/24 + **P0-1** `7644c18`） | 短上下文跳过检索；长上下文仅让已提交前缀 + 本路径可见私有祖先联合竞争 Top-512；`indexer.py:select_tree_a5` 透传 `num_nodes, attn_scale` 使无效请求输出 `length=0, selected=-1` | 链式 QLI/QSLI 无需 `return_value=True`，也无需私有祖先反量化、联合重排及请求级有效性门控 |
| 2.6 A5-2 静态元数据与单次双 KV 稀疏 MLA | `Q` + 打包 SWA/CMP 页 + `verify_bt` + `smla_meta` + 长度 → 注意力输出 | `prewarm_a5_smla_metadata` 缓存 `smla_meta`（`cannbot-dsl` AICPU，**W2**）+ `mqsmla_wrap.py` V2（`cannbot-dsl` AIC/AIV，**W1**）+ `inplace_partial_rotary_mul` 逆 RoPE + `o_proj`（`QuantBatchMatmulV3`） | 静态移出 AICPU 元数据核；V2 4 步回绕消除尾列 bank 冲突，单次完成 MXFP8 + MXFP4 双 KV MLA；`VALID_MASK=1` 时 `dsa_v41.py:_forward_tree_a5` 移除 2 个独立 `_ori_lengths * _attn_scale` / `_cmp_lengths * _attn_scale` mul 核 | 树路径 `seqused_ori_kv=None`/`seqused_cmp_kv=None` 禁隐式线性裁剪；`BS=4` 部分填充 rank `MqsmlaKernel` `3,600–4,061 → 725–755 us`（C1 L20-27 `334–347 → 17.9–21.0 us`） |
| 2.7 MoE 前向（EP4 + 副流共享专家） | 注意力后 Hidden → 层输出 Hidden | `race_b_router_gate`（HF32，**W4**）+ `MoeGatingTopKHash` → `MoeDistributeDispatchV3` → `Stream 196` FP4 `GroupedMatmul`（`GMM1`）与 `Stream 193` `SharedExpert` `SwigluGroupQuant` 重叠 → `MoeDistributeCombineV3`（`Ascend C / aclnn`） | 完成稀疏专家路由、EP4 通信与共享专家计算隐藏（`BS=8` Profiling 已实证 `Stream 196` 与 `Stream 193` 并行重叠） | 与链式共用 MoE 骨干，但共同受益于 Race B HF32 Router（`b0/b15_k8` 砍 **`-11.9/-15.7 ms/step`**） |
| 2.8 末层 MTP 拷贝与 LMHead | 末层 Hidden `[W, H]` → `_mtp_hidden_buffer` + `[W, 129280]` BF16 logits | `torch.ops.vllm.a5_copy_mtp_hidden_rows`（自定义 Op，**W5**）+ `MatMulV3` BF16 LMHead（`Ascend C / aclnn`） | 阻止图编译器将切片拷贝劣化为 `[8192, 20480]` 全量 `TensorMove`，输出全树验证 logits | W5 净省 **`-413.5 us/step`**；链式仅验证单路径 token，树侧一次产出整树 `W` 节点 logits |

#### Stage 3：树拒绝采样与零拷贝提交（`TreePostGraph`）

| 步骤 | 输入 → 输出形态 | 调用算子 / 机制与框架 | 为何需要它 | 相比链式 `b0` 的区别 |
|---|---|---|---|---|
| 3.1 树拒绝采样 | 草稿 token + 目标 logits/采样 + `first_child/next_sibling` → 接收路径 `winner`、终点、接受长度、bonus token | `greedy_tree_reject_kernel`（`Triton`，基线 18） | 在多分支拓扑中搜索最长匹配路径并产出唯一胜出分支 | 链式仅顺序比对单一草稿链；树侧沿兄弟链表搜索最优接收路径 |
| 3.2 四平面直拷提交 | 12 字段描述符 + 尾部 scratch 页 → 正式历史页（落选分支零污染） | `commit_packed_scratch_rows_direct`（`Triton`，基线 19） | 统一字节流提交 SWA（544 B）、CMP（320 B）、Index K（64 B）、Index scale（4 B），按 C1/C2 发射过滤 | 链式前向已直接写入正式页无需提交拷贝；树侧仅将胜出路径回拷至历史页 |
| 3.3 折叠索引增量刷新 | `winner`、祖先表、深度、页表 → 坐标 `[n_req * max_q, 2]` → `k_cache_folded`（544 B/组） | `build_accepted_index_slots_kernel`（`Triton`，基线 20）+ `fold_indexer_cache_rows`（`Triton`，基线 21） | 静态形状坐标适配 `TreePostGraph`，仅刷新受影响 8 行折叠组 | 链式前向实时折叠；树侧改为**提交后增量刷新**，未改 lane 零污染 |
| 3.4 C2 奇偶环提交 | `winner` + 暂存投影 → 正式 C2 奇偶环 | `_commit_c2_tree_kernel`（`Triton`，基线 14） | 保证下一轮 2:1 压缩只继承胜出分支的奇偶残余投影 | 链式原地推进环形缓冲；树侧验收后按胜出分支回写 |
| 3.5 接收路径状态压紧 | 非连续接收路径 `hidden_states` / 辅助特征 / 位置 → 线性前缀张量 | **B3** `fused_compact_query.py` + `kv_layout.py` + `full_graph.py:TreeQueryGraph`（`Triton`，`VLLM_ASCEND_A5_TREE_POST_REJECT_FUSE=1`：`_fused_compact_plan_and_pos_kernel` + `_fused_compact_rows_inplace_kernel` / `_fused_compact_two_rows_kernel`）；关闭时回退基线 25 `transport.py` | 1D per-request 规划 + 列分块 UB-staged 别名安全原地拷贝，替代 15+ 碎片化 PyTorch 算子 | 彻底消除 `ScatterNdUpdate`（`4.9 -> 0.0`，`21.6 -> 0.0 us`），单卡 `43.2 -> 14.6 us`（`2.95x`）；链式接收前缀天然连续无需压紧 |

#### Stage 4：DSpark 草稿生成与下一轮建树（Tree Draft & Build）

| 步骤 | 输入 → 输出形态 | 调用算子 / 机制与框架 | 为何需要它 | 相比链式 `b0` 的区别 |
|---|---|---|---|---|
| 4.1 DSpark 并行草稿前向 | 接收路径辅助层隐藏态 → 各深度草稿 logits `[M, 129280]` + 共享 SWA KV | `compute_draft_logits`、`_project_shared_kv`（`PyTorch`，基线 22）+ `race_b_dspark_linear`（HF32，**W4**）+ `kv_compress_epilog_v2`（共享 KV 组映射，基线 01）；`BS=8` Profiling 确认运行于 `Stream 270`（3 层草稿模型） | 并行产出各深度草稿 logits，按 SWA 层名绑定共享 KV 组 | 树侧同深度多分支共用一次草稿骨干输出，并受益于 Race B HF32 |
| 4.2 多父节点 Markov 校正 | 草稿 logits + 前序 token → 校正后 logits `[M, 129280]` | `markov_embed`、`markov_bias`（`PyTorch`，基线 23） | 为候选 token 叠加低秩前序转移偏置 | 链式每深度仅单父节点校正；树侧扩展为同深度多父节点并行校正 |
| 4.3 A4+A1.1 候选 TopK + 融合在线 LSE | `[M, 129280]` BF16 logits → Top-k 归一化分数与 token ID | `select_candidates_topk_lse_v2`（**W3**：硬件 BF16 `aclnnTopkV2` + 48 核 2-stage `Triton`；**A1.1** `VLLM_ASCEND_A5_TREE_LSE_NORM_FUSE=1` 启用 `_bf16_lse_stage2_fused_scores`） | 免去 FP32 `LogSoftmaxV2` 全词表读写（~18 MB），A1.1 再融合 Stage2 LSE + BF16→FP32 Cast + `vals - lse` Sub | 消除 14 个 Cast+Sub launches/step（`7.0 calls/step`，`16.1 us`，预计再省 `-18.41 us/step`，`max_err=0.000e+00`） |
| 4.4 逐层展开与 Budget 剪枝 | 候选分数与 token → 深度 1..7 候选 → 新树拓扑（`parents / depths / ancestors / first_child / next_sibling`） | `expand_tree_level_fast`（`expand.py` / `fused_layout.py`）+ `prune_and_finalize_tree_layout_triton`（`Triton`，基线 08）；`BS=8` Profiling 确认 DFlash tree-build 运行于 `Stream 263` | 在 Budget（如 15/10/8）约束下裁剪候选（如 D7/K8 56 候选）并生成下一轮完整树拓扑 | 链式仅保留单链深度延伸，无多分支剪枝与兄弟链表构建 |

---

## 六、配套非算子层关键改动（框架与图调度）

1. **尾部私有页预留与隔离**（`models/deepseek_v41/cache_config.py`、`worker/v2/attn_utils.py`、`worker/v2/utils.py`）：在物理缓存尾部 `[num_blocks, total_blocks)` 预留不受调度器管理的 scratch 页，与正式页共享基址与 `block_stride`；对 `AscendV2KVBlockZeroer` 仅暴露 `[:num_blocks]` 切片。
2. **混合 Batch 分相路由**（`attention/dsa_v41.py`、`worker/v2/model_runner.py`）：修复 mixed-batch 下 `query_cu_cpu` 越界，拆分为 prefill（线性路径）与 decode（树路径）两阶段执行。
3. **多 DP FULL ACLGraph 锁步预捕获与元数据裁剪**（`worker/v2/spec_decode/tree/full_graph.py`、`worker/v2/aclgraph_utils.py`、`speculator.py`、`model_runner.py`）：支持 `FULL_DECODE_ONLY` 与 `decode_query_len = 1 + budget`；多 DP 锁步 3-regime `(512, 1024, 8192)` 预捕获与 dim-0 prefix copy；`GraphMetadata.update` 裁剪至仅 `block_table + cos/sin`；叠加 W2 静态 `smla_meta`、W7 `_A5_IDLE_DP_ATTN_SCALE` 以及 Wave 3A **F1**（跳过纯树 decode 线性槽位与窗口索引）与 **F2**（编译 `GraphMetadata` 更新计划并展开 `BS=1` `_stage_target`）。
4. **Wave 3A / 4A 开关默认关闭纪律**：Wave 3A 全部新增开关（`F1`、`F2`、`A2`、`A1.1`、`B3` 及实验项 `B1`、`B2-TailZero`、`A1.2`）及 Wave 4A 新增开关（`VLLM_ASCEND_A5_TREE_VALID_MASK`、`VLLM_ASCEND_A5_MC2_PARTIAL_TARGET`）源码默认均为 `0` 或空，仅在对应配方中显式开启，保持 stock 路径零改动。
5. **Wave 4A 零拷贝请求有效性别名与 MC2 部分掩码保护**：`chain_pack.py` 将图驻留 `topology["num_nodes"]` 以零拷贝方式暴露为 `_PLAN["num_nodes"]`（每次重放对 `r >= n_real` 归零），供图内 Triton 核直接门控；`full_graph.py:TreeTargetGraph.replay` 在严格前缀有序不变量（`hidden_slice_ok`、连续均匀 `qsl_cpu`）下向 `ascend_forward_context.py:apply_a5_idle_dp_mc2_mask` 传入 `active_tokens = n_real * self.width` 并将解析后 `k` 写入 `_A5_MC2_MASK_STATE` 缓存键。

---

## 七、Wave 3 门控关闭 / 实验留档项与 Wave 4 优先级

### 7.1 门控关闭与实验留档项（禁止合入默认配方）

| 实验项 | 实现位置与开关 | 框架 | 实测现象与根因 | 验收裁决 |
|---|---|---|---|---|
| **B1（状态缓存 MC2 掩码）** | `ascend_forward_context.py` + `platform.py` 失效钩子；`VLLM_ASCEND_A5_IDLE_DP_MC2_ACTIVE={empty, 1, 0}` | `PyTorch / 框架编排` | 零挂死零崩溃，`MC2=0` 时 `IDLE avg DispatchV3` `2744.8 -> 2369.8 us`（`-375 us`）；但 `GroupedMatmul`（`2776.2 vs 2783.7 us`）、`IDLE GroupedMatmul`（`2703.3 vs 2704.1 us`）与 `SwigluGroupQuant`（`1774.3 vs 1773.3 us`）在 `MC2=-1/1/0` 间基本不变，因 A5 `W4A4 MXFP4` `DP4/EP4` 仍作用于静态 `[ep_world * W * top_k]` 缓冲区（`W=16` 为 `512` 行 vs `W=8` 为 `256` 行）及 96-local-expert 权重受限 GEMM。端到端 `step_ms` 变化属噪声级（`MC2=1`: `-5/+18μs`，`MC2=0`: `-2/-28μs`）。 | **`KEEP_OFF`** |
| **B2-TailZero（UB SIMD 尾列归零）** | `mqsmla_wrap.py`；`VLLM_ASCEND_A5_MQSMLA_TAIL_ZERO=0` | `cannbot-dsl`（AIC/AIV） | 尽管孤立 `cmp=16` 微测取得 `+3.77 ms` 收益，但在真实 `ori/cmp=64..128` 区间因 Vector 流水竞争导致全链路 `827 -> 910μs`。 | **`KEEP_OFF`** |
| **A1.2（Markov 融合试验）** | `scoring.py`；`VLLM_ASCEND_A5_TREE_MARKOV_FUSE=0` | `PyTorch` | 存在 `1-ULP` 差异，不满足 bit-exact 门槛。 | **`EXPERIMENTAL`** |

### 7.2 后续 Wave 4 优先级与进展

1. **已完成（Wave 4A，`ENABLE_CONDITIONAL`）**：
   - **`P0-1`（`7644c18`）**：请求有效性融合进 `a5_packed_pages.py` 与 `a5_joint_topk.py` 并移除 2 个独立 lengths*scale mul 核（`VLLM_ASCEND_A5_TREE_VALID_MASK=1`）。
   - **`P1-2`（`a1d7bcd`）**：前缀打包图重放保留部分目标 MC2 掩码（`VLLM_ASCEND_A5_MC2_PARTIAL_TARGET=1`）。
2. **P0：异构 DP Token Padding**：验证 `global_bs!=0`、IDLE rank 单 token、非均匀 MC2，实际缩减通信及计算规模，重点验证 collective 一致性。
3. **P0：A5 原生专家计算裁剪（顺延至 Wave 4B）**：探索空专家跳过、动态 GroupedMatmul、有效 token 紧凑布局及 MXFP4 权重访问削减；注意 CANN 2.13 ABI 实测 `npu_grouped_matmul_swiglu_quant_v2` 拒绝 W4A8 MXFP4 `Float8_e4m3fn`，需在 Wave 4B 另行规划适配。
4. **P1：完整 61 层业务验证**：复测 AL、TPOT、E2EL、输出一致性及多轮方差，确认 L28 收益可迁移至完整模型。

---

## 八、阅读与口径提示

- 构树候选 **TopK**（如 4/6/8）控制每层分支展开宽度，索引 **Top-512** 控制长上下文稀疏 KV 检索宽度，二者作用阶段与张量对象完全不同。
- 本文档中 Wave 1–2 性能数字（`-90.2%` 差值、`3.1→1.1/step`、`-79.9 us/step`、`-11.9 / -15.7 ms/step`、`-413.5 us/step`、`505.9 us/step`、`4.37→0.22 ms/step`）及 Wave 3A 性能与验收数字均原样摘自冻结实证包（[05_wave3_evidence_bundle.md](file:///d:/Gemini-WorkSpace/DSV4.1%E6%A0%91%E6%8A%95%E6%9C%BAA5/wave3_handoff/05_wave3_evidence_bundle.md)）与独立验收报告（[06_wave3_acceptance_verdict.md](file:///d:/Gemini-WorkSpace/DSV4.1%E6%A0%91%E6%8A%95%E6%9C%BAA5/wave3_handoff/06_wave3_acceptance_verdict.md)）；未标注实测项仅作源码实现与调用链说明，不据此推算整网耗时占比。
