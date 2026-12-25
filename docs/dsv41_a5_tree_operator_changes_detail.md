# DeepSeek-V4.1 Ascend A5 树投机算子改动详表（按 CANNBot-DSL / AscendC / Triton 分类）

- **代码基线**：`YzTongNiar/vllm-ascend` 分支 `dsv41_tree_a5_main_rebase`（HEAD `f21167fdfe85dc64f202255f3e842f62af032ffa`，基于 `upstream/main@32990265`）
- **更新日期**：2026-12-25
- **关联汇总总表**：[docs/dsv41_a5_tree_operator_changes_summary_table.md](./dsv41_a5_tree_operator_changes_summary_table.md)

基于当前已推送的主力分支 `dsv41_tree_a5_main_rebase`（`f21167fdf`，基线 `upstream/main@32990265`），整个树投机方案的算子改动严格遵循**“底层重计算算子与主线 100% 对齐、零 Attention 后端分叉，仅在树拓扑控制与非 Attention 向量瓶颈处新增/融合算子”**的原则，按 **`未改动` / `改动` / `新增`** 三类分类整理如下：

## 总览

| 算子类别 | 变更类型分布 | 改动规模 | 核心定位 |
| --- | --- | --- | --- |
| **CANNBot-DSL** | **`新增`**（4 组 5 核） | 新增 4 组（5 个核函数） | 消除树投机 `2×` token 放大带来的非 Attention 向量/量化/RoPE 瓶颈（Stage 2 RSI 核心收益来源） |
| **AscendC (`csrc/` & 主线包)** | **`未改动`**（内核 0 diff） | AscendC 源码 0 改动（仅 Python 调用侧适配） | **100% 复用主线原版 `_C_ascend` / CANN / `ops` 算子**，彻底退役旧分支 `mqsmla_wrap.py` 与 `tree_race*` |
| **Triton** | **`改动`**（1 个）+ **`新增`**（12 个模块） | 修改 1 个主线核 + 新增 12 个树投机模块 | 1 个主线 Engram Hash 核支持树父链回溯；12 个纯树算子覆盖“建树 → 零拷贝 KV/Indexer 映射 → 拒采与接受路径提交”全链路设备侧闭环 |

---

## 一、CANNBot-DSL 算子改动（新增目录 `vllm_ascend/ops/cannbot_dsl/`）

全部基于 `cannbot_dsl 0.8.2` 编写，使用不可变内容哈希 `<op>_<sha8>.so`（`vllm_ascend/ops/cannbot_dsl/loader.py`）、共用 256-elem SIMD MXFP8 编码库（`vllm_ascend/ops/cannbot_dsl/simd.py`），默认仅在 ACLGraph 图捕获态启用（捕获前通过 `preload_all()` 预热，规避 eager Python 派发开销）。

| 变更类型 | 算子 / 核函数 | 文件位置 | 算子原始功能（主线未融合前） | 改动后实现的新功能与效果 | 默认状态 |
| :---: | --- | --- | --- | --- | :---: |
| **新增** | **`clipped_swiglu_bf16`** & **`clipped_swiglu_mxquant`** | `vllm_ascend/ops/cannbot_dsl/clipped_swiglu_mxquant.py`<br>接入：`vllm_ascend/device/device_op.py`、`vllm_ascend/ops/fused_moe/shared_experts.py`、`vllm_ascend/models/deepseek_v41/model.py` | `A5DeviceAdaptor.clipped_swiglu` 拆成 **8 个独立 eager 算子**（`2×Slice + 2×ClipByValueV2 + 2×Mul + Sigmoid + Adds`）；且 `swiglu_limit != 0` 时无法走 `npu_swiglu_group_quant`，后接第 9 个 `npu_dynamic_mx_quant`（在多流重叠下膨胀至 12.53% 耗时） | 单核 UB 内完成 FP32 `ClippedSwiGLU`（BF16 输出版，8→1）以及 `ClippedSwiGLU + DynamicMxQuant`（MXFP8 输出版，**9→1**），输出 `(q_e4m3, scale_e8m0)` 直喂 `down_proj`；动态网格 `min(T, 8)` 避让主路 MoE AIV 争用（**`8.76× / 9.05×`**，0-bit 精确） | **ON** |
| **新增** | **`rmsnorm_mxquant`** | `vllm_ascend/ops/cannbot_dsl/rmsnorm_mxquant.py`<br>接入：`vllm_ascend/models/deepseek_v41/model.py`、`vllm_ascend/attention/dsa_v41.py`、`vllm_ascend/ops/fused_moe/fused_moe.py` | `input_layernorm`（5120）、`post_attention_layernorm`（5120）、`q_norm`（1280）先调 `npu_rms_norm` 写回 BF16 HBM，下游 `wq_a/wkv/wq_b/shared_experts` 再分别调 `npu_dynamic_mx_quant` 重读量化 | 单核 UB 内完成 FP32 精确 `RMSNorm` + 紧邻 BF16 舍入后 MXFP8 量化，**双输出** `(y_bf16, q_e4m3, scale_e8m0)` 同时供给 BF16 路由/索引器和下游量化投影；动态网格 `min(T, 16)`，覆盖 `H=5120/1280/1536/512`（**`3.13×–3.97×`**，实机 `DynamicMxQuant` 调用 `-68.3%`） | **ON** *(可热切 `=0` 进 0-ULP 逐字模式)* |
| **新增** | **`kv_norm_partial_rope`** | `vllm_ascend/ops/cannbot_dsl/kv_norm_partial_rope.py`<br>接入：`vllm_ascend/attention/dsa_v41.py` | `_multistream_qkv` / `_project_kv` 对 `kv [T, 512]` 串行调用 `npu_rms_norm`（H=512）写回 HBM，再调 `_C_ascend.inplace_partial_rotary_mul` 对尾部 `[448:512]` 做交错 RoPE | 单核 `~4 KB` UB 内融合 `H=512` RMSNorm + 尾部 `[448:512]` BF16 舍入后 FP32 交错 RoPE（`2→1`，零中间 HBM 往返），动态网格 `min(T, 16)`（**`3.92×`**，0-bit 精确，0 触碰受保护 Attention 文件） | **ON** |
| **新增** | **`hc_post_collapse_rmsnorm_mxquant`** | `vllm_ascend/ops/cannbot_dsl/hc_post_collapse_rmsnorm_mxquant.py`<br>接入：`vllm_ascend/models/deepseek_v41/model.py` | 层间边界串行执行 `_C_ascend.npu_hc_post` + `npu_hc_pre_v3`（含残差折叠与 `hc_fn` Cube GEMM+Sinkhorn）+ `npu_rms_norm` + `npu_dynamic_mx_quant` | 逐行独立融合 `HcPost`（`reg.vmadd` 精确 FMA）+ 延迟折叠（`pre_mix`）+ `RmsNorm` + `MxQuant`，并对 Post-FFN 的 `~mc2_mask` 行做 `vselect` 行内零化防 NaN 泄漏；`hc_fn` 仍保留给 Cube `npu_hc_pre_v3`（`T=64 masked` 下 **`1.20×` vs `HC+S1`**，但 `T=16` 下略慢于 `npu_hc_post + rmsnorm_mxquant`，实机验证设为 opt-in） | **OFF** *(可选 `=1`)* |

---

## 二、AscendC 算子改动（`csrc/` 与 CANN / 预编译算子包）

`git diff 32990265..f21167fd -- csrc/` 为 **0 文件、0 行**；旧分支 3,713 行 `mqsmla_wrap.py` 及 `tree_race*` 已 **100% 退役**，3 个受保护主线 Attention 文件（`mixed_quant_attention.py`、`packaged_attention.py`、`input_projections.py`）**0 diff**。全部底层 AscendC / CANN 算子核均为**未改动**，仅在 Python 调用侧做树拓扑元信息或预量化透传适配：

| 变更类型 | 算子 / 算子包 | 适配接入位置 | 算子原始功能（主线链式） | 当前树投机复用与调用侧适配方式 |
| :---: | --- | --- | --- | --- |
| **未改动** *(内核 0 diff)* | **SWA / CSA**（`ops.mixed_quant_sparse_flash_mla` + `_C_ascend.kv_compress_epilog_v2`） | `vllm_ascend/models/deepseek_v41/tree_metadata.py`、`vllm_ascend/attention/dsa_v41.py` | 链式连续序列稀疏注意力计算与压缩 KV 写回 | Python 侧传入树节点专属的固定尾列逻辑索引 `ori_sparse_indices / cmp_sparse_indices`（`seqused_*_kv=None, split_kv=False`），原版内核直接支持树状多分支注意力 |
| **未改动** *(内核 0 diff)* | **C2 Compressor**（`c2_project` / `pool_projected`） | `vllm_ascend/models/deepseek_v41/compressor.py` | 按连续序列前驱做 ratio-2 池化压缩 | 新增 `pool_tree()`，将树节点按 `max_query_len=1` 并显式传入树父节点索引 `prev_rows / prev_row_indices` 喂给主线 `pool_projected`，实现零兄弟分支污染 |
| **未改动** *(内核 0 diff)* | **QLI / QSLI**（`cann_ops_transformer.ops.quant_lightning_indexer` `qm=5` & `ops.quant_sparse_lightning_indexer_dsl` `qm=1`） | `vllm_ascend/models/deepseek_v41/indexer.py` | 一次对完整序列（含 causal mask）选 Top-K | 仅对共享前缀调用主线原版 QLI/QSLI（`mask_mode=0, return_value=True`），树内私有祖先交由 Triton `a5_joint_topk` 打分合并 |
| **未改动** *(内核 0 diff)* | **量化线性层 / MoE / HC / RoPE**（`npu_quant_matmul`、`MoeDistributeDispatchV3/CombineV3`、`npu_hc_post`/`npu_hc_pre_v3`、`inplace_partial_rotary_mul`） | `vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py`、`vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py`、`vllm_ascend/quantization/methods/registry.py` | 主线常规逐层量化 Matmul、EP4 MC2 通信、HC 残差与部分 RoPE | 量化 `apply()` 增加预量化 `(q_fp8, scale_e8m0)` 透传分支以承接 CANNBot-DSL 融合输出，跳过重复 `npu_dynamic_mx_quant`；`registry.py` 增加同模块重载幂等保护支持热更新 |

---

## 三、Triton 算子改动

### 3.1 修改主线已有 Triton 算子（1 个）

| 变更类型 | 算子 / 核函数 | 文件位置 | 算子原始功能（链式/常规解码） | 改动后实现的功能 |
| :---: | --- | --- | --- | --- |
| **改动** | **`_hash_ids_kernel`** | `vllm_ascend/ops/triton/engram_hash.py` | 线性按 `batch_idx = token - shift` 回溯前序 token 计算 Engram N-gram rolling hash（用于 Lookup） | 新增 `tree_parents / tree_num_nodes / TREE_WIDTH` 参数：当节点位于树内时，沿 `tree_parents` 逐跳回溯到 request root 后再衔接已提交历史，避免树中兄弟节点互相污染 Engram hash；且保持主线全套 Engram Lookup/VMM/RDMA/Gate 零改动复用 |

### 3.2 新增树投机专用 Triton 算子（`vllm_ascend/ops/triton/spec_decode/tree/`，共 12 个模块）

*(注：链式投机仅做线性 `k` 步展开与顺序校验，下列 12 个模块均为支持树投机在设备侧零 D2H 同步、ACLGraph 全图捕获下闭环运行而新增，且全部使用 `triton-ascend 3.6.0` 安全的 `tl.int1` bool 掩码。)*

#### A. 树构建与候选裁剪阶段（Draft Tree Builder）

| 变更类型 | 模块与核心 Kernel | 原始/常规基线做法 | 新增 Triton 算子实现的功能 |
| :---: | --- | --- | --- |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/topk_lse_v2.py`<br>（`_split_topk_lse` / `_merge_topk_lse`、`fast_logsumexp_*`） | 链式只取 `argmax`；树投机初版分两次扫描全词表 `[M, 129280]` BF16 logits（先 `aclnnTopkV2` 再 `logsumexp`） | **Stage 2 单遍 Split-V 融合 `TopK(K<=8) + FP32 Online LSE`**（`M<=32` 生效，`M>32` 自动回退），单次扫描词表同时求出稳定低 ID 排序 Top-K 与精确 log-prob 归一化分数；含 NaN/非有限捕获 logits 防护与 stream 级静态 workspace 复用（**`1.57×–2.29×`**，实机 `TopkV2=0`） |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/fused_tree_ops.py`<br>（`_partials` / `_finish` / `_pick`） | PyTorch 逐算子做小词表 Top-K + LSE + 原始链保留 | 紧凑词表下的设备侧两段式 Top-K + LSE 候选选择（支持 `keep_origin_chain` 强制保底主链） |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/expand.py`<br>（`expand_tree_layer_kernel`） | 链式无分支展开；PyTorch 逐层建树存在多 launch 与主机同步 | 逐层树扩展：将父节点累积路径分与候选 log-prob 相加，在设备侧生成下一层候选树节点、父指针、深度与位置 |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/prune_layout.py`<br>（`prune_tree_layout_kernel`） | CPU 或多步 PyTorch sort 裁剪候选树到固定预算 `budget` | 设备侧按优先级将所有候选节点稳定裁剪至固定预算 `budget`（如 `b15`），输出选中节点映射 |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/finalize_layout.py`<br>（`finalize_tree_layout_kernel`） | 主机侧构建树邻接表与树注意力拓扑 | 设备侧构建最终验证树的 `first_child / next_sibling` 链表与拓扑布局，供目标验证与贪心拒采直接使用 |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/fused_layout.py`<br>（`_layout` / `_expand` / `_stable_top`） | 上述 `prune + finalize` 与逐层 `expand` 分多个 kernel 启动 | 融合版树布局算子：将 `prune + finalize` 合并为单次 launch，提供低开销设备侧 `expand_tree_level_fast`（零动态分配，写调用方预分配 view） |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/node_pool.py`<br>（`_ancestors_kernel` / `_ancestor_rows_kernel`） | 链式祖先天然连续无需寻址 | 为扁平树节点池在设备侧计算每个节点到根的祖先链索引及祖先物理行号（供 KV/Indexer 可见性计算） |

#### B. 树验证 KV / Indexer 映射阶段（Zero-Copy 适配主线 Attention）

| 变更类型 | 模块与核心 Kernel | 原始/常规基线做法 | 新增 Triton 算子实现的功能 |
| :---: | --- | --- | --- |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/a5_packed_pages.py`<br>（`_build_a5_scratch_slots_kernel`、`_fixed_tail_rows_kernel`） | 链式直接把 draft KV 顺序写入常规 KV block；常规树投机常需整段拷贝 KV 或改写 Attention 内核支持 tree mask | **A5 零拷贝 Scratch Page 映射**：把树候选节点 KV 写入末尾预留的 `+17` scratch block，并生成主线 `mixed_quant_sparse_flash_mla` 可直接消费的固定尾列逻辑索引 `ori_sparse_indices`（含 `req_valid` 掩码隔离 padding/空闲 DP rank，无需改主线 MLA 内核） |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/a5_joint_topk.py`<br>（`_score_private_kernel`、`_merge_private_kernel`、`_dequant_e2m1_nibble`） | 主线 QLI/QSLI 仅处理连续因果序列，无法区分树内兄弟不可见祖先 | 从 packed scratch pages 按需反量化每个 query 仅有的 `<= max_q` 个私有树祖先（MXFP4 E2M1），与 query 打分后再与主线 QLI/QSLI 返回的 512 个共享前缀胜出者联合归并 Top-K。**Stage 2 优化为 `(n, 4)` 4-Way Head-Tiled 并行打分**（兼容 32-head/64-head，保持 bit-exact FP32 累加顺序，实机 `blk=16→64`，**`38.86 → 17.79 us (-54.2%)`**） |

#### C. 树验证拒采、紧凑与状态提交阶段（Verify & Commit）

| 变更类型 | 模块与核心 Kernel | 原始/常规基线做法 | 新增 Triton 算子实现的功能 |
| :---: | --- | --- | --- |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/greedy_reject.py`<br>（`greedy_tree_reject_kernel`） | 链式仅需逐位比对 1 条线性路径 | 设备侧沿 `first_child / next_sibling` 在整棵树上执行贪心目标匹配，输出最长接受路径节点序列、接受长度与 bonus token（零 D2H） |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/fused_compact_query.py`<br>（`_fused_compact_plan_and_pos_kernel`、`_fused_compact_rows_inplace_kernel`、`_fused_compact_two_rows_kernel`） | 初版用 15+ 个零碎 PyTorch 算子沿接受路径重排 hidden states / query buffer | 2 次 Triton launch 完成接受路径原地（in-place）双载荷紧凑重排，按列分块在 UB 暂存保证 100% 无别名覆盖且零临时 HBM buffer |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/node_commit.py`<br>（`commit_packed_scratch_rows_direct`） | 链式 KV 已在最终物理槽位无需提交；非零拷贝树需搬移整段历史 | 验证结束后，仅将**被接受路径**的少数几行 packed KV/Indexer 状态从 scratch block 直接按字节块提交到正式历史 KV page（被拒绝兄弟节点自动丢弃） |
| **新增** | `vllm_ascend/ops/triton/spec_decode/tree/state_commit.py`<br>（`commit_ring_rows`） | 链式直接推进 C2 Compressor ring state | 验证结束后，仅将**被接受路径**末尾对应 ring 窗口的投影状态提交写入 C2 Compressor 环形状态缓存，防止未接受树分支污染下一轮压缩状态 |
