# DSV4.1 A5 树投机算子需求与改动清单（按算子类型排序）

对照 Ascend 950PR（A5）上的 **DSpark 链式投机** 与 **DSV4.1 树投机**（如深度 7、Budget 15/10/8、TopK 8/6/4）。依据 A5 容器 `141.61.41.212 / dsv41_tree_tyz` 中 `/mnt/share/t00886357/dsv4.1_tree/vllm-ascend` 的 **`dsv41-a5-port`** 分支实装代码整理（基于交付版 `490ef1c31`，相对 A3 交付版修改 14 个文件并新增 2 个 A5 专用 Triton 文件 `a5_packed_pages.py`、`a5_joint_topk.py`；`csrc/` 相对 `0414b7c3d` 无源码改动；配套 `vllm@c0b6f74be` 无源码改动）。

**“复用”表示该算子或内核本体未修改**，但树侧可能改变了调用参数、输入槽位、执行时机或上层封装；相对链式投机多出的算子按来源进一步区分为 **新增（A5 专属）** 与 **新增（沿用树通用/A3）**。

## 一、总体统计与分类口径

| 相对链式的变化 | 功能项数 | 判定标准 |
|---|---:|---|
| 新增（A5 专属） | 6 | 相对链式与 A3 均为本次 `dsv41-a5-port` 全新编写（5 项 Triton + 1 项混合实现）。 |
| 新增（沿用树通用/A3） | 7 | 相对链式多出的算子或组合，直接沿用仓库已有树投机实现。 |
| 修改 | 1 | 第 10 项直接修改链式已有 Engram `_hash_ids_kernel` 本体，增加父链回溯。 |
| 复用（本体未改） | 11 | 沿用链式已有算子本体，树侧调整调用参数、槽位或执行时机（第 04 项在 Python 绑定层补充暴露 `split_kv`）。 |
| **合计** | **25** | 覆盖完整 A5 树投机调用路径（含可选优化分支与组合操作）。 |

**Ascend C（2 项）与 A5 外部 DSL（4 项）的算子本体均未改动。** `csrc/` 零改动，A5 外部 `ops.*` 算子包经目标环境源码核实均基于 **`cannbot_dsl`**（AIC/AIV + AICPU）实现，无 TileLang 调用。

| 算子类型 | 清单项数 | 主要职责 |
|---|---:|---|
| Ascend C | 2 | MXFP8/MXFP4 打包 KV 写入、部分 RoPE 旋转 |
| A5 外部 DSL（`cannbot_dsl` + AICPU） | 4 | 单次双 KV 稀疏 MLA、MXFP4 QLI/QSLI 长上下文检索及 AICPU 调度元数据 |
| Triton | 15 | 构树、输入准备、Engram 哈希、A5 私有页槽位与尾列索引、C2 压缩/提交、MXFP4 量化/反量化、树拒绝采样、直拷提交与折叠刷新 |
| TileLang | 0 | 当前 A5 树分支及外部 `ops.*` 算子包中均无直接调用 |
| PyTorch | 2 | DSpark 草稿前向、多父节点 Markov 校正与候选打分 |
| 混合实现（Triton + PyTorch） | 2 | A5 MXFP4 联合 Top-512 重排、接收路径下一轮状态压紧重排 |
| **合计** | **25** | 包括复用接口、可选分支与组合操作 |

> 说明：统计单位为功能项。第 12 项的一个底层内核同时服务 SWA 与短上下文 CMP；第 24 项包含第 17 项新增 Triton 反量化取行内核与 PyTorch 排序逻辑。下文源码路径除特别说明外均从 `vllm_ascend/` 起算。

---

## 二、按算子类型逐项清单

### 1. Ascend C（2 项，本体均未改）

| 序号 | 模块 | 算子或函数 | 相对链式变化 | 算子本身功能 | 树侧改动及支持的功能 |
|---:|---|---|---|---|---|
| 01 | 打包 KV 写入 | `torch.ops._C_ascend.kv_compress_epilog_v2`（封装为 `models/deepseek_v41/mixed_quant_attention.py:write_attention_cache`） | 复用 | 将 BF16 KV 向量按 `slot_mapping` 动态量化打包并写入 A5 打包缓存：SWA 窗口层（`kind="win"`）写为 MXFP8（512 FP8 + 16 BF16 scale = 544 B/行），长程压缩层（`kind="cmp"`）写为 MXFP4（512 FP4 + 32 BF16 scale = 320 B/行）。 | **Target 验证**：树侧改传第 11 项计算的物理缓存尾部行分区私有 scratch 槽位（C2 非发射奇偶行置 `-1` 跳过），实现验证期私有暂存、历史页全程只读。<br>**DSpark 草稿**：在 `_store_standard_swa_kv` 中按 SWA 层名查共享 KV 组映射，避免跨层共享缓存时错写。 |
| 02 | 部分 RoPE | `inplace_partial_rotary_mul`（`device/device_op.py:apply_partial_rotary_inplace`） | 复用 | 对 Q、KV 及索引 K 的指定维度区间原地执行正向或逆向 RoPE 旋转位置编码。 | 树侧按节点树深度（`start + depth`，C2 压缩行取 `start + depth - 1`）准备 `cos/sin`，使同深度兄弟节点共享相同逻辑位置而不把展平行号误当位置；单次双 KV MLA 后执行逆 RoPE。 |

### 2. A5 外部 DSL：`cannbot_dsl` + AICPU（4 项，算子本体均未改）

| 序号 | 模块 | 算子或函数 | 相对链式变化 | 算子本身功能 | 树侧改动及支持的功能 |
|---:|---|---|---|---|---|
| 03 | 双 KV 稀疏注意力 | `ops.mixed_quant_sparse_flash_mla`（`cannbot_dsl`） | 复用 | A5 原生混合精度双 KV 稀疏 Flash MLA，单次调用同时读取 MXFP8 窗口缓存（`ori_kv`）与 MXFP4 长程压缩缓存（`cmp_kv`），结合各自稀疏索引、有效长度、独立页表与 `sinks` 完成稀疏注意力计算。 | 在 `attention/dsa_v41.py:_forward_tree_a5` 中传入追加固定尾列的验证页表 `verify_bt[n_req, W+1]` 与按祖先生成的 `ori_sparse_indices`/`cmp_sparse_indices`，并置 `seqused_ori_kv=None`、`seqused_cmp_kv=None` 避免隐式线性因果裁剪。实现 **BS1~BS12 统一的单次双 KV 零拷贝树验证**，淘汰 A3 临时页搬运与双路 LSE 合并。 |
| 04 | MLA 调度元数据 | `ops.mixed_quant_sparse_flash_mla_metadata`（`cannbot_dsl` AICPU） | 复用（绑定层修改） | 在 AICPU 上根据查询/KV 长度规划 `mixed_quant_sparse_flash_mla` 的 36 AIC + 72 AIV 分核任务表（`int32[1024]`）。 | 算子本体未改；在 `ops/packaged_attention.py`、`mixed_quant_attention.py:build_smla_metadata` 补充暴露并透传 **`split_kv=False`**，并将 `dsa_v41.py` 中 `_a5_smla_length_rows` 改为零初始化，避免 `split_kv=True` 下读脏 HBM 规划越界 S2 tile 触发 Page Fault。纯树解码跳过线性元数据，按 `(n, n_req)` 共享构造一份元数据以适配 FULL ACLGraph 静态重放。 |
| 05 | 长上下文检索 | `ops.quant_lightning_indexer`（QLI）、`ops.quant_sparse_lightning_indexer`（QSLI）（`cannbot_dsl`） | 复用 | A5 原生 MXFP4 闪电索引器，利用 Cube 原生 FP4 E2M1 矩阵乘与 AIV ReLU/加权归约/流式 TopK，在全量压缩页（QLI，可选输出候选块）或 8 行折叠候选块（QSLI）内检索 Top-512。 | 新增 `models/deepseek_v41/indexer.py:select_tree_a5` 入口，将 `seqused_k` 严格限定为已提交历史前缀 `prefix_lens // ratio`，设 `mask_mode=0`、`cmp_residual_k=None`、**`return_value=True`**（链式无需返回分数）。仅检索已提交历史并带回精确前缀分数，供第 24 项与本路径可见私有祖先联合重排，隔离未验收兄弟节点。 |
| 06 | 检索调度元数据 | `ops.quant_lightning_indexer_metadata`、`ops.quant_sparse_lightning_indexer_metadata`（`cannbot_dsl` AICPU） | 复用 | 在 AICPU 上为 QLI / QSLI 生成 `int32[1024]` 的 LI/LD 分核调度元数据。 | 纯树解码跳过不使用的线性索引元数据，在 `select_tree_a5` 内按树查询边界 `cu_seqlens_q`、历史前缀长度 `seqused_k` 和 `mask_mode=0` 即时构造匹配树布局的调度参数。 |

### 3. Triton（15 项）

| 序号 | 模块 | 算子或函数 | 相对链式变化 | 算子本身功能 | 树侧改动及支持的功能 |
|---:|---|---|---|---|---|
| 07 | 候选选取（可选） | `fast_topk_logsumexp_triton`、`fused_select_candidates`（`ops/triton/spec_decode/tree/scoring.py`） | 新增（沿用树） | 分块在线计算词表 `logsumexp` 归一化与 TopK 候选选取（融合版一步完成候选选择）。 | 降低多父节点对全词表生成概率分布的显存带宽与计算开销（由 `VLLM_TREE_P1_SCORE_MODE` 控制，默认关闭走第 23 项）。 |
| 08 | 树剪枝与拓扑生成 | `prune_and_finalize_tree_layout_triton`（`ops/triton/spec_decode/tree/fused_layout.py`） | 新增（沿用树） | 按累计路径分数裁剪多层展开候选，并一次生成完整树拓扑表。 | 将多层展开的候选节点（如 D7/K8 的 56 个候选）裁剪至 Budget（如 15/10/8 个非根节点），生成 `parents`、`depths`、`ancestors`、`first_child`、`next_sibling` 及可见性信息。 |
| 09 | 树输入准备 | `fused_tree_spec_prep_kernel`（`ops/triton/v2/spec_decode/fused_spec_prep.py`） | 新增（沿用树） | 单内核融合构造树验证所需的 `input_ids`、请求映射、逻辑位置与物理槽位。 | 纯解码时一次将多分支打包进单次目标前向，使同深度兄弟共享逻辑 RoPE 位置且互不冲突。 |
| 10 | Engram 哈希 | `_engram_req_index_kernel`、`_hash_ids_kernel`（`ops/triton/engram_hash.py`） | **修改** | 沿历史序列窗口计算 Engram n-gram 哈希 ID，供外部记忆查表使用。 | 保留 `_engram_req_index_kernel`；**修改 `_hash_ids_kernel` 本体**增加 `parents` / `tree_mode` 参数并新增 `tree_hash_ids` 入口。计算 n-gram 时沿父链回溯（越过根节点后再读历史上下文），防止展平数组中相邻兄弟 token 混入哈希。 |
| 11 | **A5 私有槽位生成** | `_build_a5_scratch_slots_kernel`（`ops/triton/spec_decode/tree/a5_packed_pages.py`） | **新增（A5 专属）** | 根据每请求分配的尾部物理 scratch 页号与行分区偏移（`lane_stride`，如 16 行/请求），计算各树节点的扁平槽位 `flat_slots`（int64）和二维坐标 `coords_2d[N, 2]`（int32）。 | 支持多请求安全共享尾部物理 scratch 页内互不重叠的行分区（BS12 总预留仅 ~10.1 MiB，对比每请求独享整页降幅 ~83%）；对 C2（`ratio=2`）非发射奇偶位置输出 `-1` 跳过写入，驱动第 01、15 项零拷贝写入。 |
| 12 | **A5 固定尾列可见性索引** | `_build_a5_fixed_tail_indices_kernel`（封装为 `build_a5_tree_ori_indices`、`build_a5_tree_cmp_short_indices`，`a5_packed_pages.py`） | **新增（A5 专属）** | 为每个树节点生成滑动窗口（SWA，宽 128）或短上下文压缩层（CMP，宽 512，支持 C1/C2）的稀疏逻辑索引及有效长度；历史部分取 `[0, prefix)`，树祖先部分直接映射到固定尾列逻辑地址 `W * storage_bs + req_lane_offset + anc_local`。 | 将私有节点地址与动态前缀长度彻底解耦，满足 `verify_bt[n_req, W+1]` 100% ACLGraph 静态捕获要求；严格屏蔽兄弟与其他请求；当 `max_kv // ratio <= 512` 时直接生成 `cmp_sparse_indices` 跳过 QLI/QSLI 检索。 |
| 13 | C2 树压缩 | `_pool_c2_tree_kernel`（`ops/triton/compressor/compressor_triton.py`） | 新增（沿用树） | 在 2:1 长程压缩层（C2）中，从只读历史环形缓冲和当前树祖先投影中取配对项并加权汇聚。 | 支持多分支跨越 C2 奇偶压缩边界，验证期间只读历史环形状态，不污染已提交历史。 |
| 14 | C2 树提交 | `_commit_c2_tree_kernel`（`ops/triton/compressor/compressor_triton.py`） | 新增（沿用树） | 验收后按每条请求的最终接收路径与前缀长度，写回暂存的 C2 投影环形状态。 | 确保下一轮 C2 压缩只继承胜出分支的奇偶残余投影，落选分支零残留。 |
| 15 | MXFP4 索引 K 写入 | `_write_mxfp4_indexer_cache_kernel`（`write_mxfp4_indexer_cache`，`ops/triton/quantize_mxfp4_indexer.py`） | 复用 | 将旋转归一化后的索引 K 量化为 MXFP4（64 B/行）+ E8M0 scale（4 B/行），按 `[N, 2]` 坐标写入索引缓存页。 | 树侧传入第 11 项生成的尾部 scratch 坐标 `coords_2d`（C2 非发射行为 `-1` 跳过），将节点索引写入私有暂存区，且**验证阶段不写 8 行折叠视图**，避免污染 QSLI 历史缓存。 |
| 16 | MXFP4 索引 Q 量化 | `_quantize_mxfp4_indexer_kernel`（`quantize_mxfp4_indexer`，`ops/triton/quantize_mxfp4_indexer.py`） | 复用 | 将索引查询向量 Q 动态量化为 MXFP4 数据与 E8M0 scale。 | 在 `select_tree_a5` 中为前缀 QLI/QSLI 及第 17/24 项私有祖先打分提供完全一致的量化查询 Q。 |
| 17 | **A5 MXFP4 反量化与祖先取行** | `_dequant_mxfp4_rows_kernel`、`_gather_dequant_ancestors_kernel`（`ops/triton/spec_decode/tree/a5_joint_topk.py`） | **新增（A5 专属）** | `_dequant_mxfp4_rows_kernel` 将 MXFP4 量化 Q 反量化为 FP32；`_gather_dequant_ancestors_kernel` 从尾部 scratch 页仅提取每节点 `<= max_q` 个已发射私有祖先的 MXFP4 K/scale 并反量化为 FP32，同时产出固定尾列逻辑槽位号。 | 避免为树分支复制整段历史索引页，仅对极少数可见私有祖先提供与 QLI 量化口径完全对齐的打分输入，严格隔离兄弟分支。 |
| 18 | 树拒绝采样 | `greedy_tree_reject_kernel`（`ops/triton/spec_decode/tree/greedy_reject.py`） | 新增（沿用树） | 沿树的 `first_child` / `next_sibling` 拓扑逐层比对草稿 token 与目标采样 token，搜索最长匹配路径。 | 每条请求在多分支中选出唯一接收路径、终点节点、接受长度与额外目标 token（上游同步支持 `t0` `argmax` 与非零温度 `categorical_sample`）。 |
| 19 | **A5 打包私有行直拷提交** | `commit_packed_scratch_rows_direct`（`ops/triton/spec_decode/tree/node_commit.py`） | **新增（A5 专属）** | 按 12 字段描述符（含 `scratch_page`、`lane_offset`、`qsl_req`、目标历史页表、`ratio`、行字节宽），以字节流方式将接收路径上的打包行从尾部 scratch 页直接拷贝至正式历史页。 | 统一提交 A5 四类异构打包平面——SWA（544 B）、CMP（320 B）、Index K（64 B）、Index scale（4 B），按 C1/C2 发射规则过滤；同时支持 eager 与 `TreePostGraph` 捕图，保证落选分支零污染。 |
| 20 | **A5 获选索引坐标生成** | `build_accepted_index_slots_kernel`（`ops/triton/spec_decode/tree/node_commit.py`） | **新增（A5 专属）** | 根据胜出路径 `winner`、祖先表、深度与历史页表，生成固定形状 `[n_req * max_q, 2]` 的已提交索引行 `(page, row)` 坐标表（未接收/非发射位填 `-1`）。 | 为提交后刷新 8 行折叠索引视图提供静态形状坐标输入，解决 `chain_pack` 无法直接对 `ratio=8` 折叠视图行级提交的问题，可直接捕获进 `TreePostGraph`。 |
| 21 | 8 行折叠索引刷新 | `_fold_indexer_rows`（`fold_indexer_cache_rows`，`ops/triton/fold_indexer_cache.py`） | 复用 | 将 8 行的 MXFP4 索引 K（64 B）与 scale（4 B）交织折叠为 544 B/组的 QSLI 视图（`k_cache_folded`）。 | 链式在前向实时刷新；树侧改为**提交后（Post-Commit）增量刷新**，消费第 20 项坐标仅更新受影响的折叠组，保持未修改 lane 与落选分支零污染。 |

### 4. TileLang（0 项）

已在目标 A5 PR 环境中逐模块核实：当前 `dsv41-a5-port` 树投机代码与预装外部 `ops.*` 算子包均**无 TileLang 调用**；外部 `ops.*` 包（`mixed_quant_sparse_flash_mla`、`quant_lightning_indexer`、`quant_sparse_lightning_indexer` 及其 metadata）实际使用 **`cannbot_dsl`**（AIC/AIV + AICPU）实现。

### 5. PyTorch（2 项）

| 序号 | 模块 | 算子或函数 | 相对链式变化 | 算子本身功能 | 树侧改动及支持的功能 |
|---:|---|---|---|---|---|
| 22 | DSpark 草稿前向 | `compute_draft_logits`、`_project_shared_kv`（`models/deepseek_v41/dspark.py`、`worker/v2/spec_decode/tree/speculator.py`） | 复用 | 基于目标模型辅助层隐藏状态执行 DSpark 并行草稿前向，生成各深度草稿 logits 与共享 SWA KV。 | 树侧读取 DSV4.1 辅助层配置、校验隐藏状态并按 SWA 层名绑定共享 KV 组，使同一深度的多条树分支共用一次草稿骨干前向输出。 |
| 23 | Markov 校正与候选打分 | `markov_embed`、`markov_bias`、`log_softmax`、`topk`（`worker/v2/spec_decode/tree/scoring.py`、`builder.py`） | 复用 | 将前序 token 的低秩 Markov 偏置叠加到草稿 logits，经 FP32 `log_softmax`、`topk` 与词表映射得出下一层候选分布。 | 相比链式每深度仅对单父节点顺序校正，树侧扩展为同深度多候选父节点并行打分，支撑多分支并行展开（可选切换至第 07 项融合版）。 |

### 6. 混合实现：Triton + PyTorch（2 项）

| 序号 | 模块 | 算子或函数 | 相对链式变化 | 算子本身功能 | 树侧改动及支持的功能 |
|---:|---|---|---|---|---|
| 24 | **A5 联合 TopK** | `merge_a5_tree_indexer_topk`（`ops/triton/spec_decode/tree/a5_joint_topk.py`：含第 17 项 Triton 内核 + PyTorch `bmm` / `relu` / `cat` / `topk` / `gather`） | **新增（A5 专属）** | 将已提交前缀 QLI/QSLI 返回的 512 个胜出分数与当前路径 `<= max_q` 个已发射私有祖先的实时打分合并重排，产出最终 Top-512 索引与有效长度。 | 在长上下文层（`max_kv // ratio > 512`）让本路径刚生成的树祖先参与长程注意力竞争并直接输出固定尾列逻辑索引，无缝喂给第 03 项单次双 KV MLA，其他分支不参与竞争。 |
| 25 | 下一轮状态重排 | `compact_tree_query_along_path`、`gather_tree_cache_rows`、`scatter_tree_cache_rows_`（`worker/v2/spec_decode/tree/transport.py`） | 新增（沿用树） | PyTorch 计算源/目标行索引，按张量布局调用 Triton 或 `torch_npu` 搬运接收路径对应的行。 | 将树中不连续的接收路径 `hidden_states`、辅助特征与位置压紧恢复为线性前缀，供下一轮 DSpark 草稿前向使用并避免原地别名覆盖。 |

---

## 三、相对 A3（`DSV4.1算子需求.md`）的淘汰与替换对照

由于 A5 原生支持 MXFP8/MXFP4 打包缓存与单次双 KV `mixed_quant_sparse_flash_mla`，以下在 A3 树投机中使用的算子在 A5 路径上**已不再调用**或被替换：

| A3 树投机算子 | A5 现状 | 原因 / 替代方案 |
|---|---|---|
| `gather_tree_rows_fast` | **淘汰** | A3 BS12 每层需重排 ~120 MiB BF16 临时页；A5 通过尾部行分区私有页 + 固定尾列页表实现零拷贝读取。 |
| `_pack_swa_long_indices`、`_lse_merge`、`lse_merge_and_inv_rope_triton` | **淘汰** | A5 `ops.mixed_quant_sparse_flash_mla` 在 BS1~BS12 均原生单次完成 SWA + CMP 双 KV 注意力，无需 640 宽打包或两路 LSE 合并。 |
| `o3.py`（`joint`）、`o1_private.py`（O1/O2） | **未启用** | 面向 A3 BF16 布局的特化算子，A5 统一走零拷贝打包路径。 |
| `build_tree_swa_indices_triton`、`build_tree_cmp_short_indices_triton` | **替换** | 替换为第 12 项 `_build_a5_fixed_tail_indices_kernel`（固定尾列逻辑地址）。 |
| `gather_indexer_kv_and_scale_triton`、`_post`（INT8 `fast_joint_topk.py`） | **替换** | 替换为第 17/24 项 MXFP4 `a5_joint_topk.py`（`merge_a5_tree_indexer_topk`）。 |
| `commit_node_rows_direct` | **替换** | 替换为第 19/20 项 `commit_packed_scratch_rows_direct` + `build_accepted_index_slots_kernel` + 第 21 项 `fold_indexer_cache_rows`。 |
| `npu_scatter_nd_update_sk`、`npu_dynamic_quant`、`_quantize_indexer_query_kernel`、`npu_quant_lightning_indexer_v3`、`npu_sparse_flash_mla` | **替换（平台原生）** | 对应 A5 原生 `kv_compress_epilog_v2`、`quantize_mxfp4_indexer`、`write_mxfp4_indexer_cache`、`ops.quant_(sparse_)lightning_indexer`、`ops.mixed_quant_sparse_flash_mla`。 |

---

## 四、配套非算子层关键改动（框架与图调度）

以下修改属于内存布局、批次路由与 ACLGraph 调度层（不新增设备计算核），配合上述算子完成 A5 端到端树投机：

1. **尾部私有页预留与隔离**（`models/deepseek_v41/cache_config.py`、`worker/v2/attn_utils.py`、`worker/v2/utils.py`）：在物理缓存尾部 `[num_blocks, total_blocks)` 预留不交由调度器管理的 scratch 页，共享同一基址与 `block_stride`；对 `AscendV2KVBlockZeroer` 仅暴露 `[:num_blocks]` 切片。
2. **混合 Batch 分相路由**（`attention/dsa_v41.py`、`worker/v2/model_runner.py`）：修复 mixed-batch 下 `query_cu_cpu` 越界，拆分为 prefill（线性路径）与 decode（树路径）两阶段执行，并在 `_build_mixed_tree_metadata` 中透传子 builder 的设备元数据任务。
3. **多 DP FULL ACLGraph 锁步预捕获与元数据裁剪**（`worker/v2/spec_decode/tree/full_graph.py`、`worker/v2/aclgraph_utils.py`、`speculator.py`、`model_runner.py`）：支持 `FULL_DECODE_ONLY` 与 `decode_query_len = 1 + budget`；实现多 DP 锁步 3-regime `(512, 1024, 8192)` 预捕获与不均衡 batch 的 dim-0 prefix copy；将 A5 树路径 `GraphMetadata.update` 每步拷贝裁剪至仅 `block_table` + `cos/sin`。

**阅读提示**　构树 TopK（如 4/6/8）控制每层候选宽度，索引 Top-512 控制长上下文稀疏检索，二者用途不同。以上分类仅描述源码与算子实现口径，不能直接据此推算各算子在实机上的耗时占比。
