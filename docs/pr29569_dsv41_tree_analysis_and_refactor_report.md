# vllm-ascend PR #29569 深度解析、架构对比、调用链审计与上库重构指南

> [!NOTE]
> **文档说明与数据基准**：本文所有数据、PR 编号、Commit SHA、文件路径、增删行数、类名/方法名与审计结论均严格核对自原始 diff 与上游基线提交（`vllm-ascend@50fff5b53`、`vllm@61a780da7`）。当前 PR #29569 的最新提交 `62c33d91d` 尚未在 Ascend 950 硬件完成端到端编译与验证（PR 描述中标注 4 项 NPU 测试跳过、全模型验证待完成），文中涉及的性能数据均明确区分“早期分支实测值”与“当前 HEAD 待验证状态”。

---

## 目录

1. [核心速览与“初学者第一课”](#1-核心速览与初学者第一课)
2. [PR #29569 全景拆解（30 个文件分 6 层逐一教学）](#2-pr-29569-全景拆解30-个文件分-6-层逐一教学)
3. [三份 PR 架构类图与端到端时序图](#3-三份-pr-架构类图与端到端时序图)
4. [PR #29569 vs PR #28517 vs PR #23324 深度横向对比](#4-pr-29569-vs-pr-28517-vs-pr-23324-深度横向对比)
5. [调用逻辑一致性与缺陷深度审计](#5-调用逻辑一致性与缺陷深度审计)
6. [符合 vLLM-Ascend 上库规范的重构路线图](#6-符合-vllm-ascend-上库规范的重构路线图)

---

## 1. 核心速览与“初学者第一课”

### 1.1 一句话看懂三个 PR 的关系

- **PR #23324（底座 / Foundation）**：在 `vllm-ascend` MRV2 架构上搭建了 **MegaTree 树状投机解码底座**，率先支持 `Qwen3_5ForConditionalGeneration`（BF16，Hybrid GDN + FA3）搭配 `DFlash2DraftModel`（`method="dflash"`）。共 59 commits、**38 files**、**+2475 / -37**。
- **PR #28517（上库典范 / Reference Peer）**：基于 #23324，为 `GlmMoeDsaForCausalLM`（GLM-5.3 W4A8C8，DSA/SFA + FP8 Indexer）接入 `DFlash2DraftModel`。共 6 commits、**27 files**、**+1201 / -77**，**对 `model_runner.py` 零改动**，是稀疏注意力模型复用 MegaTree 的参考样板。
- **PR #29569（本文剖析与重构对象）**：同样基于 #23324（基线 `50fff5b53`，对应 vLLM `61a780da7`），尝试为 `DeepseekV41ForCausalLM`（DeepSeek-V4.1，A5 原生 Packed DSA + C2 Compressor + Engram）接入 `DeepseekV41DSparkModel`（`method="dspark"`）。共 3 commits（`b320e9fc9`、`ed265e4a1`、`62c33d91d`）、**30 files**、**+1784 / -32**，但存在架构反向侵入、Triton 核函数 Ascend 兼容性缺陷、测试/文档被剥离以及与 #28517 直接冲突等问题。

### 1.2 从“线性投机”到“树投机”：一个迷你例子讲透

在常规自回归解码里，大模型每步只吐 1 个 token，像“一字一顿写作文”。**投机解码（Speculative Decoding）** 的思路是：先派一个轻量的“草稿模型（Draft Model）”一口气猜好几个后续 token，再交给“目标大模型（Target Model）”一次前向并行验收。

- **线性投机（Linear Spec Decode）**：草稿模型只猜**一条单链**，比如根 token `A`（已确认）后面猜 `A -> B -> C -> D`。一旦 `B` 猜错了，后面的 `C`、`D` 全军覆没，只能接受 `A` 和修正后的新 token。
- **树状投机（Tree Spec Decode）**：草稿模型不再只押注一条路，而是按概率展开一棵**候选树**。看下面这棵迷你树（预算 `budget=5`，深度 2）：

```text
历史已提交: ... -> [X] -> [Y]
本步验证树（node 0 是根，node 1~5 是草稿节点）:

  depth 0:   node 0: A (root, parent=-1)
            /           \
  depth 1: node 1: B    node 2: E     (都是 A 的儿子，互为兄弟 Siblings)
           (parent=0)   (parent=0)
          /      \          |
  depth 2: node 3: C  node 4: D  node 5: F
           (parent=1) (parent=1) (parent=2)
```

把这 6 个节点拉平（flatten）成一个长度为 6 的查询向量一次性送入目标模型验证：
- 即使 `B` 没猜中，只要 `E` 猜中了，就能沿 `A -> E -> F` 继续走下去，大幅提高**平均接受长度（Acceptance Length, AL）**。
- 目标模型验证完后，只选出**唯一一条被接受的路径**（例如 `A -> E -> F`），把 `B`、`C`、`D` 这些落选分支丢弃。

### 1.3 为什么稀疏注意力与压缩缓存模型（DSV4.1 / GLM-5.3）比稠密模型（Qwen3.5）难得多？

对于稠密注意力模型（如 PR #23324 的 Qwen3.5），只要构造一张自定义可见性掩码 `fa3_custom_mask`（告诉 `node 3: C` 只能看到历史 `X, Y` 以及自身祖先 `A, B, C`，绝不能看到兄弟 `E, F` 或堂兄弟 `D`），问题就解决了一大半。

但 DeepSeek-V4.1（DSV4.1）和 GLM-5.3 带有硬件高度定制的稀疏/压缩特性，给树投机带来了 **5 个核心难题**：

#### 难题 1：兄弟 KV 冲突（Sibling KV Collision）
在上面的迷你树里，`node 1: B` 和 `node 2: E` 的树深度（position）都是 `depth 1`！
- 如果按传统线性缓存方式写入，`position = pos(Y) + 2` 只对应**一个物理槽位（slot）**。
- `B` 写进去，紧接着 `E` 就会把 `B` 覆盖掉！`node 3: C` 回看 `depth 1` 时，读到的竟然是陌生兄弟 `E` 的 Key/Value！

#### 难题 2：尾部 Scratch 页与直写提交（Tail Scratch Pages & Direct Commit）
怎么彻底避免兄弟互相踩踏？PR #29569 的核心灵感是把 KV 显存池切成前后两段：
- **前半段 `[:logical]`（逻辑历史区）**：Scheduler 正常管理，只存放已经尘埃落定的历史 token，**验证期间绝不直接污染**。
- **后半段 `[logical:physical]`（尾部私有 Scratch 平面）**：额外预留一截临时草稿页，每个请求分到一条独立的“泳道（`LaneLayout`）”。验证时 `B` 和 `E` 各自写入属于自己的私有槽位，互不干扰。
- **提交回写（Direct Commit）**：采样器拍板接受 `A -> E -> F` 后，再启动 Triton 核函数（`commit_packed_scratch_rows_direct`），把 `A`、`E`、`F` 这几个获胜节点的 KV 行从尾部 Scratch **精准拷贝回**前半段的永久历史页。落选的 `B`、`C`、`D` 原地遗忘，下步直接覆写，零额外清理开销。

> [!TIP]
> **生活化类比**：把 KV Cache 想象成一本“正式账本”。线性投机就像直接在正式账本上用铅笔打草稿；树投机如果这么干，两个平行方案写在同一页就糊成一团了。**尾部 Scratch 页**相当于每人发一张独立便利贴（私人草稿页），等老板拍板选了方案 `A -> E -> F`，财务再把那张获胜便利贴上的数字抄回正式账本。

#### 难题 3：C2 Ratio-2 压缩缓存（Compressed KV Ring）
DeepSeek-V4.1 为了省显存，使用了 **C2 压缩机制（`ratio=2`）**：每积累 2 个连续位置的 token（即满足 `(pos + 1) % ratio == 0` 的“发射位置”），才将它们两两合并压缩成 1 条压缩 KV 行写入环形缓冲区（ring）。
- 在树上，如果一个节点处于发射位置，它要跟谁合并？答案是它在树上的**父节点**（`predecessor_rows`）！例如上图中若 `depth 2` 触发压缩，则 `C` 要和 `B` 合并，`F` 要和 `E` 合并，绝不能按数组顺序拿 `F` 和 `D` 合并。
- **PR #29569 的做法**：`compressor.pool_tree` 按每个树节点单独只读合并（`max_query_len=1`），**先不修改物理 C2 Ring**，而是把待写入项记入 `plan["rings"]`，等验证选出唯一获胜路径后，再通过 `write_pcp_ring_rows` 一次性落盘。

#### 难题 4：折叠 8 行索引器（Folded 8-Row Indexer）
DeepSeek-V4.1 的原生稀疏注意力（A5 Native Packed DSA）会对历史 KV 建立索引器缓存（IndexK）并用 MXFP4（E2M1）量化加速打分。为了匹配 Ascend 硬件向量化带宽，它的索引缓存存在一种“**折叠 8 行布局（folded 8-row layout）**”（每组包含 64B key + 4B scale，按 8 行打包存放）。
- 这导致树投机做 Top-512 稀疏筛选时不能直接把私有草稿塞进原始 QLI/QSLI 算子，而是拆成两步：
  1. **前缀部分**：只对已提交的历史区（`mask_mode=0`）跑标准 QLI / 折叠 8 行 QSLI，拿到历史 Top-512；
  2. **树内私有祖先部分**：用自定义 Triton 核函数（`a5_joint_topk.py`）对每个节点的**私有祖先**做 MXFP4 反量化打分，再与历史 Top-512 增量归并 compaction！
- 同时，直接回写历史页的 `node_commit.py` 也必须区分标准 512B 块和折叠 8 行（64B key + 4B scale）两种物理布局。

#### 难题 5：Engram 父链哈希（Engram Parent-Link Hashing）
DeepSeek-V4.1 的 Engram 模块需要回溯前 `n` 个 token（n-gram shift）来计算哈希特征。
- 线性序列里“前 `k` 个 token”就是数组下标 `idx - k`。
- 在树里，节点 `node 5: F` 的前 1 个 token 是 `E`（`node 2`，即它的父节点），前 2 个 token 是 `A`（`node 0`），前 3 个 token 才跨越树根落到已提交历史 `Y`（`lookback_token_ids`）！
- 因此 `engram_hash.py` 的 `_hash_ids_kernel` 必须顺着 `tree_parents` 指针一步步往树根回跳，跳出树根后再回退查询 `lookback_token_ids`。

#### 附加机制：ACLGraph 固定地址分桶暂存（Fixed-Address Bucket Staging）
Ascend 昇腾的 **ACLGraph（类似 CUDA Graph）** 会把整段算子下发和张量的**显存首地址**静态录制成图。重放（Replay）时不能新建张量，否则图里指针仍指向旧地址。
- PR #29569 的解决思路是在图捕获阶段为每个 batch size 桶 `n` 预分配一组固定显存地址的张量容器 `self.buckets[n]`（`_capture_plan`）；
- 每次真正执行 FULL 图重放前，用 `_stage_plan` 把当前步的树结构、掩码、描述字原地 `copy_` 进这个固定桶里，再触发图重放。

### 1.4 `vllm-ascend` MRV2 基本骨架速览

理解后面的代码与类图，只需记住这 6 个角色的分工链条：

```text
Scheduler (调度器)
  │  分配 logical KV block，决定本步跑哪些请求（prefill / decode）
  ▼
NPUModelRunner (总指挥)
  │  驱动 prepare_inputs -> prepare_attn -> forward -> sample -> propose
  ▼
ModelState (模型专属状态管家，如 EngramModelState / AscendTreeDSAModelState)
  │  管理模型私有 KV/元数据/图缓存，把公共输入转成模型专属注意力参数
  ▼
AttentionMetadataBuilder & Impl (注意力构建器与计算实现)
  │  构建 block_table、slot_mapping、SWA/Index 元数据并调用 NPU 算子
  ▼
Speculator (草稿提案员，如 DFlash2 / DSparkTreeSpeculator)
  │  基于本步隐藏状态和已接收 token，为下一步生成候选树
  ▼
RejectionSampler (树拒绝采样器，如 TreeRejectionSampler)
     核对目标模型 logits，选出唯一获胜路径供 Commit 回写
```

> [!IMPORTANT]
> **社区黄金设计原则（PR #23324 & #28517 确立）**：总指挥 `NPUModelRunner` 和通用 `default.py` 应当尽量保持“模型无关、干净稳定”。所有特定模型的树验证状态、物理/逻辑 KV 视图切换、私有元数据注入，都应该封装在各自专属的 `ModelState` 子类和 `ModelSpecificAttnMetadata` 协议里！

---

## 2. PR #29569 全景拆解（30 个文件分 6 层逐一教学）

PR #29569 共改动 **30 个文件（+1784 / -32）**，我们可以把它们按职责从外到内清晰划分为 **6 层**。下面逐一拆解全部 30 个文件，不遗漏任何一个。

### 第 1 层：配置与分发入口（4 个文件）

这一层是“总开关与路由器”：解析用户配置、决定该走哪种树注意力后端、选哪个草稿提案器，以及修正分布式集合通信条件。

| # | 文件路径 | 行数 | 类型 | 扮演角色与核心改动 |
|---|---|---|---|---|
| 1 | `vllm_ascend/attention/tree_attention/common_tree.py` | +63/-14 | mod | 给 `TreeSpecConfig` 新增 `topk: int \| None`（范围 1..16）、`uses_sparse_tree` 属性（判断 `self.topk is not None`）、`tree_fa3_enabled()`、`get_sparse_tree_config()`、`_validate_dspark()`，并在 `validate_sampling_params()` 中强制要求 greedy（`temperature == 0`）。 |
| 2 | `vllm_ascend/attention/backend_selector.py` | +2/-2 | mod | 将 `_resolve_tree_fa3_backend()` 的判断条件从 `tree_spec_enabled` 改为 `tree_fa3_enabled`，避免 DSV4.1 被强行切到 FA3 Tree 后端，而是保留原生 DSA V4.1 后端。 |
| 3 | `vllm_ascend/worker/v2/spec_decode/__init__.py` | +9/-0 | mod | 在 `init_speculator()` 中拦截 `DSparkSpeculator`：若 `get_sparse_tree_config(vllm_config)` 非空，则返回 `DSparkTreeSpeculator(vllm_config, device, tree)`。 |
| 4 | `vllm_ascend/utils.py` | +4/-0 | mod | 当 `uses_sparse_tree` 为真时，强制 `should_skip_allreduce_across_dp_group()` 返回 `False`，防止 MC2 通信组件 `TokenDispatcherWithMC2` 使用非零 `global_bs` 而丢弃树前缀掩码。 |

### 第 2 层：草稿模型树提案（3 个文件）

这一层负责让 DSpark 草稿模型“一次展开一棵最优候选树”，而不是单条链。

| # | 文件路径 | 行数 | 类型 | 扮演角色与核心改动 |
|---|---|---|---|---|
| 5 | `vllm_ascend/worker/v2/spec_decode/tree/scoring.py` | +99/-0 | add | 实现基于 **Best-First** 的树候选打分器：`best_first_capacities(budget, topk, depth)` 计算每层紧凑容量上界；`select_candidates()` 做全词表 `log_softmax` 归一化并取 top-k 边得分；`BestFirstTable` 预分配固定 batch-major 工作区，通过 `populate()` 和 `_pack_level()` 逐层执行带父节点条件的 Markov 打分（`markov_embed`、`markov_bias`、`map_draft_to_target`）。 |
| 6 | `vllm_ascend/ops/triton/spec_decode/tree/mega_tree.py` | +37/-3 | mod | 扩展 PR #23324 的 `_build_tree_best_first_kernel` 与 `build_tree_from_sorted_child_scores`，新增可选参数 `child_counts` 和 `num_nodes`，用于支持 DSpark 有界/可能提前耗尽的候选前沿（记录实际 `selected` 数量，未用尾部填充 `token=0, parent=-1`）。 |
| 7 | `vllm_ascend/worker/v2/spec_decode/tree/dspark.py` | +132/-0 | add | 定义 `DSparkTreeSpeculator(AscendDSparkSpeculator)`：重写 `_num_graph_context_tokens` 为 `min(num_reqs * (budget+1), max_num_tokens)`；重写 `_sample_sequential` 用 `BestFirstTable` + `build_tree_from_sorted_child_scores` 构树（可被捕获进草稿模型 FULL ACLGraph）；重写 `propose` 先检查 `tree_committed` 再执行去重版 `compact_draft_inputs`，并把新生成的 `_parents`/`_counts` 发布到 `spec_tree_parents` 与 `tree_verify_state.num_nodes`；在 `add_request` 中重置被复用的槽位；将 `commit_spec_tree` 转发给 `model_state.commit_tree_step`。 |

### 第 3 层：显存预算与尾部 Scratch KV 布局（5 个文件）

这一层把物理显存池划分成“正式账本（logical）”和“私人便利贴（tail scratch）”，并确保零散的 SWA、LongKV、IndexK 等多层缓存彼此不重叠。

| # | 文件路径 | 行数 | 类型 | 扮演角色与核心改动 |
|---|---|---|---|---|
| 8 | `vllm_ascend/worker/worker.py` | +16/-0 | mod | 在 `_apply_kvpp_memory_budget()` 中扣除 `tree_tail_layout()` 预留的字节数，使 Scheduler 计算逻辑块数时不会把尾部 Scratch 页当成可用历史块。 |
| 9 | `vllm_ascend/models/deepseek_v41/cache_config.py` | +49/-0 | mod | 新增 `tree_tail_layout()` 为每个共享底层内存槽位计算互不重叠的尾部页偏移（Long KV + split indexer + folded indexer 共享偏移 0，每个 SWA alias 分得后续独立区间）；`tree_worker_allocation()` 将物理池扩大为 `logical.num_blocks + extra`，并在层对象上挂载 `layer.tree_cache_blocks = (logical, physical)` 与 `layer.tree_scratch_base = logical + offset`。 |
| 10 | `vllm_ascend/worker/v2/attn_utils.py` | +13/-2 | mod | 将 `_allocate_kv_cache` 守卫改为 `tree_fa3_enabled`；在 `allocate_kv_cache_main` 的 unified KV 分支调用 `tree_worker_allocation`（非 unified 直接报错）；把 `pure_tree_decode` 与 `tree_batch` 透传给 `build_attn_metadata` 再进入 `AscendDSAV41MetadataBuilder`。 |
| 11 | `vllm_ascend/worker/v2/utils.py` | +26/-0 | mod | 新增 `logical_kv_cache(layer, name, cache, num_blocks)` 将物理张量切片回 `[:logical]`；在 `AscendV2KVBlockZeroer.__init__` 中调用该函数，防止清零器越界操作或浪费时间清零尾部 Scratch。 |
| 12 | `vllm_ascend/worker/v2/spec_decode/tree/kv_binding.py` | +147/-0 | add | 核心 Scratch 几何映射模块：`LaneLayout`（按行分区的泳道，宽度对齐到 `max(16, next_pow2(width))`）、`A5PlaneScratch`、`allocate_a5_scratch_plane()`、`build_a5_verify_block_table()`（在 block table 末尾追加 1 列私有 Scratch 页 ID）、`scratch_write_slots()`（为兄弟分配唯一槽位，并满足发射条件 `(pos+1)%ratio==0`）、`window_indices()`（SWA 读取已提交历史 + 尾列中当前节点自身的祖先）、`attach_tree_plan()`，以及为每个 `(plane, req)` 生成 11-word int64 描述字的 `CachePlane`。 |

### 第 4 层：目标模型验证编排与 Runner/State 管道（5 个文件）

这一层把“树验证计划”串进 `vllm-ascend` MRV2 的执行循环中。**同时也是 PR #29569 侵入度最高、与社区规范偏离最明显的一层。**

| # | 文件路径 | 行数 | 类型 | 扮演角色与核心改动 |
|---|---|---|---|---|
| 13 | `vllm_ascend/worker/v2/input_batch.py` | +2/-0 | mod | 在 `AscendInputBatch` 上新增两个字段：`tree_plan: dict \| None = None` 与 `tree_committed: bool = False`。 |
| 14 | `vllm_ascend/worker/v2/spec_decode/tree/verify_state.py` | +237/-0 | add | 目标验证状态中枢：定义 `TreeShape`、`TreeMixedBatch`（校验 prefill / prompt-tail / zero-draft / tree 混合批）、`_ancestry()`（生成根到叶子的祖先矩阵）、`_capture_plan()` / `_stage_plan()`（FULL ACLGraph 固定地址分桶暂存），以及 `DSparkVerifyState`（提供 `reset`、`prepare_step`、`_live_plan` 恢复被 `_apply_parents` 覆盖的 `-1` 哨兵值、`commit_step`）。 |
| 15 | `vllm_ascend/worker/v2/model_runner.py` | +54/-1 | mod | **9 个侵入 hunk**：`_should_skip_dp_metadata_sync` 返回 `False`；`load_model` 把 `speculator.tree_verify_state` 强行挂到 `model_state` 上；`_init_tree_copy_views` 把 `kv_caches_by_layer` / `kv_caches` 裁剪回逻辑块视图；`capture_model(profile_only=True)` 调用 `verify.reset()`；`gather_batch_req_state` 将非均匀/prefill/截断批强制退回 Eager；`ModelAclGraphManager` 工厂限制图模式只能是 `FULL_DECODE_ONLY` 或 `NONE`。 |
| 16 | `vllm_ascend/worker/v2/model_states/default.py` | +3/-0 | mod | 在全局 `build_metadata()` 调用中直接透传 `tree_batch` 和 `pure_tree_decode` 两个布尔标志。 |
| 17 | `vllm_ascend/models/deepseek_v41/engram/model_state.py` | +46/-0 | mod | 直接修改共享的 `EngramModelState`：`__init__` 中新增 `engram_tree_parents` / `engram_tree_num_nodes` 图缓存；重写 `initialize_kv_cache`；新增 `commit_tree_step` 与 `take_draft_counts`；在 `prepare_attn` 中挂载 `verify.prepare_step` 与 `attach_tree_plan`；在 `prepare_engram_inputs` 中暂存树哈希输入。 |

### 第 5 层：DeepSeek-V4.1 原生注意力、压缩器、索引器与 Engram 适配（11 个文件）

这一层是算子与模型内部语义的核心适配区，让 DSV4.1 的每个特色部件都“认识树结构”。

| # | 文件路径 | 行数 | 类型 | 扮演角色与核心改动 |
|---|---|---|---|---|
| 18 | `vllm_ascend/attention/dsa_v41.py` | +27/-4 | mod | 在 `AscendDSAV41Metadata` 中加入 `tree_plan` 与 `tree_scratch`；在 `_get_layer_metadata` 调用 `bind_tree_caches`，在 `_compress_and_write_caches` 调用 `compressor.pool_tree`，在 `_can_use_mqa` 禁用 MQA，在 `_forward_attention` 调用 `prepare_tree_attention`；新增 `_pure_tree_decode` 跳过线性槽位/因果 SWA 索引/线性 QLI 元数据与 `prepare_step_metadata`；修复 `_request_counts` 在 `tree_batch` 上使用 `num_actual_reqs`。 |
| 19 | `vllm_ascend/models/deepseek_v41/tree_metadata.py` | +158/-0 | add | 实现 `bind_tree_caches()`（把 SWA/LongKV/IndexK(+`_folded`) 写入重定向到私有 Scratch，混合 prefill 仍保留线性写入，并注册 `CachePlane`）、`_verify_table()`（缓存带尾列的 block table）、`prepare_tree_attention()`（计算 SWA `window_indices`，等待上游 `DeviceMetadataStage.ATTENTION` 任务完成后调用 `ops.mixed_quant_sparse_flash_mla_metadata`，拷贝进 `a5_smla_plans[ratio]` 缓冲并返回替换后的 metadata）。 |
| 20 | `vllm_ascend/models/deepseek_v41/compressor.py` | +28/-0 | mod | 新增 `pool_tree`：利用 `predecessor_rows(plan)` 为每个树节点单独执行 C2 ratio-2 池化（`max_query_len=1`），不原地修改物理 C2 Ring，而是延迟追加进 `plan["rings"].append((ring, projected, blocks))`。 |
| 21 | `vllm_ascend/models/deepseek_v41/indexer.py` | +139/-0 | mod | 在 `select_projected` 中遇到 `tree_plan` 时路由至 `_select_tree`：混合批先跑线性 `run_a5_indexer`；接着执行仅前缀（`mask_mode=0`）的 QLI / 折叠 8 行 QSLI；最后调用 `merge_a5_tree_indexer_topk` 将前缀 Top-512 与已发射的私有树祖先合并。 |
| 22 | `vllm_ascend/ops/triton/spec_decode/tree/a5_joint_topk.py` | +232/-0 | add | 提供 `merge_a5_tree_indexer_topk` 及其 2 个 Triton 核函数：`_score_private_kernel`（4-tile E2M1 反量化，对私有祖先执行 MXFP4 打分）和 `_merge_private_kernel`（增量 Top-512 归并与 compaction）。**注意：当前包含运行时 `if` 分支导致 Ascend 编译隐患（见第 5 章 P0 #1）。** |
| 23 | `vllm_ascend/models/deepseek_v41/decoder_replay_state.py` | +8/-0 | mod | 保存 `self.tree_enabled` 并在 `prepare()` 开头提前返回——因为线性 replay compaction 无法表达树兄弟的归属关系。 |
| 24 | `vllm_ascend/models/deepseek_v41/engram_lifecycle.py` | +8/-0 | mod | 新增 `tree_hash_inputs(batch)`，从 batch 中提取 `tree_parents` 与 `tree_num_nodes`。 |
| 25 | `vllm_ascend/models/deepseek_v41/engram/hash_state.py` | +32/-1 | mod | 注册 `tree_width=tree.budget` 的 warmup 签名；校验无槽位连续树张量并将 `TREE_WIDTH` 传给 `_hash_ids_kernel`。 |
| 26 | `vllm_ascend/ops/triton/engram_hash.py` | +19/-2 | mod | 修改 `_hash_ids_kernel`：对于批内 n-gram shift，沿着 `tree_parents` 指针回溯至树根；跨越树根后回退查询 `lookback_token_ids` 获取已提交历史 token。 |
| 27 | `vllm_ascend/models/deepseek_v41/model.py` | +48/-3 | mod | 将 `tree_parents` / `tree_num_nodes` 一路透传过 `captured_engram_inputs`、`_start_captured_engram`、`prepare_engram_inputs`（含 `record_stream`）以及 `forward`。 |
| 28 | `vllm_ascend/models/deepseek_v41/vl_model.py` | +4/-0 | mod | 在 `AscendDeepseekV41ForCausalLM.prepare_engram_inputs` 中透传 `tree_parents` / `tree_num_nodes`（`forward` 本身已通过 `**kwargs` 转发）。 |

### 第 6 层：已接受路径提交回永久历史（2 个文件）

当采样器拍板选出唯一获胜路径后，这一层负责“把便利贴上的数字抄回正式账本”。

| # | 文件路径 | 行数 | 类型 | 扮演角色与核心改动 |
|---|---|---|---|---|
| 29 | `vllm_ascend/worker/v2/spec_decode/tree/commit.py` | +68/-0 | add | 实现提交编排辅助函数：`build_descriptors`（组装拷贝描述字）、`ring_writes`（执行 C2 Ring 延迟写入）、`commit_rows`（统一驱动历史页直写与 C2 Ring 写入）和 `predecessor_rows`（为 C2 `pool_tree` 查询父行索引）。 |
| 30 | `vllm_ascend/ops/triton/spec_decode/tree/node_commit.py` | +74/-0 | add | 实现 Triton 核函数 `commit_packed_scratch_rows_direct`，直接将获胜节点在尾部 Scratch 里的 KV 行拷贝进永久历史页（支持标准 512B 块与折叠 8 行 64B key + 4B scale 布局）。**注意：存在早退 `return`、4 层嵌套运行时 `if` 以及运行时 `range()` 问题（见第 5 章 P0 #1）。** |

---

## 3. 三份 PR 架构类图与端到端时序图

为了让你一眼看清“好架构 vs 侵入式架构”的差异，我们把三份 PR 的核心对象关系并排画成类图，再画出 PR #29569 单步运行的完整时序图。

### 3.1 图 1：PR #23324（MegaTree 底座 — Qwen3.5 + DFlash2）

底座建立了清晰的四权分立：`spec_decode/tree`（草稿侧）、`spec_decode/tree_utils`（共享验证与提交工具）、`attention/tree_attention`（注意力布局与 FA3 掩码）、`worker/v2/model_states/qwen3_5.py`（模型专属状态子类）。

```mermaid
classDiagram
    class TreeSpecConfig {
        +target_config(config)
        +validate_runtime(vllm_config)
        +validate_sampling_params(params)
    }

    class AscendDFlash2TreeSpeculator {
        +propose()
    }

    class MegaTreeHead
    class TreeRejectionSampler

    class AscendTreeState
    class AscendTreeVerifyMixin
    class AscendQwen3_5ModelState

    class AscendKeyValueCommit
    class AscendMambaCommit
    class AscendSpecTreeInputs

    class AscendTreeVerifyFA3AttentionMetadataBuilder {
        +build_for_cudagraph_capture(common_attn_metadata)
        +build(common_prefix_len, common_attn_metadata)
    }
    class AscendTreeVerifyFA3AttentionImpl {
        +forward()
    }
    class AscendTreeDraftFA3AttentionBackend
    class TreeScheduler
    class TreeAsyncScheduler

    TreeSpecConfig ..> AscendTreeVerifyFA3AttentionMetadataBuilder : "configures FA3 mask"
    TreeSpecConfig ..> TreeScheduler : "enforce_tree_scheduler"
    TreeScheduler <|-- TreeAsyncScheduler
    AscendDFlash2TreeSpeculator *-- MegaTreeHead : "uses"
    AscendDFlash2TreeSpeculator *-- TreeRejectionSampler : "uses"
    AscendTreeVerifyMixin <|-- AscendQwen3_5ModelState
    AscendQwen3_5ModelState *-- AscendTreeState : "owns verify state"
    AscendTreeState ..> AscendKeyValueCommit : "in-place compaction"
    AscendTreeState ..> AscendMambaCommit : "GDN state commit"
    AscendTreeState ..> AscendSpecTreeInputs : "uses"
    AscendTreeVerifyFA3AttentionMetadataBuilder ..> AscendTreeVerifyFA3AttentionImpl : "builds metadata"
    AscendTreeDraftFA3AttentionBackend ..> AscendDFlash2TreeSpeculator : "draft FA3"
```

### 3.2 图 2：PR #28517（上库典范 — GLM-5.3 + DFlash2）

PR #28517 是极佳的范本：**`model_runner.py` 改动 0 行，`default.py` 改动 0 行，`worker/v2/utils.py` 改动 0 行**。它通过专属子类 `AscendTreeDSAModelState`、`ModelSpecificAttnMetadata` 协议（`_TreeAttnMetadata`）、逻辑视图替换（`GlmTreeState.bind_kv_caches()`）以及复用 `_KVCommitState` Protocol，把复杂性完全关在自己的笼子里。

```mermaid
classDiagram
    class TreeSpecConfig {
        +_validate_glm(config, depth)
    }
    class Worker {
        +_reserve_kv_cache_overhead(available_memory)
    }
    class AscendTreeDSAModelState {
        +initialize_kv_cache(kv_cache_config, block_tables)
        +commit_tree_step(input_batch, num_sampled)
        +prepare_attn()
        +add_request(req_index, new_req_data)
    }
    class GlmTreeState {
        +bind_kv_caches(vllm_config, kv_cache_config, model)
    }
    class _TreeAttnMetadata {
        +get_extra_common_attn_kwargs(kv_cache_group_id, num_reqs)
        +get_extra_attn_kwargs(attn_metadata_builder, num_reqs)
    }
    class SFATreeMetadataBuilder {
        +reset()
        +prepare_step()
    }
    class SFATreeStep {
        +prepare_qli(name, meta, config)
        +apply_sfa_views(result)
    }
    class TreeIndexPlan
    class TreeTopKSelector {
        +__call__(q_li, weights, indexer, metadata, q_li_scale)
    }
    class _KVCommitState {
        +protocol_interface()
    }
    class AscendKeyValueCommit

    Worker ..> TreeSpecConfig : "deducts overhead before offload"
    AscendTreeDSAModelState *-- GlmTreeState : "owns logical/physical views"
    AscendTreeDSAModelState *-- SFATreeMetadataBuilder : "owns verify builder"
    AscendTreeDSAModelState ..> _TreeAttnMetadata : "implements ModelSpecificAttnMetadata"
    AscendTreeDSAModelState ..> _KVCommitState : "implements"
    AscendKeyValueCommit ..> _KVCommitState : "reuses #23324 commit"
    SFATreeMetadataBuilder ..> SFATreeStep : "produces typed step"
    SFATreeStep ..> TreeIndexPlan : "typed NamedTuple"
    SFATreeStep ..> TreeTopKSelector : "restores Top-2048"
    GlmTreeState ..> LayerKVCache : "replaces with logical slice"
    note for LayerKVCache "layer.kv_cache tensor view"
```

> [!TIP]
> 注意 PR #28517 里 `GlmTreeState.bind_kv_caches()` 的巧思：它主动把 `layer.kv_cache` 替换成**逻辑切片 `[:logical]`**，自己私下藏好完整物理张量。这样一来，外围的 `KVBlockZeroer` 和 `model_runner.py` 压根不知道有尾部 Scratch 页的存在，实现了真正的零侵入！

### 3.3 图 3：PR #29569（当前实现 — DeepSeek-V4.1 + DSpark，高亮反向归属与侵入点）

对比图 2，你会立刻看出 PR #29569 的结构问题：
1. **反向所有权**：草稿侧 `DSparkTreeSpeculator` 竟然创建并持有目标验证状态 `DSparkVerifyState`；
2. **猴子补丁式注入**：`NPUModelRunner.load_model()` 强行把 `speculator.tree_verify_state` 贴到共享 `EngramModelState` 上，并散落 6 处 `getattr(..., "tree_verify_state", None)`；
3. **文件堆叠与同名冲突**：目标验证、KV 绑定、提交模块全被塞进草稿目录 `worker/v2/spec_decode/tree/`；
4. **物理视图泄漏**：`layer.kv_cache` 维持物理大小，迫使 `model_runner.py` 和 `AscendV2KVBlockZeroer` 都打补丁。

```mermaid
classDiagram
    class NPUModelRunner {
        +load_model()
        +_init_tree_copy_views()
        +capture_model()
        +gather_batch_req_state()
        +_should_skip_dp_metadata_sync()
    }
    class AscendV2KVBlockZeroer {
        +__init__()
    }
    class DefaultModelState {
        +build_metadata()
    }
    class EngramModelState {
        +tree_verify_state
        +initialize_kv_cache()
        +prepare_attn()
        +prepare_engram_inputs()
        +commit_tree_step()
        +take_draft_counts()
    }
    class DSparkTreeSpeculator {
        +tree_verify_state
        +_sample_sequential()
        +propose()
        +add_request()
        +commit_spec_tree()
    }
    class BestFirstTable {
        +populate()
        +_pack_level()
    }
    class DSparkVerifyState {
        +buckets
        +reset()
        +prepare_step()
        +_live_plan()
        +commit_step()
    }
    class TreeMixedBatch
    class TreeShape
    class CachePlane
    class A5PlaneScratch
    class LaneLayout
    class AscendDSAV41MetadataBuilder {
        +_pure_tree_decode
        +build()
    }
    class TreeMetadataModule {
        +bind_tree_caches()
        +prepare_tree_attention()
    }
    class TreePlanDict

    DSparkTreeSpeculator *-- BestFirstTable : "draft scoring"
    DSparkTreeSpeculator *-- DSparkVerifyState : "INVERTED OWNERSHIP (drafter owns target state)"
    NPUModelRunner ..> EngramModelState : "MONKEY-PATCH tree_verify_state in load_model"
    NPUModelRunner ..> AscendV2KVBlockZeroer : "patch logical_kv_cache leak"
    NPUModelRunner ..> DSparkVerifyState : "6 getattr hooks across runner"
    DefaultModelState ..> AscendDSAV41MetadataBuilder : "global bools tree_batch/pure_tree_decode"
    EngramModelState ..> DSparkVerifyState : "6 hooks in shared base state"
    DSparkVerifyState *-- TreeMixedBatch
    DSparkVerifyState *-- TreeShape
    DSparkVerifyState ..> A5PlaneScratch : "tail scratch planes"
    A5PlaneScratch *-- LaneLayout
    A5PlaneScratch *-- CachePlane
    DSparkVerifyState ..> TreePlanDict : "untyped dict bag (cycle risk)"
    AscendDSAV41MetadataBuilder ..> TreeMetadataModule : "bind & prepare"
    TreeMetadataModule ..> TreePlanDict : "reads/mutates plan dict"
```

### 3.4 图 4：PR #29569 端到端单步执行时序图

下面这张时序图完整还原了已核验的 **1 步验证 + 提案** 运行时调用链（涵盖 ACLGraph 捕获、DP 空闲 dummy 重放与真实推理的分支说明）：

```mermaid
sequenceDiagram
    participant Runner as NPUModelRunner
    participant SpecTree as spec_tree_23324
    participant State as EngramModelState
    participant Verify as DSparkVerifyState
    participant Attn as AscendDSAV41_Indexer_C2
    participant Sampler as TreeRejectionSampler
    participant Spec as DSparkTreeSpeculator

    Runner->>Runner: execute_model -> gather_batch_req_state
    Note right of Runner: 若 has_prefill 或 drafts/scheduled 不匹配则强制退回 Eager

    Runner->>Runner: prepare_inputs -> prepare_attn
    Runner->>Runner: super.prepare_attn 计算线性 block_tables 与 slot_mappings
    Runner->>SpecTree: spec_tree.apply with dummy_run False
    SpecTree-->>Runner: 重映射 positions 为树深度并写入 spec_tree_parents
    Runner->>Runner: update_cos_sin

    Runner->>State: model_state.prepare_attn
    State->>Verify: verify.prepare_step
    Note right of Verify: capture and not full 建 buckets，FULL回放或dummy 调 _stage_plan，Live 调 _live_plan 恢复 -1 哨兵
    State->>Attn: super.prepare_attn -> build_attn_metadata
    Attn-->>State: 原地更新 c2_ring_metadata，构建 attn_metadata
    State->>Attn: 若 not full 则 attach_tree_plan

    Runner->>State: prepare_inputs -> prepare_engram_inputs
    Note right of State: FULL 拷入 _engram_graph_inputs，Eager 通过 tree_hash_inputs 透传

    Runner->>Attn: Forward run_fullgraph 或 eager model.forward
    Attn->>Attn: Engram hash 沿 tree_parents 回跳，再查 lookback_token_ids
    Attn->>Attn: 逐层 bind_tree_caches -> pool_tree -> _select_tree -> prepare_tree_attention -> qsmla

    Runner->>Sampler: sample_tokens -> NPUModelRunner.sample
    Sampler-->>Runner: 返回 sampled_token_ids 等并写 spec_tree_path
    Runner->>Spec: commit_spec_tree
    Spec->>State: commit_tree_step
    State->>Verify: commit_step
    Verify->>Verify: commit_rows 直写历史页并写 C2 ring
    Verify-->>Runner: 置位 input_batch.tree_committed True

    Runner->>State: _get_num_drafted_and_verified -> take_draft_counts
    State-->>Runner: 返回 plan drafted 与 counts

    Runner->>Spec: postprocess_sampled -> propose
    Spec->>Spec: 校验 tree_committed，执行去重 compact_draft_inputs
    Spec->>Spec: super.propose 含 _sample_sequential -> BestFirstTable -> build_tree_from_sorted_child_scores
    Spec-->>Verify: 发布新 _parents 与 _counts 到 spec_tree_parents 和 num_nodes
```

---

## 4. PR #29569 vs PR #28517 vs PR #23324 深度横向对比

下表全面对比了三份 PR 在工程规模、设计范式、显存策略、测试完备度与性能上的差异。

| 对比维度 | PR #23324（底座） | PR #28517（上库典范） | PR #29569（当前实现） |
|---|---|---|---|
| **PR 标题** | `[Feature][Spec Decode] Add Tree Speculative Decoding on Ascend` | `[Feature][Spec Decode] Enable GLM-5.3 DFlash2 MegaTree on Ascend 950` | `[Feature][SpecDecode] Reuse MegaTree for DeepSeek V4.1 DSpark on Ascend 950` |
| **作者** | `magneto0124`（协作：chenaoxuan, linmingqian, lilinsiman, Orla-see） | `MichoChan`（含 chenaoxuan 重构 `906c61a44` & `5b313d62e`） | `youngjayson261-hash`（Dylan；联合署名 `YzTongNiar`） |
| **目标模型** | `Qwen3_5ForConditionalGeneration`（BF16，Hybrid GDN + FA3） | `GlmMoeDsaForCausalLM`（GLM-5.3 W4A8C8，BF16 act，DSA/SFA + FP8 Indexer） | `DeepseekV41ForCausalLM`（DeepSeek-V4.1，A5 Native Packed DSA + C2 Compressor + Engram） |
| **草稿模型** | `DFlash2DraftModel`（`method="dflash"`） | `DFlash2DraftModel`（`method="dflash"`） | `DeepseekV41DSparkModel`（`method="dspark"`） |
| **提交数与规模** | 59 commits，**38 files**，**+2475 / -37** | 6 commits，**27 files**，**+1201 / -77** | 3 commits（`b320e9fc9`, `ed265e4a1`, `62c33d91d`），**30 files**，**+1784 / -32** |
| **基线依赖** | `vllm-ascend` main | Built on #23324 | Base `50fff5b53`（vLLM `61a780da7`），built on #23324 |
| **单元测试** | 4 个测试文件（+464/-3），含 `tests/ut/worker/v2/test_megatree.py`（+451） | 6 个测试文件（+291/-29），含 `tests/ut/attention/tree_attention/test_glm_tree.py`（+167） | **0 个测试文件**（commit 3 `62c33d91d` 主动移除了测试与文档） |
| **文档与 Release Note** | `additional_config.md`（+25）、`release_notes/fragments/23324.yaml`、`mypy.ini` | `additional_config.md`（+24）、`release_notes/fragments/28517.yaml` | **0 文档、0 Release Note**（commit 2 曾添加，commit 3 被删） |
| **`model_runner.py` 改动** | +37 / -5（底座必要钩子） | **0 行（完全未碰）** | **+54 / -1（9 个侵入式 hunk）** |
| **`model_states/default.py` 改动** | **0 行** | **0 行** | **+3 / -0**（给全局 `build_metadata` 塞入 `tree_batch`、`pure_tree_decode`） |
| **专属 `ModelState` 子类** | 有：`AscendQwen3_5ModelState(AscendTreeVerifyMixin, AscendMambaHybridModelState)` | 有：`AscendTreeDSAModelState(AscendModelState)` 位于 `worker/v2/model_states/glm_moe_dsa.py` | **无**：直接往共享 `EngramModelState` 塞 6 个钩子，并从 `NPUModelRunner.load_model()` 猴子补丁挂载 `tree_verify_state` |
| **采样支持** | Greedy（`temp=0`）与 Temperature（`top_p=1, min_p=0, top_k off`） | Greedy 与 Temperature（继承 #23324） | 仅 Greedy（`temperature == 0`） |
| **分支隔离机制** | FA3 Custom Mask（`fa3_custom_mask`）+ GDN Tree Conv/Recurrent Triton | 私有 Indexer Scratch 页（2 pages/node）+ 逐节点 QLI Staging -> Top-2048 Index Restore -> 标准 SFA MLA | 尾部私有 Scratch 平面（按行分区的 `LaneLayout`）+ 固定尾列 Block Table + 仅前缀 QLI/QSLI + MXFP4 私有祖先联合 Top-512 归并 + 树 SWA 窗口索引 + 只读 C2 `pool_tree` + 树 Engram 哈希 |
| **KV 提交机制** | 原地紧缩（`AscendKeyValueCommit` 在历史页内拷贝 node->depth）+ `AscendMambaCommit` | 通过 `_KVCommitState` Protocol 复用 `AscendKeyValueCommit` | 自定义字节直写拷贝（`commit_packed_scratch_rows_direct` 从尾部 Scratch -> 历史页，兼容折叠 8 行布局）+ `write_pcp_ring_rows` 写 C2 ring |
| **Scratch 显存记账** | 无额外尾部 Scratch 页（复用调度槽位） | `worker.py`：`_reserve_kv_cache_overhead()`（在 offload/KVPP 之前扣除，在 `get_kv_cache_layer_configs()` 中单次计算） | `worker.py`：劫持 `_apply_kvpp_memory_budget()`（在 offload 之后才扣除，且重复调用有副作用的 `get_kv_cache_layer_configs()`） |
| **物理 vs 逻辑 KV 视图** | 相同 | `GlmTreeState.bind_kv_caches()` 把 `layer.kv_cache` 替换为逻辑切片 `[:logical]`，私藏物理视图 -> **`KVBlockZeroer` 与 `model_runner.py` 零改动** | 保持 `layer.kv_cache` 为物理尺寸 -> 被迫同时修改 `AscendV2KVBlockZeroer`（`worker/v2/utils.py`）和 `model_runner.py` 中的 `_init_tree_copy_views` |
| **公开性能数据（PR 描述）** | diff 中无数据 | 8x Ascend 950PR DP8+EP，GLM-5.3 W4A8C8，budget=16：AL **+29.61%–48.00%**（GSM8K 5.91->8.74），TPOT **-15.68%–21.96%**，吞吐 **+14.24%–27.13%**（峰值 **2275.51 tok/s @ BS=8**） | 8x Ascend 950PR DP8/TP1/EP8，DSV4.1-Flash FP8，budget=15 topk=8（**早期分支 `a38bcfe53` 开启 prefix cache**）：BS=1/DP 中位吞吐 **+8.91%** / TPOT **-5.48%**；BS=2/DP GSM8K 吞吐 **+34.33%** / TPOT **-4.68%**；BS=4,8/DP 吞吐 **+1.78%/+8.69%** 但 TPOT **+5.40%/+4.58%**。**当前 HEAD `62c33d91d` NPU 验证待完成。** |

### 为什么 PR #28517 更容易过审，而 PR #29569 会被卡住？

- **边界自律**：#28517 把“属于 GLM 树的事”严格锁在 `glm_moe_dsa.py` 和 `sfa_tree.py` 里，绝不污染非树路径或其它模型。
- **复用协议**：#28517 宁可抽一个轻量的 `_KVCommitState` Protocol 去复用 #23324 的 `AscendKeyValueCommit`，并直接利用现有的 `ModelSpecificAttnMetadata`，也不去动 `default.py` 和 `model_runner.py`。
- **类型与目录纪律**：#28517 使用强类型的 `TreeIndexPlan(NamedTuple)` 和 `@dataclass SFATreeStep`；#29569 则跨 6 个文件传来传去一个无类型的 `plan: dict`，还把 DSV4.1 目标验证代码和草稿代码混放进 `tree/` 目录，导致同名碰撞。
- **交付完整度**：#28517 带着 6 个单元测试文件、配置文档与 Release Note 提 PR；#29569 在第三个提交 `62c33d91d` 把这些社区硬门槛全删掉了。

---

## 5. 调用逻辑一致性与缺陷深度审计

### 5.1 已核验通过的端到端调用顺序（运行时序一致）

对照上游 `vllm@61a780da7`（`GPUModelRunner`）与 `vllm-ascend@50fff5b53`（`NPUModelRunner`），PR #29569 的以下 **8 步关键主干顺序是自洽且正确的**：

1. **`execute_model()` -> `gather_batch_req_state()`**：正确检测 `has_prefill`、`drafts != decode_query_len - 1`、`scheduled != decode_query_len`，并在这些情况下强制降级为 Eager（`decode_graph_eligible=False`）。
2. **`prepare_inputs()` -> `NPUModelRunner.prepare_attn(input_batch)`**：先调 `super().prepare_attn` 计算基于线性位置的 `block_tables` & `slot_mappings`，再调 #23324 的 `self.spec_tree.apply(input_batch, dummy_run=False)` 把 `positions` 重映射成树深度并写入 `spec_tree_parents`，最后才执行 `update_cos_sin(input_batch.positions)`。
3. **`self.model_state.prepare_attn(...)`**：确认位于 `NPUModelRunner.prepare_attn` **之后**执行，此时 `positions` 与 `spec_tree_parents` 已就绪：
   - 真正 ACLGraph 捕获时（`cudagraph_utils.py:1049` 传入 `CUDAGraphMode.NONE, for_capture=True`，且在 line 535 warmup 后重调 `create_forward_fn`），`capture and not full` 为真，能正确创建全新固定地址 `self.buckets[n]`；
   - DP 空闲 FULL dummy 重放时（`model_runner.py:2226` 传入 `CUDAGraphMode.FULL, for_capture=True, batch.is_dummy=True`），`capture and not full` 为假，进入 `if full:` 后由 `_stage_plan(bucket, None, tables)` 干净清零掩码；
   - 实盘 Eager 或 FULL 重放时，先构建 `_live_plan` 并恢复被 `_apply_parents` 覆盖的 `-1` 哨兵；FULL 重放时原地 staging 进 `bucket`；
   - 随后 `AscendDSAV41StateMetadataBuilder` 原地更新持久化 `c2_ring_metadata`（兼容 FULL 重放）；仅在 `not full` 时调 `attach_tree_plan`（FULL 捕获图内部已绑定 `bucket`）。
4. **`self.model_state.prepare_inputs()` -> `prepare_engram_inputs()`**：FULL 路径将 `plan["parents"]` 和 `plan["counts"]` 拷入 `_engram_graph_inputs`，Eager 路径通过 `tree_hash_inputs` 挂载。
5. **Target Forward（`run_fullgraph` 或 `self.model(**model_inputs)`）**：Engram 沿父链回跳 -> 逐层 `bind_tree_caches` -> C2 `pool_tree` -> `indexer._select_tree` -> `prepare_tree_attention` -> `qsmla`。
6. **`sample_tokens()` -> `NPUModelRunner.sample()`**：`TreeRejectionSampler` 写入 `input_batch.spec_tree_path` 后，立即调用 `self.speculator.commit_spec_tree(input_batch, result[1])` -> `commit_tree_step` -> `commit_step` -> `commit_rows`，并置位 `input_batch.tree_committed = True`。
7. **`sample_tokens()` -> `_get_num_drafted_and_verified()` -> `EngramModelState.take_draft_counts()`**：精确命中了上游真实钩子（`vllm@61a780da7:2645`），正确返回 `(plan["drafted"], plan["counts"])`。
8. **`sample_tokens()` -> `postprocess_sampled()` -> `self.speculator.propose()`**：校验 `input_batch.tree_committed`，执行去重 `compact_draft_inputs`，再跑草稿 `super().propose()`，最后把新 `_parents` / `_counts` 同步给 `spec_tree_parents` 与 `tree_verify_state.num_nodes`。

### 5.2 分级问题与风险审计清单（P0 / P1 / P2）

尽管主干顺序自洽，但审计发现了 **10 项具体缺陷与规范违背**，按严重程度分为三级：

#### P0 — 硬性正确性 / 编译失败 / 上库红线阻断项（3 项）

> [!CAUTION]
> 以下 P0 问题直接阻断 Ascend 950 编译或 CI/Review 合入，必须在发起任何性能调优或合入请求前优先修复。

1. **Triton Ascend 核函数兼容性缺陷（`node_commit.py` & `a5_joint_topk.py`，亦被 GitHub AI Review 标记）**
   - **`node_commit.py:29`**：在运行时 `if tl.load(...) < 0:` 分支内执行早期 `return`，违反 Ascend Triton 向量化控制流规范。
   - **`node_commit.py:44,46,50,52`**：4 层嵌套运行时 `if` 包裹访存与指针算术，且 `table + col_of` 在未使用 `tl.where(cond_col, col_of, 0)` 保护前存在 Ascend 间接访存越界/先 load 后 mask 风险。
   - **`node_commit.py:70`**：`for begin in range(0, row_bytes, CBLOCK):` 中 `row_bytes = tl.load(d + 2)` 是**运行时张量标量**而非 `tl.constexpr`，必须改写为 `while begin < row_bytes:` 并统一使用掩码访存。
   - **`a5_joint_topk.py:78`**：运行时 `if tile == 0:` 包裹 `tl.store` -> 应将 `(tile == 0) & (a < MAX_Q)` 折叠进 `tl.store` 的 `mask`。
   - **`a5_joint_topk.py:133`**：`_merge_private_kernel` 循环内的运行时 `if slot >= 0:` -> 应改写为 `tl.where`。
   - **`a5_joint_topk.py:144`**：运行时 `if length < TOPK:` 包裹两支 `tl.store` -> 应合并为 `dst = tl.where(length < TOPK, dst_compact, lane)` 单次存储。
   - **硬件验证缺失**：当前 PR HEAD `62c33d91d` 从未在 Ascend 950 硬件完成编译与验证（4 项 NPU 测试跳过、全模型验证待做）。

2. **单元测试、用户文档、Release Note 全部归零（`tests/`、`docs/`、`release_notes/`）**
   - 提交 `62c33d91d`（"chore: limit DeepSeek V4.1 tree changes to production"）剥离了此前所有的单元测试与发布说明。上游 `vllm-ascend` CI 与评审（参考 `drslark` 在 PR #28517 的评审意见）明确要求补齐 CPU 单元测试、用户配置文档（`docs/source/user_guide/configuration/additional_config.md`）以及 `release_notes/fragments/<PR>.yaml`。

3. **与 PR #28517（GLM-5.3）在共享基础设施上存在直接语义与合并冲突**
   - **`TreeSpecConfig.uses_sparse_tree`（`common_tree.py`）**：把“稀疏目标模型”硬等同于 `self.topk is not None`，并将 `tree_fa3_enabled()` 定义为 `not tree.uses_sparse_tree`。但 GLM-5.3（PR #28517）本身就是稀疏模型（DSA/SFA），且它的 `topk=None`、也不用 FA3 自定义掩码！一旦 #28517 合入，此逻辑会直接把 GLM-5.3 搞坏。正确做法是按 `(target/draft family)` 分发（例如 `is_dsv41_dspark_tree` / `is_dspark_tree_spec`），而非判断 `topk is not None`。
   - **`worker.py` 显存预留位置与副作用**：PR #29569 塞进 `_apply_kvpp_memory_budget()`，不但方法语义错误，而且执行时机在 `_apply_kv_offload_decode_memory_constraints()` 和打印 `"Available KV cache memory"` **之后**，甚至二次调用了有 KVPP/spec 副作用的 `self.get_kv_cache_layer_configs()`！应改用 PR #28517 确立的 `_reserve_kv_cache_overhead()`（在 `get_kv_cache_layer_configs()` 中单次计算）。
   - **`backend_selector.py` 与 `attn_utils.py`**：两份 PR 修改了完全相同的代码行且方式不兼容，必须协调统一。

#### P1 — 违背 #23324 / #28517 社区架构规范（3 项）

4. **过度侵入 `model_runner.py`（+54/-1，9 hunks）与 `model_states/default.py`（+3/-0）**
   - 反向归属：`DSparkTreeSpeculator`（草稿侧）实例化 `DSparkVerifyState`（目标侧验证状态），再由 `NPUModelRunner.load_model()` 猴子补丁挂载 `self.model_state.tree_verify_state = self.speculator.tree_verify_state`；
   - `model_runner.py` 散落 6 处 `getattr(..., "tree_verify_state", None)` 检查（覆盖 `load_model`、`initialize_kv_cache`、`capture_model`、`gather_batch_req_state`、`ModelAclGraphManager` 工厂以及 `_should_skip_dp_metadata_sync`）；
   - 直接污染所有线性 DSV4.1 运行共用的 `EngramModelState`，而非仿照 #28517 的 `AscendTreeDSAModelState` 与 #23324 的 `AscendQwen3_5ModelState` 新建仅在树投机开启时由 `model.get_model_state_cls()` 返回的专属子类 `AscendDeepseekV41TreeModelState(EngramModelState)`；
   - 直接给 `default.py` 和全局 `build_attn_metadata()` 加 `pure_tree_decode` / `tree_batch` 布尔字段，未使用既有的 `ModelSpecificAttnMetadata` 协议（`get_extra_common_attn_kwargs`）。

5. **物理 vs 逻辑 KV 视图泄漏（`_init_tree_copy_views` 与 `AscendV2KVBlockZeroer`）**
   - 保留 `layer.kv_cache` 为物理尺寸（`logical + extra`），导致被迫同时修改 `AscendV2KVBlockZeroer`（`worker/v2/utils.py`）和 `NPUModelRunner._init_tree_copy_views`（`model_runner.py`）。
   - 对比 #28517 的 `GlmTreeState.bind_kv_caches()`：直接把 `layer.kv_cache` 替换为逻辑切片 `[:logical]`，私藏完整物理视图；即使 DSV4.1 的 `qsmla`/`indexer` 内核需直读物理张量，至少也应把逻辑视图注册收敛进 `ModelState.initialize_kv_cache()`，而非泄漏到 `model_runner.py`。

6. **文件布局碎片化，未复用 `tree_utils/` 约定**
   - #23324 确立的标准目录分工为：
     - `vllm_ascend/worker/v2/spec_decode/tree/`：**仅放草稿侧**（`speculator.py`, `head.py`, `rejection_sampler.py`）；
     - `vllm_ascend/worker/v2/spec_decode/tree_utils/`：**共享验证/提交工具**（`tree.py`, `commit.py`, `verify_state.py`）；
     - `vllm_ascend/attention/tree_attention/`：**注意力/DSA 布局与元数据构建器**（`common_tree.py`, `fa3_tree.py`, `dsa_layout.py`, `sfa_tree.py`）；
     - `vllm_ascend/worker/v2/model_states/`：**模型专属树 `ModelState`**（`qwen3_5.py`, `glm_moe_dsa.py`）。
   - PR #29569 却把草稿和 DSV4.1 目标验证/KV 绑定/提交代码全部倾倒进 `vllm_ascend/worker/v2/spec_decode/tree/`（`commit.py`, `dspark.py`, `kv_binding.py`, `scoring.py`, `verify_state.py`），造成 `tree/commit.py` vs `tree_utils/commit.py` 与 `tree/verify_state.py` vs `tree_utils/verify_state.py` 令人困惑的同名冲突，同时又把 DSV4.1 逻辑撕裂在 `models/deepseek_v41/tree_metadata.py` 和 `worker/v2/spec_decode/tree/{kv_binding,commit,verify_state}.py` 两处！

#### P2 — 边界隐患、脆弱状态与维护风险（4 项）

7. **缺失 PR #28517 对 `_apply_parents` 的截断修复（`tree_utils/tree.py`）**
   - PR #28517 在 `_apply_parents` 中增加了 `count = tl.minimum(count, end - tl.load(qsl + row))` 防止截断验证越界。虽然 PR #29569 的 `_live_plan` 自己处理了 `min(qsl.diff(), cu.diff())`，但如果 PR #29569 先于 #28517 合入，共享的 `_apply_parents` 仍缺失该钳制保护。

8. **构建器上的可变实例状态 `self._pure_tree_decode`（`dsa_v41.py`）**
   - 在 `AscendDSAV41MetadataBuilder._pure_tree_decode` 暂存单步批属性，随后在 `AscendDSAV41IndexerMetadataBuilder.prepare_step_metadata()` 里读取，存在不可重入风险（在 capture / eager / mixed 切换时易残留脏状态）。应通过 `ModelSpecificAttnMetadata` / `AscendCommonAttentionMetadata` 或直接读取 `attn_metadata` 传递。

9. **`_validate_dspark` 参数校验不完整，且预算上界公式有数学偏差（`common_tree.py`）**
   - 漏拒以下不支持的配置组合：`kv_transfer_config is not None`、`max_dcp_size != 1`、`sparse_kv_offload_config.enabled`、`lmhead_tp`（如未经测试）、`dspark_draft_topk is not None`（在 `dspark.py` 中被静默忽略）、`candidate_size != 64`（与 DSpark 无关）。
   - **上界公式过严**：当前代码限制 `budget <= min(63, depth * topk)`，误杀了大量合法树！例如 `depth=2, topk=4, budget=15` 时，虽然 `depth * topk = 8 < 15`，但第一层 4 个节点 + 第二层 16 个节点共有 $4 + 16 = 20 \ge 15$ 个候选节点，完全合法。真正的数学上界应为等比级数求和：
     $$\min\left(63,\ \sum_{d=1}^{\text{depth}} \text{topk}^d\right)$$

10. **冗余上游 SMLA 元数据发射、异常循环引用、去重补丁分散与无类型 `dict`**
    - **冗余计算**：在 FULL 重放时，`AscendDSAV41AttentionMetadataBuilder` 仍会下发一次上游线性 `mixed_quant_sparse_flash_mla_metadata` 异步任务到 `a5_smla_plans[ratio]`，而 `prepare_tree_attention` 等它跑完后立刻用 `task.copy_(cache[signature])` 覆盖丢弃；
    - **引用环泄漏**：若 Eager 前向在 `commit_step` 之前抛异常，`plan["bound"][name]` 反向引用 `plan` 本身形成引用环，会拖住 GPU 张量直到循环垃圾回收；`finish_execution(failed=True)` 也没有清理 `tree_plan`；
    - **公共函数未修复**：`compact_draft_inputs` 的指针去重（`{x.data_ptr(): x}`）仅写在 `dspark.py` 里，未下沉修复共享的 `tree_utils/commit.py:compact_draft_inputs`（且缺 PR #28517 的 `t.shape[0] < batch.num_tokens` 防护）；
    - **无类型字典**：跨 6 个文件使用无类型的 `plan: dict` 字符串键口袋，远不如 PR #28517 的 `TreeIndexPlan(NamedTuple)` 与 `@dataclass SFATreeStep` 安全（也容易踩 `mypy` 类型检查）。

---

## 6. 符合 vLLM-Ascend 上库规范的重构路线图

> [!IMPORTANT]
> **重构总原则**：以 PR #28517 为镜像标准，做到 **`model_runner.py` 改动逼近 0、`default.py` 改动 0、`worker/v2/utils.py` 改动 0（或彻底收敛）、与 PR #28517 零语义冲突、Triton 核函数通过 Ascend 950 编译，并补齐测试/文档/Release Note**。

### 6.1 重构后的目标目录结构

```text
vllm_ascend/
├── attention/
│   ├── backend_selector.py                   # 统一按 (target/draft family) 路由，与 #28517 零冲突
│   └── tree_attention/
│       ├── common_tree.py                    # 拆分 is_dsv41_dspark_tree / 修正 budget 级数上界与 fail-fast
│       ├── a5_tree_layout.py                 # 迁入原 kv_binding.py 中的 LaneLayout/A5PlaneScratch/CachePlane
│       └── dsa_v41_tree.py                   # 迁入原 models/deepseek_v41/tree_metadata.py + 强类型 dataclass
├── worker/
│   ├── worker.py                             # 改用统一 _reserve_kv_cache_overhead()（在 offload 之前扣除）
│   └── v2/
│       ├── model_states/
│       │   └── deepseek_v41_tree.py          # 新增 AscendDeepseekV41TreeModelState(EngramModelState) + _DSV41TreeAttnMetadata
│       └── spec_decode/
│           ├── tree/
│           │   ├── dspark.py                 # 纯草稿侧 DSparkTreeSpeculator（不再持有 DSparkVerifyState）
│           │   └── dspark_scoring.py         # 原 scoring.py（BestFirstTable）
│           └── tree_utils/
│               ├── tree.py                   # 合入 #28517 的 _apply_parents 截断 clamp
│               ├── commit.py                 # 合入 compact_draft_inputs 去重与 t.shape[0] < num_tokens 防护
│               └── dsv41_commit.py           # 原 tree/commit.py（或归入 a5_tree_layout/dsa_v41_tree）
├── ops/triton/spec_decode/tree/
│   ├── a5_joint_topk.py                      # 消除全部运行时 if，改用 tl.where / mask
│   ├── node_commit.py                        # 消除早期 return、4 层嵌套 if 与运行时 range()
│   └── mega_tree.py                          # 保留可选 child_counts / num_nodes 扩展
├── tests/ut/
│   ├── attention/tree_attention/
│   │   └── test_dsv41_tree.py                # 必补：配置校验/budget公式/布局/mixed batch/截断/类型安全
│   └── ops/
│       └── test_dsv41_tree_triton.py         # 必补：a5_joint_topk & node_commit 边界与数值对齐测试
├── docs/source/user_guide/configuration/
│   └── additional_config.md                  # 必补：DSpark 树投机配置说明与限制
└── release_notes/fragments/<PR>.yaml         # 必补：特性发布说明片段
```

### 6.2 图 5：重构后的目标架构类图（对齐 PR #28517 & #23324）

```mermaid
classDiagram
    class TreeSpecConfig {
        +is_dsv41_dspark_tree()
        +_validate_dspark(config)
    }
    class Worker {
        +_reserve_kv_cache_overhead(available_memory)
    }
    class DeepseekV41Model {
        +get_model_state_cls()
    }
    class EngramModelState {
        +prepare_attn()
        +prepare_engram_inputs()
    }
    class AscendDeepseekV41TreeModelState {
        +initialize_kv_cache(kv_cache_config, block_tables)
        +prepare_attn()
        +prepare_engram_inputs()
        +commit_tree_step(input_batch, num_sampled)
        +take_draft_counts()
        +finish_execution(failed)
    }
    class _DSV41TreeAttnMetadata {
        +get_extra_common_attn_kwargs(kv_cache_group_id, num_reqs)
        +get_extra_attn_kwargs(attn_metadata_builder, num_reqs)
    }
    class DSparkVerifyState {
        +buckets
        +reset()
        +prepare_step()
        +commit_step()
    }
    class DSV41TreeStep {
        +parents
        +counts
        +rings
        +bound_planes
    }
    class A5PlaneScratch {
        +lane_layout
        +cache_planes
        +bind_logical_views()
    }
    class DSparkTreeSpeculator {
        +propose()
        +add_request()
        +commit_spec_tree()
    }
    class BestFirstTable {
        +populate()
        +_pack_level()
    }
    class AscendDSAV41MetadataBuilder {
        +build()
    }

    Worker ..> TreeSpecConfig : "deducts overhead once before offload"
    DeepseekV41Model ..> AscendDeepseekV41TreeModelState : "selects only when DSpark tree enabled"
    EngramModelState <|-- AscendDeepseekV41TreeModelState : "clean subclass (base untouched)"
    AscendDeepseekV41TreeModelState *-- DSparkVerifyState : "OWNERSHIP FIXED (target state owned by ModelState)"
    AscendDeepseekV41TreeModelState ..> _DSV41TreeAttnMetadata : "implements ModelSpecificAttnMetadata"
    DSparkVerifyState *-- A5PlaneScratch : "encapsulates logical/physical views"
    DSparkVerifyState ..> DSV41TreeStep : "typed dataclass (no dict cycle)"
    DSparkTreeSpeculator *-- BestFirstTable : "pure draft side only"
    DSparkTreeSpeculator ..> AscendDeepseekV41TreeModelState : "commit_spec_tree & publish counts"
    _DSV41TreeAttnMetadata ..> AscendDSAV41MetadataBuilder : "passes tree flags cleanly (no default.py edit)"
```

### 6.3 分阶段执行计划（Phase 1 ~ Phase 4）

#### Phase 1：止血与消除硬性阻断（对应 P0）
1. **重写两个 Triton 核函数**：
   - `node_commit.py`：移除第 29 行早期 `return`、压平第 44/46/50/52 行 4 层嵌套运行时 `if`、对 `table + col_of` 使用 `tl.where(cond_col, col_of, 0)` 防护、把第 70 行 `for begin in range(0, row_bytes, CBLOCK)` 改为 `while begin < row_bytes:` 并统一 masked load/store。
   - `a5_joint_topk.py`：第 78 行将 `(tile == 0) & (a < MAX_Q)` 合入 `tl.store` mask；第 133 行 `if slot >= 0:` 改为 `tl.where`；第 144 行合并为 `dst = tl.where(length < TOPK, dst_compact, lane)` 单次存储。
2. **修复与 PR #28517 的共享设施冲突**：
   - `common_tree.py`：废弃把 `self.topk is not None` 当成稀疏判定标准的 `uses_sparse_tree`，改为按 `(target/draft family)` 显式分发（同步更新 `backend_selector.py`、`attn_utils.py`、`utils.py`）。
   - `worker.py`：从 `_apply_kvpp_memory_budget()` 撤出 DSV4.1 预留逻辑，统一迁入 `_reserve_kv_cache_overhead()`（与 #28517 共用同一扣减入口，在 offload 前执行且不重复调用 `get_kv_cache_layer_configs()`）。
3. **补齐 `_validate_dspark` 校验与预算公式**：
   - 增加对 `kv_transfer_config`、`max_dcp_size != 1`、`sparse_kv_offload_config.enabled`、`lmhead_tp`、`dspark_draft_topk is not None`、`candidate_size != 64` 的 fail-fast 拒绝；
   - 将 `budget` 上界修正为 $\min\left(63,\ \sum_{d=1}^{\text{depth}} \text{topk}^d\right)$。

#### Phase 2：架构归位与去侵入化（对应 P1）
1. **新建 `AscendDeepseekV41TreeModelState(EngramModelState)`**：把 PR #29569 加在共享 `EngramModelState` 里的 6 个钩子全部移入子类，并由 `model.get_model_state_cls()` 在启用 DSV4.1 树投机时返回。
2. **反转所有权并清理 `model_runner.py`**：
   - 让 `AscendDeepseekV41TreeModelState` 持有 `DSparkVerifyState`，`DSparkTreeSpeculator` 只保留纯草稿逻辑（`BestFirstTable` + `propose` + `commit_spec_tree` 转发，并通过极简的 `spec_tree_num_nodes` 张量与目标侧同步）；
   - 删除 `NPUModelRunner.load_model()` 中的猴子补丁和散落的 6 处 `getattr(..., "tree_verify_state", None)`（目标：`model_runner.py` 改动压至 0 或仅保留极少数通用能力查询钩子）。
3. **引入 `_DSV41TreeAttnMetadata(ModelSpecificAttnMetadata)`**：删除 `model_states/default.py` 的 +3/-0 改动及 `AscendDSAV41MetadataBuilder._pure_tree_decode` 实例标志，经 `get_extra_common_attn_kwargs` 干净传递每步树标志。
4. **封装物理/逻辑 KV 视图**：参考 `GlmTreeState.bind_kv_caches()`，优先把对外暴露的 `layer.kv_cache` 切为逻辑切片 `[:logical]` 并在树状态对象内部私藏完整物理视图（供 `dsa_v41` 树算子与 `commit_rows` 消费），或至少把逻辑视图注册收敛进 `AscendDeepseekV41TreeModelState.initialize_kv_cache()`，撤除 `model_runner._init_tree_copy_views` 与 `AscendV2KVBlockZeroer`（`worker/v2/utils.py`）补丁。
5. **整理目录命名**：将验证/布局/提交模块迁出草稿目录 `spec_decode/tree/`，归位到 `attention/tree_attention/` 与 `worker/v2/spec_decode/tree_utils/`，彻底消除同名冲突。

#### Phase 3：健壮性与类型安全加固（对应 P2）
1. 把无类型的 `plan: dict` 重构为强类型 `@dataclass DSV41TreeStep` / `NamedTuple`，打破 `plan["bound"][name]` 引用环，并在 `finish_execution(failed=True)` 中显式清空步级引用。
2. 合入 PR #28517 的 `_apply_parents` 截断钳制 `count = tl.minimum(count, end - tl.load(qsl + row))`。
3. 将 `dspark.py` 里的 `compact_draft_inputs` 指针去重下沉到 `tree_utils/commit.py`，同时补齐 `t.shape[0] < batch.num_tokens` 防护。
4. 优化 FULL 重放路径：跳过无意义的上游线性 `mixed_quant_sparse_flash_mla_metadata` 异步下发，避免“等它算完再立刻覆盖”。

#### Phase 4：上库门禁补齐与 Ascend 950 硬件验收清单

| 检查项 | 验收标准 | 当前状态 |
|---|---|---|
| CPU 单元测试 | 补齐 `tests/ut/attention/tree_attention/test_dsv41_tree.py` 等（覆盖配置校验、级数预算上界、mixed batch、截断恢复、与 #28517 并存分发、`worker._reserve_kv_cache_overhead` 顺序） | 待补齐（当前 0 个文件） |
| 文档与发布说明 | 更新 `docs/source/user_guide/configuration/additional_config.md` 并新增 `release_notes/fragments/<PR>.yaml` | 待补齐（当前 0 个文件） |
| 静态检查 | 通过 `mypy` 与仓库 lint（尤其验证重构后的强类型 `DSV41TreeStep` 与协议签名） | 待执行 |
| Ascend 950 Triton 编译 | `node_commit.py` 与 `a5_joint_topk.py` 在 Ascend 950 真实编译器通过无报错、无访存告警，并与参考实现逐元素对齐 | 待验证 |
| 端到端 NPU 回归 | 补齐此前 PR 描述中跳过的 4 项 NPU 测试，完成 Eager / FULL ACLGraph / Mixed Batch / DP 空闲 dummy 重放 / 开启与关闭 prefix cache 全覆盖 | 待验证（当前 HEAD `62c33d91d` 未验证） |
| 性能复测 | 在 8x Ascend 950PR DP8/TP1/EP8 上复测 DSV4.1-Flash FP8（对比 `a38bcfe53` 基线），重点排查并解释高并发 BS=4,8/DP 下 TPOT 劣化（早期实测 +5.40% / +4.58%） | 待复测 |

---

> [!NOTE]
> **给初学者的结语**：读完这份报告，你可以抓住一条最重要的工程直觉——**算法层面的树投机（Tail Scratch、C2 只读池化、Folded 8-row 索引归并、Engram 父链回跳）在 PR #29569 中已经想得非常透彻且运行时主干顺序基本自洽**；当前阻碍它合入主干的并不是算法本身，而是**“跨层越界（侵入 `model_runner.py` / `default.py` / `EngramModelState`）、共享基础设施语义冲突（`uses_sparse_tree` / `worker.py`）、Triton 核函数 Ascend 控制流不合规以及测试文档缺失”**。照着 Phase 1 ~ Phase 4 把壳子整理成 PR #28517 的样子，再完成 Ascend 950 实机闭环，它就会是一个非常漂亮的上游特性。
