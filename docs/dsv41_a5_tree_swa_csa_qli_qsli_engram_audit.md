# DeepSeek-V4.1 Ascend A5 树投机五类核心算子核查报告（SWA / CSA / QLI / QSLI / Engram）

> **核查基线**：`vllm-project/vllm-ascend@f28fa85`（2026-12-23）、`CANN 9.3.0.P253`、`dsv41_tree_a5@a1d7bcd`，Ascend A5 / 950DT。  
> **审计来源**：远端主线源码与容器 ABI 实查 + Codex（`gpt-6.3-astra`, `high`）专项技术审计。

---

## 核心结论

**5 类算子的底层重计算 Kernel 均无需针对树投机做任何修改，可以严格保持与 `upstream/main` 一致的 Attention 算子后端；但 5 类算子的外围调用/元数据/辅助 Triton 逻辑全部需要针对树拓扑与新主线 ABI 完成适配。**

*(补充闭环：已直接源码核验 `upstream/main:vllm_ascend/models/deepseek_v41/engram/layer.py`，确认 `AscendEngram` 为独立 `nn.Module`，**无 causal depthwise Conv1d**，纯 `wkv` + 逐 token `hbm_engram_gate`/`fused_engram_gate`，因此 Engram 全部重计算与存储算子 100% 无需改造。)*

---

## 一、一页结论总表

| 算子 | 最新上游原生算子（`f28fa85`） | 底层重算子需改？ | 外围/辅助逻辑需适配？ | 核心适配点 | 最高风险 / 必测项 |
| --- | --- | :---: | :---: | --- | --- |
| **SWA** | `ops.mixed_quant_sparse_flash_mla`（与 CSA 融合，默认 A5 packed 544B MXFP8） | **否** | **是** | Tree ancestor indices、`ori_topk_length`、scratch pages、扩展 `ori_block_table`、`seqused_ori_kv=None`、`split_kv=False`；cache 写入切至 `_C_ascend.kv_compress_epilog_v2` | 兄弟节点泄漏、物理页/逻辑索引混用、无效请求越界 |
| **CSA** | 同一 `ops.mixed_quant_sparse_flash_mla`（MXFP4 压缩 KV） | **否** | **是** | 历史 Top-K + 私有压缩祖先合并、`cmp_block_table`、`seqused_cmp_kv=None`、C2 compressor 状态隔离、accepted-only 提交与回滚 | **`prev_rows/prev_row_indices` 串分支**、`prefix_len % ratio` 跨压缩组边界 |
| **QLI** | **已切至 `cann_ops_transformer.ops.quant_lightning_indexer`**（`quant_mode=5`, `descale_*.view(float8_e8m0fnu)`） | **否** | **是** | 容器 ABI 无 2D Tree Mask（`mask_mode` 仅 `0/3`）；沿用 Prefix-only（`mask_mode=0, seqused_k=prefix_lens//ratio, return_value=True`）+ `a5_joint_topk` | **新 ABI 组合 `(quant_mode=5, mask_mode=0, return_value=True, candidate_topk_blocks=2048, candidate_block_size=8)` 实机兼容性**与尾块保留 |
| **QSLI** | **仍为 `ops.quant_sparse_lightning_indexer_dsl`**（`quant_mode=1`, folded twin `source_cache[2]`） | **否** | **是** | 无 2D Tree Mask；Prefix candidate（`mask_mode=0, return_value=True`）+ `a5_joint_topk`；不可把 QLI 的 `quant_mode=5` 误抄到 QSLI | `fold_indexer_cache.py` vs 主线 `write_mxfp4_indexer_cache(folded=...)` 逐字节布局一致性、尾块裁剪 |
| **Engram** | `engram/hash_state.py` + `edp_buffer` / `local_shared_vmm` / `shared_rdma` / `engram/layer.py` | **否** | **是（必须）** | Lookup/EDP/VMM/RDMA/Dequant/Gate 均逐 token 复用主线；**前端 N-gram Hash 必须树化**（`tree_hash_ids` + `_bind_tree_hash` + slotless lookback + accepted-only 提交） | 线性 `t-1` Hash 跨分支污染、拒绝分支残留、`multistream_engram_overlap` 跨流竞争、ACLGraph replay 脏读 |

---

## 二、逐算子深度核查

### 2.1 SWA（Sliding Window Attention）

- **上游真实路径**：950DT 默认配置 `DeepSeek_V41_Flash_FP8_A5_Mixed.yaml` 走 `dsa_v41.py -> mixed_quant_attention.qsmla -> packaged_attention -> ops.mixed_quant_sparse_flash_mla`（SWA 与 CSA 单次融合调用）。
  - 容器中虽存在 `cann_ops_transformer.ops.mixed_quant_sparse_flash_mla`，但 `f28fa85` 默认未分发至此；
  - `dsa_v41_flashmla.py`（`FLASHMLA_MEGA_ATTN_DSV41`）使用 528B SWA / 288B Long FP8-E8M0 几何布局，且当前容器未安装 `flash_mla`，**本次不切换 FlashMLA**。
- **数学与 ABI 依据**：对树节点 \(v\)，可见集合 \(S_v = \operatorname{Window}_W(H_{\text{prefix}} \cup \operatorname{AncestorsInclusive}(v))\) 可完整编码为逐 token `ori_sparse_indices` + `ori_topk_length` + 扩展 `ori_block_table`，底层 Kernel 无需感知树结构。
- **两条核心 ABI 陷阱**：
  1. `seqused_ori_kv`：主线链式传 `metadata.swa.seq_lens`，但树 scratch 页逻辑坐标超出 committed 长度，树路径必须保持 `seqused_ori_kv=None`。
  2. `split_kv`：`ops.mixed_quant_sparse_flash_mla_metadata` 中 `split_kv=False` 仅依赖 query spans、不读动态 sparse lengths，适合跨层共享与 FULL ACLGraph 固定执行结构。
- **Cache 写入对齐**：统一调用主线 `write_attention_cache` -> `torch.ops._C_ascend.kv_compress_epilog_v2(...)`。

### 2.2 CSA（Compressed Sparse Attention）与 C2 Compressor

- **底层复用**：与 SWA 共享同一 `ops.mixed_quant_sparse_flash_mla`（`cmp_kv`, `cmp_sparse_indices`, `cmp_topk_length`, `cmp_block_table`, `seqused_cmp_kv=None`）。
- **跨压缩组边界公式**：设 committed prefix 长度为 \(P\)、压缩比 \(r\)、节点 \(v\) 路径新增 token 数为 \(d_v\)，则共享历史压缩 KV 数为 \(N_{\mathrm{prefix}} = \lfloor P/r \rfloor\)，路径新增私有压缩 KV 数为 \(N_{\mathrm{private}}(v) = \lfloor (P + d_v)/r \rfloor - \lfloor P/r \rfloor\)。**禁止简单按 `depth // ratio` 估算**（当 `P % r == r - 1` 时，新增 1 token 即触发新压缩组）。
- **最高正确性风险（P0）：C2 Compressor 分支隔离**：
  - 必须基于主线新接口 `compressor.pool_projected(kv, scores, metadata, prev_rows=prev_rows, prev_row_indices=prev_row_indices, normalize=True)` 严格按父链提供前驱投影行；
  - 利用主线契约（同时传 `prev_rows` 与 `prev_row_indices` 时跳过自动 ring 回写）实现验证期零污染，验证后由 `node_commit.py` 仅提交 accepted path 的压缩 KV、residual 与 ring tail。

### 2.3 QLI（Quant Lightning Indexer）

- **上游重大变更**：`packaged_attention.py:32-34,165-192` 已从 `ops.quant_lightning_indexer_dsl` 切换至 **`cann_ops_transformer.ops.quant_lightning_indexer`** & **`quant_lightning_indexer_metadata`**（`quant_mode=5` MXFP4，`descale_q.view(torch.float8_e8m0fnu)` / `descale_k.view(torch.float8_e8m0fnu)`，严禁改成 `.to()` 数值转换）。
- **容器 ABI 约束**：`mask_mode` 仅支持 `0`（non-causal）或 `3`（linear causal），**无 2D Tree Mask**；`(candidate_topk_blocks, candidate_block_size)` 严格限制为 `(-1, -1)` 或 `(2048, 8)`；schema/meta 层允许 `return_value in (0, 1)`。
- **树投机数学分解**：由 \(\operatorname{TopK}_K(H \cup A_v) = \operatorname{TopK}_K(\operatorname{TopK}_K(H) \cup A_v)\)，QLI 仅对共享历史执行 `seqused_k = prefix_lens // ratio, cmp_residual_k=None, mask_mode=0, return_value=True`，再由 `a5_joint_topk.py::merge_a5_tree_indexer_topk` 对树内私有压缩祖先（\(\le 8\) 条）打分并与历史 Top-K 联合重选，同时融合 `req_valid`。
- **第一实机验证风险（P0）**：虽然源码 schema 校验允许 `(quant_mode=5, mask_mode=0, return_value=True, candidate_topk_blocks=2048, candidate_block_size=8)` 组合，但必须在 P253 实机跑 Smoke 1 确认底层 Kernel 实际支持且尾块保留语义无异常。

### 2.4 QSLI（Quant Sparse Lightning Indexer）

- **上游真实落点**：`packaged_attention.py:26` **仍留在 `ops.quant_sparse_lightning_indexer_dsl`**（`quant_mode=1`，消费 folded twin `source_cache[2].squeeze(2)`），并未随 QLI 切到 `cann_ops_transformer`。**切勿把 QLI 的 `quant_mode=5` 误抄给 QSLI**。
- **三大 P0 风险**：
  1. **Folded cache 布局**：优先直接复用主线 `write_mxfp4_indexer_cache(..., folded=...)`；若保留 `fold_indexer_cache.py`，必须对有效区域做逐字节 + QSLI 实测打分比对。
  2. **非整块尾块（`prefix_compressed_len % 8 != 0`）**：不能假定 causal 模式的末块强制保留在 `mask_mode=0` 下自动成立，必须实测核验。
  3. **`a5_joint_topk` 分数可比性**：树侧私有祖先打分的反量化、scale 解释、head weights 聚合、ReLU 与缩放必须与主线 Indexer 严格一致。

### 2.5 Engram

- **已源码闭环确认**：直接核查 `upstream/main:vllm_ascend/models/deepseek_v41/engram/layer.py`（102 行），`AscendEngram` 为独立 `nn.Module`，无任何 causal depthwise Conv1d，仅包含 `wkv`（`ReplicatedLinear`）+ 逐 token Gate（`hbm_engram_gate` -> `tile_kernels.engram.engram_gate_fwd` / `fused_engram_gate` / `engram_gate`）。
- **四阶段结论**：
  1. **N-gram Hash（必须适配）**：线性 `t-1` Hash 会产生跨兄弟污染，必须保留 `tree_hash_ids`（沿 `tree_parents` 回溯 + committed lookback）、`_bind_tree_hash`、slotless history（`not hash_state.use_slot_cache`）与 accepted-only 历史更新。
  2. **Embedding Fetch（核心复用、生命周期适配）**：主线新增 `engram_lifecycle.py`、`edp_buffer.py`、`local_shared_vmm.py`、`shared_rdma.py`、`offload.py` 及 `multistream_engram_overlap` 均为逐 token 取表；需在树侧保证 `Stage tree_parents -> tree_hash_ids -> Fetch/EDP -> Dequant -> Gate -> Accept -> Commit` 的事件顺序，防止重绑覆盖 `_bind_tree_hash` 与 ACLGraph replay 读脏 buffer。
  3. **Dequant（100% 复用主线）**：`gather_dequantize_engram_int8` / `dequantize_fetched_engram_mxfp8`。
  4. **Gate（100% 复用主线）**：`AscendEngram` / `hbm_engram_gate` / `fused_engram_gate`（确保 `valid_engram_token_mask` / `engram_dead_mask` 覆盖无效树节点）。

---

## 三、切入新环境后 5 分钟必跑的 4 条最小 NPU 冒烟清单

1. **Smoke 1（QLI 新 ABI 组合，约 60s，最高优先）**：直接调用主线 `packaged_attention` 分发的 `cann_ops_transformer` QLI，测试 `(quant_mode=5, mask_mode=0, return_value=True, cmp_residual_k=None, candidate_topk_blocks=2048, candidate_block_size=8)` 及 `(-1, -1)` 对照，覆盖压缩 prefix 长度 `[0, 511, 512, 513, 16385]`（`2048*8+1` 触发候选块竞争与非整块尾部），核验无报错、返回结构、分数一致性及低分末块保留行为。
2. **Smoke 2（QSLI folded cache + 联合 Top-K，约 75s）**：同输入对比主线 `write_mxfp4_indexer_cache(folded=...)` 与 `fold_indexer_cache.py` 逐字节一致性；消费 Smoke 1 候选块运行 QSLI（`quant_mode=1, mask_mode=0, return_value=True`）+ `merge_a5_tree_indexer_topk`，双互斥分支各放高分私有祖先，确认仅进入所属路径且 `req_valid=False` 无泄漏。
3. **Smoke 3（SWA + CSA 融合 Attention 与 C2 分支隔离，约 90s）**：构造小树 `R -> (A->C, B->D)`，置 `prefix_len % ratio == ratio - 1`、`seqused_*_kv=None`、`split_kv=False`，使用主线 `kv_compress_epilog_v2` 写 scratch，对比树验证 vs 逐路径串行验证；大幅扰动 B/D 分支输入确认 A/C 输出逐位/容差内不变；仅接受 `A->C` 后执行下一轮 decode 验证无被拒分支残留。
4. **Smoke 4（Engram Tree Hash + FULL ACLGraph + Rollback，约 75s）**：启用 `multistream_engram_overlap=True`，相同 Graph shape 连续 replay 两次并改变 `tree_parents` / `input_ids` / `engram_valid_token_count` / accepted path，验证 `tree_hash_ids` 与逐路径参考 100% 逐元素一致、无跨轮脏读、被拒路径不进入下一轮 lookback。
