# DSV4.1 Ascend A5 树投机：HC_Pre / HC_Post / MegaMHC 与 Engram 算子适配核查表

> **核查基线**
> - **核查日期**：`2026-12-23`
> - **对照代码**：
>   - 上游主线：`vllm-project/vllm-ascend` `upstream/main`（`f28fa85`）
>   - 树投机分支：`YzTongNiar/vllm-ascend` `dsv41_tree_a5`（`a1d7bcd`）
> - **核心结论**：
>   - **算子本体需要为 Tree 改动的只有 1 个**：Engram 前端 N-gram 哈希 Triton 算子 **`_hash_ids_kernel`**（`vllm_ascend/ops/triton/engram_hash.py`），因为 N-gram 前驱回溯必须沿 `tree_parents` 走树祖先链。
>   - **`HC_Pre`（`npu_hc_pre_v3`）、`HC_Post`（`npu_hc_post`）、`MegaMHC`（`deep_gemm[_pod].mega_mhc`）以及 Engram 后端查表与 Gate（`tile_kernels.engram.engram_gate_fwd` / `fused_engram_gate`）全部是 per-token 逐行独立算子，本体均无需为 Tree 改动**；Rebase 到 `upstream/main` 时仅需在框架侧做好 3 处接线衔接。

---

## 一、算子级适配总表

| 模块 | 功能 | 对应算子 / Kernel | 算子实现类型 | 所在文件（`upstream/main`） | 算子本体是否需改 Tree | 框架接线是否需改 | 原因说明 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **HC_Pre** | 残差多流投影 + Sinkhorn + 预混合 | `torch.ops._C_ascend.npu_hc_pre_v3` | AscendC (`_C_ascend`) | `vllm_ascend/models/deepseek_v41/model.py:1276` | **否** | 否 | 严格 per-token 逐行独立，仅在单 token 的 `hc_mult=4` 条流内混合，无树拓扑/位置/KV 依赖 |
| **HC_Post** | 残差多流写回更新 | `torch.ops._C_ascend.npu_hc_post` | AscendC (`_C_ascend`) | `vllm_ascend/models/deepseek_v41/model.py:1289` | **否** | 否 | 同上，per-token 逐行独立，对树宽 `W=16` 无 shape 限制 |
| **MegaMHC** | 跨层融合 `HC_Post + HC_Pre + RMSNorm` | `deep_gemm.mega_mhc` / `deep_gemm_pod.mega_mhc`（封装为 `vllm_ascend::dsv41_deepgemm_mhc`） | DeepGEMM / Pod C++ | `vllm_ascend/models/deepseek_v41/mega_mhc.py:21,84` | **否** | 否 | per-token 逐行独立，仅要求 `hc_mult==4`、`hidden_size%1024==0`、`bf16`、`rows>0`；开启传统 masked MC2 图时主线会自动回退至 `npu_hc_pre_v3` / `npu_hc_post` |
| **MegaMHC + QKV** | 跨层融合 `MegaMHC + MXFP8 QKV 预量化` | `vllm_ascend::dsv41_deepgemm_mhc_qkv`（调 `deep_gemm.mega_mhc`，内部用 `round_up(rows, 32)` 对齐 scale stride） | DeepGEMM C++ | `vllm_ascend/models/deepseek_v41/mega_mhc.py:117`、`model.py:1370` | **否** | **是（透传消费）** | 算子本身无需改；但树路径 `_forward_tree_a5` 需接收并消费上游 `mhc_state.attention_qkv` 传入的 `packed_qkv`（直接喂给 `input_projections.project_qkv`），且需保证 DP4 ACLGraph 捕获/重放时 `_can_emit_packed_attention_input` 判定一致 |
| **MegaMHC + MoE** | 融合 `MegaMHC + MXFP8/MXFP4 写入 MegaMoE SymmBuffer` | `vllm_ascend::dsv41_mega_mhc_moe`（调 `deep_gemm_pod.mega_mhc` + `fp8_fp4_mega_moe`） | DeepGEMM Pod C++ | `vllm_ascend/models/deepseek_v41/mega_mhc_moe.py:7` | **否** | **轻度核验** | 算子本身无需改；仅需在切换 `DeepGEMM MegaMoE` 时核验空闲/部分 DP padding 行不含 `NaN/Inf` 污染路由 |
| **Engram 前端请求索引** | Token 到 Request ID 映射 | `_engram_req_index_kernel` | Triton | `vllm_ascend/ops/triton/engram_hash.py:9` | **否** | 否 | 按 `query_start_loc` 查归属请求，树节点在请求内连续排布，直接复用 |
| **Engram 前端 N-gram Hash** | 计算 2-gram / 3-gram 查表索引 | **`_hash_ids_kernel`**（`dsv41_tree_a5` 额外封装 `tree_hash_ids`） | **Triton** | `vllm_ascend/ops/triton/engram_hash.py:49` | **是（唯一需改的算子）** | **是** | 链式直接取 `offset-1, offset-2`；**树投机必须按 `tree_parents[req, slot]` 沿祖先链回溯前驱 token**（越过根节点后再回落到 `lookback_token_ids` 历史窗口），防止误读兄弟节点导致查表错误 |
| **Engram 查表 / Offload** | Embedding 查表与异步搬运 | HBM / CPU Offload / EDP Buffer / Shared VMM / RDMA | Python / C++ (`engram_vmm`, `engram_hixl`) | `vllm_ascend/models/deepseek_v41/engram/{embedding,npu,offload,edp_buffer,local_shared_vmm,shared_pool,shared_rdma}.py` | **否** | **是（图时序）** | 查表按算好的 `hash_ids` 逐行 gather，与树拓扑无关；仅 `full_graph.py` 需保持捕获暂存 `_engram_inputs` 与重放 `prepare_engram()` 时序 |
| **Engram 后端 Gate 注入** | `wkv` 投影 + 门控注入 4 条残差流 | `vllm_ascend::dsv41_hbm_engram_gate`（调 `tile_kernels.engram.engram_gate_fwd`）、`fused_engram_gate`（Triton）、`fused_engram_gate_a3`（Triton `_engram_gate_a3_kernel`） | TileKernels / Triton | `vllm_ascend/models/deepseek_v41/engram/layer.py:21,82-99`、`ops/triton/engram_gate*.py` | **否** | 否 | 严格 per-token 逐行独立，无跨 token 依赖 |

---

## 二、Rebase 到 `upstream/main` 时的框架接线要点

### 1. HC_Pre / HC_Post / MegaMHC 侧
1. **`packed_qkv` 透传消费（`model.py:1370-1391, 1411-1423`）**
   - 当 `_can_emit_packed_attention_input(x)` 为真（`0 < metadata.swa.num_actual_tokens <= x.shape[0]` 且 `impl._pure_decode(metadata.swa)`）时，上一层尾部的 `mega_mhc_qkv` 会将预量化 MXFP8 `(activation, scale)` 存入 `mhc_state.attention_qkv`，并传入 `dsa_v41_forward(..., *packed_qkv)`。
   - Rebase 后的 `_forward_tree_a5` 应透传消费 `packed_qkv`（喂给 `input_projections.project_qkv(..., packed_input=packed_qkv)`），同时保证 DP4（含 idle DP dummy step）在 ACLGraph 捕获与重放时判定一致，避免跨卡图签名分叉。
2. **MC2 与 MegaMHC 自动互斥（`model.py:1221-1227, 1150-1155`）**
   - `use_deepgemm_mega_mhc` 显式要求 `not _uses_masked_mc2_graph(...)`：先走传统 MC2 + `FULL` ACLGraph 时自动回退 `npu_hc_pre_v3` / `npu_hc_post`（零风险）；切换到 `DeepGEMM MegaMoE` 时自动激活 `MegaMHC` + `mega_mhc_moe`。
3. **Engram 层与 Aux Hidden States 边界（`model.py:1358-1360, 1431-1433, 2594-2609`）**
   - 主线在 `self.engram is not None` 时自动关闭跨层融合以物化 `residual`，并保持 `aux_hidden_states` 读取物化 `residual`；树投机直接复用主线 `DecoderMHCState` 生命周期即可。

### 2. Engram 侧
1. **`_hash_ids_kernel` 合入主线新版（`vllm_ascend/ops/triton/engram_hash.py`）**
   - `upstream/main` 已将 `valid_token_count`、`image_token_id`、`mask_out`、`blocked_mask`、`layer_first` 融合进 `_hash_ids_kernel` 并接入 `_EngramJitKernel` warmup。
   - Rebase 时不可直接覆盖回旧版，必须将 `tree_parents` / `tree_parents_stride` 祖先回溯逻辑干净合入新版 `_hash_ids_kernel`。
2. **消除猴子补丁绑定（`hash_state.py` & `model_state.py`）**
   - 旧分支 `dsv41_tree_a5` 用 `_bind_tree_hash` 替换 `state.forward`，会与主线 `AscendNgramHashState.forward` 新增的多个关键字参数（`slot_mapping`、`block_table`、`valid_token_count`、`mask_out`、`blocked_mask`、`layer_first`）冲突。
   - Rebase 时应改为在 `AscendNgramHashState.forward` / `_hash_launch_args` / `register_hash_warmup` 中原生支持可选 `tree_parents` / `tree_num_nodes` 参数，并在 `EngramModelState` 中保留缓冲写入与 `finish_execution` 清理。
3. **ACLGraph 与异步重叠时序（`worker/v2/spec_decode/tree/full_graph.py`）**
   - 保持捕获期暂存 `_engram_inputs`、重放前后触发 `prepare_engram()` 的时序，与主线 `multistream_engram_overlap=true` 及 `num_tokens_across_dp` 对齐。
   - N-gram 历史窗口在拒绝采样产出最终 accepted 链之后更新，天然无需额外树回滚。
   - 可复用 `tests/dsv41/framework/test_engram_tree_and_speculator.py` 的 CPU 契约测试回归验证。
