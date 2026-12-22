# DSV4.1-Flash 树投机（Tree Spec）Ascend A5 PR 适配与验收计划

> **协同设计来源**：主控（Gemini）+ 两位 `gpt-6.3-astra` (`high`, `max_turn_blended_tokens=750,000`) 架构师两轮交叉评审收敛（Architect #1 聚焦 A5 Packed-Cache ABI / MXFP4 Indexer / Dual-KV MLA；Architect #2 聚焦 BS1/BS12 TPOT 收益 / 图重放 / 质量缺陷 / 验收缺口；合计 4 轮消耗 `323.5K` blended tokens，周配额变化 `+1.0%`）。
> **代码基线**：`vllm-ascend@490ef1c316`（`dsv41_tree`）+ `vllm@c0b6f74be`（`dsv41_pinned`）；目标容器 `141.61.41.212 / dsv41_tree_tyz`（`Ascend950PR_958d`，`CANN 9.3.0`，`torch 2.13.0+cpu`，`torch-npu 2.13.0.post1+dev20261216`，`triton-ascend 3.6.0`）。

---

## 一、实机硬件与模型权重先决发现（阻塞/修正项）

> [!CAUTION]
> **当前宿主机 `141.61.41.212` 仅检测到 7 张 NPU（`NPU ID 0..6`，其中 `2..6` 状态为 `Warning`，缺少 8 号卡）**。
> - `DeepSeek-V4.1-Flash-1017` 含 `num_attention_heads=64`、`engram_n_heads=8`，交接基线为 **TP8 / EP8**，无法在 7 卡节点拉起 TP8 正式推理。
> - **Gate 0 单卡 DSL 微探针**可直接在本机 `Health: OK` 的 NPU 0/1 上立即执行；完整 **TP8 / EP8 链式基线与 BS1/BS12 性能验收**需确认是否更换/恢复为 8 张健康卡的 A5 PR 节点（或明确降维部署拓扑）。

- **本机已发现模型权重**：`/mnt/weight/DeepSeek-V4.1-Flash-1017`（48 个 `safetensors` 分片，`model.safetensors.index.json`，~498 GB，实为原生 A5 MXFP8/MXFP4 权重）：
  - `quantization_config`: `{"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"}`
  - 层与索引拓扑（已从 `config.json` 实测确认）：40 层 Target + 3 层 NextN；`kv_source_layer_ids=[2, 8, 14, 20]`（0–1 纯 SWA，2–19 C2，20–39 C1）；`index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36]`，`index_n_heads=32`，`index_head_dim=128`，`index_topk=512`；**`candidate_source_layer_id=20`，`candidate_topk_blocks=2048`，`candidate_block_size=8`**（覆盖 `2048 × 8 = 16,384` 行，完整覆盖 `8192` 上下文无淘汰）；`dspark_block_size=5`，`dspark_markov_rank=256`，`engram_layer_ids=[1, 14]`。
- **交接脚本必改项**：
  1. [bench/run.py](file:///D:/gemini-workspace/dsv4.1树投机A5/codex_handoff_20261222/bench/run.py#L78) 硬编码 `quantization="ascend"`（面向 A3 ModelSlim W4A8），需对本机权重显式切换为 **`quantization="deepseek_v4_fp8"`**（对应 `vllm_ascend/quantization/configs/fp8_config.py:114–143`、`w8a8_mxfp8.py:608–663`、`w4a8_mxfp4.py:497–518`），避免依赖不稳定的自动回退。
  2. [tools/preflight.py](file:///D:/gemini-workspace/dsv4.1树投机A5/codex_handoff_20261222/tools/preflight.py#L46-L52) 硬编码 A3 85 分片 `quant_model_weights.safetensors.index.json`，需为本机 48 分片建立独立 A5 权重清单并验证 `DSpark` / `Engram` 分片完整。

---

## 二、核心架构收敛：A5 原生双 KV 零拷贝树验证

### 2.1 为什么 A5 不应沿用 A3 的 BF16 搬运 + 双路 MLA

实机已确认 A5 PR 容器内置 6 个 `ops.*` DSL 模块，其中 **`ops.mixed_quant_sparse_flash_mla`** 原生支持在**单次调用**中同时传入 `ori_kv`（SWA MXFP8, 544 B/行）与 `cmp_kv`（CMP MXFP4, 320 B/行）以及逐 query 的 `ori_sparse_indices` / `ori_topk_length` / `cmp_sparse_indices` / `cmp_topk_length` 与独立页表 `ori_block_table` / `cmp_block_table`。

- A3 BS12 树投机（Budget 15 → 192 行）因单请求 1-pass MLA 与 O1/O2 均失效，退化为：每层搬运 **120 MiB** BF16 临时页（SWA 24 MiB + CMP 96 MiB）+ 长上下文层 **2 次 MLA + LSE 合并**。
- A5 原生路线（BS1 与 BS12 统一架构）：
  - **扩展物理缓存后端 + 行分区共享私有页（Row-Partitioned Scratch Pages）**：在物理缓存尾部 `[P_history, P_all)` 预留不交由调度器管理的树私有页（与历史页共享同一 Tensor base address 与 32B 对齐 `block_stride`）。
  - 每请求分配 16 行槽位（覆盖 Budget 8–15），BS12 每平面仅需 2 页 SWA/C1、3 页 C2，总预留约 **10.1 MiB/轮**（相较每请求独享整页 58.3 MiB 降幅 ~83%；单请求诊断模式可回退独享页）。
  - 节点验证仅写入 **174.75 KiB**（BS12/B15）打包节点行，经扩展验证页表与显式祖先 `ori_sparse_indices` / `cmp_sparse_indices` 直接调用**单次双 KV `mixed_quant_sparse_flash_mla`**，历史页全程只读。

```mermaid
flowchart TD
    A["Target Hidden [T, H]"] --> B["Q Proj + Depth RoPE"]
    A --> C["SWA Private Packed (544B/row, MXFP8)"]
    A --> D["C1/C2 Compressor -> CMP Private Packed (320B/row, MXFP4)"]
    D --> E["MXFP4 Index K (64B) + E8M0 Scale (4B)"]
    E --> F["Prefix QLI/QSLI + Ancestor Joint Top-512 (Mode B, Mode A oracle)"]
    C --> G["Ancestor Visibility -> ori_sparse_indices [T,1,128] & ori_topk_length"]
    F --> H["cmp_sparse_indices [T,1,512] & cmp_topk_length"]
    B --> I["Single-Pass ops.mixed_quant_sparse_flash_mla (Dual-KV)"]
    G --> I
    H --> I
    I --> J["Inv RoPE + O Proj -> Greedy Tree Reject"]
    J --> K["Direct Byte-Copy Commit (SWA/CMP/K/Scale) via slot-map"]
    K --> L["Post-Commit fold_indexer_cache_rows ([BS*(D+1), 2], -1 padded)"]
    L --> M["Root-Inclusive C2 Ring Commit + Query Compact"]
```

### 2.2 三大硬件准入门槛（Gate 0 单卡微探针 — 写框架代码前必跑）

在修改 15+ 框架文件之前，先在单卡 `Ascend950PR_958d` 上独立运行 6 项 DSL 探针，同时测出正确性与微秒级耗时矩阵：

| 探针 | 验证内容 | 通过标准与失败回退 |
| :--- | :--- | :--- |
| **A1 — Dual-KV 精度** | BF16 Q `[T,H,512]` + UINT8 SWA `[P,128,1,544]` + CMP `[P,128/64,1,320]`, `quant_mode=1`, 真实 `sinks` | 与离线反量化 FP32 参考对齐；`sinks` 仅计一次 |
| **A2 — 稀疏空洞与置换页** | `prefix=125`，私有页逻辑起始 `128`，选取 `[122,123,124,128,131,135]` 并打乱物理页、毒化未选中行 | 输出仅依赖选中行，毒化行影响严格为 0；失败则回退到打包行紧凑收集（42.75 MiB vs A3 120 MiB，仍保留单次双 KV MLA） |
| **A3 — 同页行分区隔离** | 两请求共享同一物理 scratch 页（偏移 0 与 16），写入不同哨兵 | 改写请求 B 对请求 A 输出零影响；失败则回退 1-page-per-req（~58.3 MiB） |
| **B — `seqused_*` 语义** | 固定 sparse IDs，扫描 `seqused_*`（真实路径长 vs 最大 ID+1 vs 完整逻辑页界） | 确认不触发隐式因果裁剪；若触发则回退为“每节点虚拟序列 + 仅复制半满尾页”单次 MLA |
| **C1 — MXFP4 QLI/QSLI `mask_mode=0`** | `R=1/2`，前缀 `511/512/513/1023/1024/1025`，`candidate_block_size=8` | 所有 query 对已提交前缀可见性一致且与独立参考打分对齐；失败则走 per-node `mask_mode=3` 虚拟索引序列 |
| **C2 — `split_kv` 与本地头数** | 直接调 DSL `split_kv=True/False`、`Hq=8/16/64`（实测 TP 本地头数）、`T=9/13/16/108/156/192` + ACLGraph 变长重放 | 核验 `dsa_v41.py:1535,1655` 硬编码 `num_heads_q=64` 问题及 `ops/packaged_attention.py:427–444` 补暴露 `split_kv` 的收益 |

### 2.3 MXFP4 树索引与提交事务约定

- **QSLI 候选块等价性（Mode B 优先，Mode A 作 Oracle/Fallback）**：
  - 实测本机模型 `candidate_topk_blocks=2048, candidate_block_size=8`（覆盖 `16,384` 行），在 `max_model_len=8192` 验收负载下候选过滤器不会发生满额淘汰，**Mode B（前缀 QLI/QSLI + 新 Triton `a5_joint_topk.py` 合并祖先重排 Top-512）** 可在保证等价的前提下避免逐节点索引复制。
  - 保留 **Mode A（每节点虚拟索引序列 + 尾页复制，BS12 约 1.58 MiB）** 用于单元测试对照与超长上下文（`>16K`）饱和回退。
- **提交与 8 行折叠副本（禁止在 `chain_pack.py` 注册 ratio 8）**：
  - SWA（ratio 0, 544B）、CMP（ratio 1/2, 320B）、Index K（ratio 1/2, 64B）、Index scale（ratio 1/2, 4B）通过扩展 `node_commit.py` 的 **slot-map 源寻址直接字节拷贝**提交至原调度页表（compact snapshot 保留作调试对照）。
  - 提交完成后，由固定形状设备缓冲 `accepted_index_slots: [BS*(max_depth+1), 2]`（无效位填 `-1`）调用现有 `ops/triton/fold_indexer_cache.py:fold_indexer_cache_rows` 增量刷新受影响的 8 行折叠组，保持未修改 lane 与落选分支零污染。
  - C2 保留 `compressor.py` 的发射掩码（非发射行给无效槽位）与 root-inclusive 环形缓冲提交。

---

## 三、BS1 / BS12 TPOT 收益策略与止损门槛

### 3.1 定量门槛（$R_{\text{step}} < R_{\text{AL}}$）

$$\text{TPOT 收益} \iff \frac{T_{\text{step,tree}}}{T_{\text{step,chain}}} < \frac{\text{AL}_{\text{tree}}}{\text{AL}_{\text{chain}}}, \qquad \text{工程目标：} R_{\text{step}} \le 0.95 \times R_{\text{AL}}$$

以 A3 实测 AL 增益作为初筛参考（正式数值以 A5 chain-7 实测重算），BS12 相对 A5 chain-7（设 `T_chain = 100`）允许的树单步总增量预算极窄，**GSM8K 是最难突破的单元**：

| 成本项（以 A5 chain-7 单步 = 100 计） | BS12 GSM8K 预算 | BS12 古文背诵 预算 | 优化手段 |
| :--- | :---: | :---: | :--- |
| Target 额外 FFN / MoE / LM-Head 行 | `≤ 6` | `≤ 15` | **核心抓手：BS12 下调 Budget 至 8–10（108–132 行，仅 +12.5%~+37.5%，而非 B15 的 +100%）** |
| Markov + 构树增量 | `≤ 2` | `≤ 3` | TopK 降为 4–6（Markov 词表校正行由 588 → 300）；评测 `P1_SCORE_MODE`；按需补齐 `expand_tree_level_fast` 原链约束与稳定并列排序 |
| Attention + Joint TopK 增量 | `≤ 2` | `≤ 4` | A5 原生单次双 KV MLA + 行分区零拷贝私有页 + Mode B |
| Commit + Graph 调度增量 | `≤ 1` | `≤ 2` | slot-map 直接字节提交 + `fold_indexer_cache_rows` + 多请求 `O6_ASYNC_PREFIX` + FULL 图静态捕获 |
| **Tree 单步总预算上限** | **`≤ 111`** | **`≤ 124`** | 对应在 A3 参考 AL 倍率（1.172 / 1.315）下实现 ≥5% TPOT 收益 |

### 3.2 分档搜索与止损（Pivot）规则

- **推荐起跑配置**：BS1 用 `D7 / B15 / K8`；BS2–4 用 `D7 / B12 / K6`；BS6–8 用 `D7 / B10 / K4–6`；**BS12 首选 `D7 / B8–10 / K4–6`**（对照 `B12/B15` 与 `chain-7`）。
- **O 系列门控取舍**：淘汰 A3 BF16 专用的 `O1_PRIVATE` / `O2_SWA` / `1PASS_MLA`；暂缓 A5 `O3`（需新写 RoPE+MXFP8 融合算子）；保留并向多请求推广 `O6_ASYNC_PREFIX`、固定 QSL（`O4`）与 FULL 图键隔离。
- **Pivot 1**：若 `B10/B12` 在任一核心任务 `R_step ≥ R_AL`，立即收敛至 `B8/K4` + 融合打分，停止继续放大 Budget。
- **Pivot 2**：若 `B8` 仍无法转正，则测试 `D5/D6` 或置信度裁剪；若 5 组独立配对仍无正收益，该并发档位配置 `chain-7` 回退并如实记录验收状态。

---

## 四、质量与稳定性缺陷根治计划（性能验收前置门槛）

1. **BS12 长诗缺段（含新发现的更广质量问题）**：
   - 审查交接包原始输出 `reference/tree15u77/poem_{0,1,2}.json` 发现：除 #4/#10 两轮均漏《琵琶行》中段外，**树组 #12 存在串诗/替换原句，且链式基线 #11/#12 亦存在局部串诗**；树组 12 条输出哈希在预热与两轮正式间逐序号完全一致（强确定性故障）。
   - **定位顺序**：固定输入与槽位，在**首个 token 分歧前**冻结共同前缀，对比普通 Target / chain-7 / tree eager / tree FULL，依次排查 `model_runner.py` 请求重排与 slot 映射 → `full_graph.py` 重放状态 → C2 奇偶/commit → Top-512 候选与 Engram 父链 → 低 margin 量化翻转；未定位前禁止进入性能验收。
2. **Mixed-batch 越界与离题（连续服务 / `ais_bench` 必过项）**：
   - 已定位两处源码缺陷：① `worker/v2/model_runner.py:1339–1351` 用总请求数 `n_req` 遍历 decode 子集 `query_cu_cpu` 导致越界；② `attention/dsa_v41.py:1158–1160` 缺少显式 mixed-phase 分派（未像 `dsa_v1.py:2592–2625` 那样按 `mixed.decode.token_indices` 分离 prefill 与 decode、并在 `linear_prefill_scope()` 走线性 prefill）。
   - **修复策略**：固定批验证期间对 mixed-batch 保持显式 guard，随后在 M4 完成双缺陷完整修复与回归（保持 mixed-batch 走 eager、纯 decode 走 FULL）。

---

## 五、分阶段实施里程碑与文件清单

| 阶段 | 预计工期 | 核心工作 | Go / No-Go 退出门槛 |
| :--- | :---: | :--- | :--- |
| **Gate 0** | D1 | 在本机单卡（NPU 0/1）执行 6 项 DSL 探针（A1/A2/A3/B/C1/C2） | 明确零拷贝 vs 尾页 fallback 路线，产出微秒级耗时表 |
| **M0** | D1–2 | 修正 `bench/run.py`（`deepseek_v4_fp8`）与 `preflight.py`（48 片清单），跑通真实权重 **DSpark chain-7** 短/长输入与 FULL 重放 | 8 卡节点上 chain-7 精度、显存、图重放全通过，冻结 A5 基线 |
| **M1** | D3–5 | 实现扩展物理缓存、行分区私有页（`cache_config.py`, `attn_utils.py`, 新 `a5_packed_pages.py`）、C2 掩码保持、slot-map 提交与 `fold_indexer_cache_rows` | 0–7 步全档位接受长度与串行链式字节一致，落选分支零污染 |
| **M2** | D6–8 | 实现 `_forward_tree_a5` 单次双 KV MLA、暴露 `split_kv`、实现 MXFP4 树索引（Mode B + 新 `a5_joint_topk.py`）与 Mode A oracle 对拍 | BS1/2/12 C1/C2 跨越 Top-512（511–513 / 1022–1026）与串行参考一致，兄弟扰动零影响 |
| **M3** | D9–11 | 接入 FULL 图键隔离、多请求 `O6_ASYNC_PREFIX`、Engram、异步调度，复现并关闭 BS12 长诗缺段问题 | eager → FULL sync → FULL async 跨换槽/早停/尾批无脏状态，长诗与古文全文质量过关 |
| **M4** | D12–13 | 修复 `model_runner.py:1339–1351` 与 `dsa_v41.py:1158–1160` mixed-phase 分派 | 连续补位混合批无越界、离题、触顶与串写 |
| **M5** | D14–17 | 开展 BS1/2/4/6/8/12 的 Budget（8–15）× TopK（4–8）搜索、Markov/构树优化与各 rank trace 归因 | 古文与 GSM8K 在核心 BS1/BS12 进入正收益区间（目标 ≥5%） |
| **M6** | D18–20 | 冻结配置，执行 ≥5 组独立反序配对重复、古文全文评分、GSM8K 1,319 题全量精度与 `ais_bench` 服务验收 | 置信区间下界 > 0、正式轮新增捕图为 0、无未解释质量退化 |

**核心改动文件清单（`vllm_ascend/` 相对路径）**：
- **P0**：`device/hardware_profile.py`、`device/device_op.py`、`models/deepseek_v41/cache_config.py`、`worker/v2/attn_utils.py`、`attention/dsa_v41.py`、`models/deepseek_v41/mixed_quant_attention.py`、`ops/packaged_attention.py`、**新增** `ops/triton/spec_decode/tree/a5_packed_pages.py`、`models/deepseek_v41/indexer.py`、`models/deepseek_v41/compressor.py`、`worker/v2/spec_decode/tree/{chain_pack.py,node_pool.py,full_graph.py}`、`ops/triton/spec_decode/tree/node_commit.py`。
- **P1**：**新增** `ops/triton/spec_decode/tree/a5_joint_topk.py`、`models/deepseek_v41/model.py`、`worker/v2/spec_decode/tree/{commit.py,kv_layout.py,builder.py,scoring.py}`、`worker/v2/model_runner.py`（mixed-batch 修复）。

---

## 六、交接包测试资产审计（已有 vs 缺失）

| 验收目标 | 交接包内是否已有 | 现状与具体缺口 |
| :--- | :---: | :--- |
| **古文背诵（`prose`）** | **已有提示，缺全文评分** | [bench/run.py](file:///D:/gemini-workspace/dsv4.1树投机A5/codex_handoff_20261222/bench/run.py#L14) 已有 4 篇组合提示（《滕王阁序》《出师表》《岳阳楼记》《兰亭集序》，max_tokens=4096）；但 [bench/compare.py](file:///D:/gemini-workspace/dsv4.1树投机A5/codex_handoff_20261222/bench/compare.py#L9-L29) 仅查 4 篇名 + 4 短句，**无全文标准文本、段落完整性/顺序/重复/串篇自动校验** |
| **长诗默写（`poem`）** | **已有提示，缺全文评分** | [bench/run.py](file:///D:/gemini-workspace/dsv4.1树投机A5/codex_handoff_20261222/bench/run.py#L13) 已有 4 篇提示与历史漏段记录；同样缺少全文真值校验（导致历史 #12 串诗未被原脚本检出） |
| **GSM8K** | **数据完整，脚本截断** | [reference/test.jsonl](file:///D:/gemini-workspace/dsv4.1树投机A5/codex_handoff_20261222/reference/test.jsonl) 含完整 **1,319 题**且标签全部可解析；但 `run.py:98` / `compare.py:80` 写死仅测前 **50 题**（BS12 下满批率仅 35%–37%，且 BS1 默认不含 GSM8K） |
| **BS1 / BS12 / 其他 BS** | **仅限 BS1 与 BS12** | `run.py:22` 与 `compare.py:51` 硬编码 `bs in (1, 12)`，**缺少 BS2/4/6/8（或更大 BS）及纯满批 `active_bs==BS` 逐轮 TPOT 统计** |
| **长上下文（>Top-512）** | **缺失** | 仅有 CPU 单测边界，**缺少针对真实模型 2K–8K prompt prefill 跨越 C1(512)/C2(1024) 索引阈值的设备精度与 TPOT 测试** |
| **`ais_bench` 在线服务验收** | **缺失** | 交接包全部为离线 `vllm.LLM` 固定批脚本，**无 `ais_bench` 对应的 GSM8K 数据目录部署、古文自定义数据集配置、服务启动与并发压测配置** |
| **模型权重 & 8 卡算力** | **权重本机已有，缺 8 号卡** | 本机 `/mnt/weight/DeepSeek-V4.1-Flash-1017` 为 48 片原生 `fp8/ue8m0/fp4` 权重（非交接包 A3 85 片 `w4a8`）；**当前机器仅 7 张 NPU（0–6，2–6 Warning）** |
