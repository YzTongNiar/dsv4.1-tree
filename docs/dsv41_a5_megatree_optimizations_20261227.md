# DeepSeek-V4.1 Ascend A5 MegaTree V2 核心优化点总结（2026-12-27）

- **代码基线与交付**：`YzTongNiar/vllm-ascend@dsv41_tree_a5_main_rebase`（`f21167f` → **`d526a0788f9a611708c89ca9d6e5848fdba08744`**，配套 `vllm@c966421b` 0 核心补丁）
- **总体实测成效**（8× Ascend 950PR, DP8/TP1/EP8, `FULL_DECODE_ONLY`，同口径 `ais_bench` CSV）：
  - **纯树投机净收益（严格同代码 `R3 B15/K8` vs `after_r3_b0_k7`）**：
    - GSM8K 128K（99.02% PC）：AL `+22.83%`（`3.6303 → 4.4592`），ITL 反降 **`-0.8 ms`（-3.3%，`R_step=0.967×`）**，TPOT **`6.6 → 5.2 ms`（-21.2%）**，OutTP **`136.72 → 168.98 tok/s`（+23.6%）**；
    - 赤兔 Chitu 4 场景：`B15/K8` 下 AL `+19.82%`、ITL **`-0.6 ms`（-2.5%）**、TPOT **`5.8 → 4.7 ms`（-19.0%，p90 -22.2%）**；`B23/K8` 下 AL `+27.63%`（`5.3204`）、p50 TPOT **`5.8 → 4.7 ms`（-19.0%）**、OutTP **`129.60 → 184.28 tok/s`（+42.2%）**；
    - GSM8K-in2048：`B15/K8` 下 AL `+11.37%`、ITL **`-0.8 ms`（-3.4%）**、TPOT **`6.1 → 5.3 ms`（-13.1%）**；`B23/K8` 下 p50 TPOT **`6.2 → 5.1 ms`（-17.7%）**。
  - **公共骨干算子纯收益（链式 `after_r3_b0_k7` vs `before_f21167f_b0_k7`）**：
    - 三场景 `AL` 逐位一致（0 精度漂移），单步 ITL 统一降低 **`-0.8 ~ -0.9 ms`（-3.2% ~ -3.6%）**，TPOT 降低 **`-3.2% ~ -4.3%`**（128K `6.9 → 6.6 ms`、赤兔 `6.0 → 5.8 ms`、in2048 `6.3 → 6.1 ms`）。

---

## 优化归属总览：纯树投机专属优化 vs 骨干共用算子优化

| 归属类别 | 轮次 | 优化项 | 关键代码路径 | 受益范围 | 实测归因收益 |
| :---: | :---: | --- | --- | --- | --- |
| **纯树投机专属** | R1 | 有界 Markov 转移表 $P_d$ + 单核 Triton `best-first` 树构建 | `ops/triton/spec_decode/tree/mega_tree.py`、`worker/v2/spec_decode/tree/{scoring,builder}.py` | 仅树投机 | 与无限制堆 Oracle 逐位一致，8 卡仅 `22.4 us/步`；支撑 `B15/B23/B31` |
| **纯树投机专属** | R1 | 免重复剪枝布局定型 + 向量化 `greedy_tree_reject` | `ops/triton/spec_decode/tree/{fused_layout,greedy_reject}.py` | 仅树投机 | 消除冗余排序与串行链表遍历，拒采核压至 `7.2 → 5.9 us` |
| **纯树投机专属** | R1 | MegaTree V2 生命周期与 `A5TreeVerifyState` 单次 Commit 边界 | `worker/v2/spec_decode/tree/{verify_state,speculator,rejection_sampler,commit,full_graph,node_pool,transport}.py`、`core/tree_scheduler.py`、`worker/v2/model_runner.py` | 仅树投机 | Host 空隙压至 `0.246 ms/步`，R1 单步 ITL 相对旧树直降 **`-1.2 ~ -1.3 ms`** |
| **纯树投机专属** | R1 | 8 卡树配置重入幂等与 `best-first` warmup 边界加固 | `platform.py`、`worker/worker.py`、`tree_config.py` | 仅树投机 | 修复 `load_dspark_model` `replace()` 重入与 warmup 贪心校验，兼容 `tree_spec_config` 别名 |
| **纯树投机专属** | R2 | `topk_lse_v2` 三合一（动态 64-AIV + 融合 Markov Add + 放宽 `M<=64`） | `ops/triton/spec_decode/tree/topk_lse_v2.py`、`worker/v2/spec_decode/tree/scoring.py`、`dflash/aclgraph.py` | 仅树投机 | 消除 `31.56~66.6 MiB/步` HBM 写读与 7 次 add launch，`_split_topk_lse` 含融合 add 仍由 `0.327 → 0.279 ms`（-14.7%），解锁 `B23/B31 BS=2` |
| **纯树投机专属** | R2 | 图外热路径优化（`parents` 直传 + `num_rejected` 复用 + `chain_pack` 静态缓存 + `metrics` 精简） | `worker/v2/spec_decode/tree/{rejection_sampler,chain_pack,metrics}.py` | 仅树投机 | `greedy_reject` 降 `18.1%`，消除每步 `torch.searchsorted` 与临时分配；经 RedRSI `43~70 ms` 8 卡热更验通 |
| **纯树投机专属** | R2 | `a5_joint_topk` 扁平 64-AIV 调度与按 `W` 自适应 head tiles | `ops/triton/spec_decode/tree/a5_joint_topk.py` | 仅树投机 | 保持 `BH=4` FP32 归约顺序，适配 `W=16/24/32`（与上述两项合计贡献 R2 树专属约 **`-0.2 ~ -0.3 ms/步`**） |
| **骨干共用算子** | R2 | A5 专用逐阶段 BF16 RN `clipped_swiglu_triton` 融合核 | `ops/triton/activation/clipped_swiglu.py`、`device/device_op.py`、`envs.py` | **链式 & 树投机共用** | 消除 43 层 387 个细碎激活核，单卡 `NPUGraph` **`5.1×~5.9×`** 且 `0 bit mismatch` |
| **骨干共用算子** | R3 | `cbd.norm_input` 接入原生 `npu_rms_norm_dynamic_mx_quant` 多消费者共享 | `ops/cannbot_dsl/__init__.py`、`envs.py` | **链式 & 树投机共用** | 0 改动受保护 Attention 文件即消除 43 次 5120 宽度重复 `DynamicMxQuant`（`260 → 217 次/步`），`0` 字节误差（与上项合计为链式带来 **`-0.8 ~ -0.9 ms/步`**、TPOT **`-3.2% ~ -4.3%`**） |
| **工程提效底座** | 全程 | 零 API Key「Gemini + Codex + RedRSI 热更新底座」 | `redrsi_dsv41_950pr/{dsv41_hotswap_entrypoint,hotswap_ctl,launch_dsv41_hotswap_template}` | 开发迭代基础设施 | 修复 FastAPI v2 `/orsi/control` 400 缺陷，8 卡图外热迭代耗时从 ~8 分钟冷重启压至 **43~70 ms** |

---

## 一、Round 1 优化：MegaTree V2 框架收口与 Best-First 预算树搜索（`ed10d23`）

### 1.1 【纯树投机专属】静态有界 Markov 转移表 + 单核 Triton `best-first` 树构建
- **痛点**：原 `legacy` 构建器在每一层先按固定宽度 `K=8` 做 Beam 截断，容易在浅层提前丢弃深层高概率路径；同时 DSpark 具有父节点条件 Markov 偏置，无法直接照搬上游共享候选表。
- **方案**：在 `vllm_ascend/worker/v2/spec_decode/tree/{scoring.py, builder.py}` 与 `vllm_ascend/ops/triton/spec_decode/tree/mega_tree.py` 引入数学上界容量 $P_d = \max\{j \le K P_{d-1} : \sum_{h=0}^{d-1} \lceil j / K^h \rceil \le B\}$（`B15/K8 -> [8,13,12,11,10,9,8]`、`B23/K8 -> [8,20,19,18,17,16,16]`），通过 `_pack_best_first_level_kernel` 与单核 `_build_tree_best_first_kernel` 在设备侧完成全局最佳优先展开，并经 800 组独立无限制 FP32 堆 Oracle 证明无截断缺陷。
- **配套减负**：在 `fused_layout.py` 提取 `_write_links` 与 `finalize_selected_tree_layout_triton` 免去重复剪枝排序，在 `greedy_reject.py` 将串行链表遍历重构为向量化整树并行匹配核。

### 1.2 【纯树投机专属】MegaTree V2 生命周期解耦与单次 Commit 边界
- **痛点**：原提交、拒绝采样、提案状态刷新分散在多处，存在异步调度生命周期竞争风险与多余拓扑重置开销。
- **方案**：
  - 新建 `vllm_ascend/worker/v2/spec_decode/tree/verify_state.py`（`A5TreeVerifyState` 7 接口 + 单次消费 commit 守卫），在 `model_runner.py` 统一收口 `_sample_impl() -> sample() -> commit_spec_tree()` 顺序，完整保留 A5 零拷贝 packed scratch commit（`a5_packed_pages.py` / `node_commit.py` / `state_commit.py` / `fused_compact_query.py`）；
  - `rejection_sampler.py` 新增 `*, async_scheduling: bool` 异步输出 `.clone()` 生命周期保护并移除 sampler 内部 commit；
  - `tree_scheduler.py` 明确分离 `budget` 占位与 `tree_depth` 调度深度，`tree_config.py` 通过 `normalize_tree_config` 同时兼容 `tree_spec_decode` 与 `tree_spec_config`；
  - 消除提案跨步冗余失效与 D2H 同步，实机 Profiling 证实 Host Free Gap 压至 **0.246 ms/步**（99% 设备活跃），单步 ITL 相比 Before 旧树直降 **1.2~1.3 ms**。

### 1.3 【纯树投机专属】8 卡真机初始化边界加固
- **`platform.py::_prepare_tree_capture_grid` 幂等重入修复**：`load_dspark_model` 调用 `replace(vllm_config, ...)` 二次触发 `VllmConfig.__post_init__` 时，原按树宽 `W=16` 回填的 `cudagraph_capture_sizes` 会与 core 按 `D+1=8` 重算冲突；新增 W-对齐派生字段识别与清空，保证任意次 `replace()` 幂等一致。
- **`worker.py::_execute_tree_warmup`**：对内部虚拟 warmup 请求在 `best-first` 模式下自动设 `temperature=0.0`（与原有 `logprobs=None` 对齐，保留真实推理请求的严格贪心校验）。

---

## 二、Round 2 优化：Profiling + MindIE Knowledge 驱动的深度算子融合（`1de6d5b`）

借助 `mindie-agent profiler analyze`（Ascend A5 Roofline C7）与 MindIE Knowledge 知识库，结合 Codex Ultra（`xhigh`）深度源码审计，分别在**骨干共用算子**与**纯树投机专属算子**两条战线同步推进：

### 2.1 【骨干共用算子】A5 专用逐阶段 BF16 RN `clipped_swiglu_triton`（消除 387 个细碎激活核）
- **根因诊断**：在无 `cannbot` 预编译 DSO 的容器环境下，43 层（Target 40 + DSpark 3）Shared Expert 的 `AscendSiluAndMulWithClamp` 回退为 8~9 个独立 eager 算子（`2×Slice + 2×ClipByValueV2 + Muls + Sigmoid + 2×Mul + Adds`），每步发射 **387 个细碎设备任务**，累计 3.92~4.04 ms；多流时间线实测虽有 93.2%~94.4% 与 Routed MoE 重叠，但直接暴露 0.20~0.24 ms 并造成严重的 AIV 核与 HBM 带宽争抢；同时实测原生 `torch_npu.npu_clipped_swiglu` 存在 26.94% bit mismatch（`max_abs_err=0.5`）。
- **方案**：新建 `vllm_ascend/ops/triton/activation/clipped_swiglu.py` 并接入 `A5DeviceAdaptor.clipped_swiglu`（`CBD -> A5 Triton -> Torch fallback`），采用按行分块（`BLOCK_H=256/512/1024` 消除逐元素除模）、动态 64-AIV 调度与严格逐阶段 `fp_downcast_rounding="rtne"`。
- **收益**：对**链式与树投机均直接生效**；单卡 43 项极端边界与 `NPUGraph` 重放 **`0 bit mismatch / 0 ULP`**，静态图纯 Device 耗时 **`1.90~2.56 us`（5.1×~5.9× 加速）**；结合 R3 共享量化后经同口径链式对照（`after_r3_b0_k7` vs `before_f21167f_b0_k7`）证实为骨干路径带来 **`-0.8 ~ -0.9 ms/步`** 端到端实测降延。

### 2.2 【纯树投机专属】`topk_lse_v2` 三合一深度重构（动态 64 AIV + 融合 Markov Add + 解除 `M<=32` 断崖）
- **根因诊断**：
  1. `_choose_splits_block()` 硬编码 A2/A3 的 `48` 核，在 950PR 64 AIV 上并行度不足；
  2. `MarkovScorer.score()` 先执行 `logits = logits + bias` 物化全词表 BF16 张量再入 `_split_topk_lse`，每步多写读 **31.56 MiB（B15）/ 48.8 MiB（B23）/ 66.6 MiB（B31）** HBM 并多 7 次 add launch；
  3. 原融合门槛 `M<=32` 会导致 `B23/B31` 在 `BS=2` 捕获桶（`M=40/54`）直接回退极慢的 `torch.topk` + 独立 LSE；
  4. 全 `-inf` 异常行会写出有限均匀分。
- **方案**：在 `topk_lse_v2.py`、`scoring.py`、`dflash/aclgraph.py` 协同改为动态 `get_vectorcore_num()`、新增 `bias=` 融合加载相加（保持 BF16 RN 舍入兼容 `test_tree_regressions.py`）、放宽融合上限与捕获预留至 `M<=64`、修复生产全 `-inf` 行返回 `score=-inf, id=0`。
- **收益**：8 卡实机 `_split_topk_lse` 在包含融合 31.56 MiB Markov Add 的前提下，仍从 `0.327 ms` 降至 **`0.279 ms`（-14.7%）**；`B23/B31` 在 `BS=2` 全部命中融合核。

### 2.3 【纯树投机专属】图外热路径优化（RedRSI 秒级热更新实证）与私有祖先评分调优
- **`rejection_sampler.py`**：调用 `greedy_tree_reject_triton` 时直传 `parents=tree.parents` 消除链表反推（`7.2 → 5.9 us`, **-18.1%**），并预留持久化 `num_rejected` int32 缓冲（保留 `async_scheduling` 三份输出 `.clone()` 安全性）；
- **`chain_pack.py`**：对 uniform decode 按 `(device, r, width)` 缓存静态 `(rows, owners, local)` 索引，消除每步 `torch.arange` + `torch.searchsorted`；
- **`metrics.py`**：合并 `TreeMetrics.record()` 冗余 Cast 与归约，BS=1 免归约；
- **`a5_joint_topk.py`**：扁平化 1D grid + 动态 64-AIV 调度，按 `W=16/24/32` 自适应 `4/2/2` head tiles，保持 `BH=4` FP32 归约顺序。
- **纯树与骨干叠加效果**：`B15/K8` 端到端 ITL 由 R1 的 `24.0~24.3 ms` 降至 **`23.0~23.3 ms`（再降 1.0~1.1 ms）**，其中约 `0.8~0.9 ms` 来自骨干共用算子，约 `0.2~0.3 ms` 来自上述树专属算子优化；**最终在同代码下实现 `R_step = ITL_tree / ITL_chain = 0.966× ~ 0.975×`（树反比链更快！）**。

### 2.4 【纯树投机专属】Wave 2B 大预算硬件规律洞察（`B15/W16` vs `B23/W24`）
- 8 卡 `B23/K8`（`W=24`）实测将赤兔 AL 推升至 **5.3204**（较同代码链式 `+27.6%`，OutTP **184.28 tok/s**）、128K AL 推升至 **4.5792**，但 ITL 相对 `B15` 增加 `+1.5~1.7 ms`（相对同代码链式 `R_step = 1.029× ~ 1.042×`）。
- 联合 8 卡 Profiling 与单卡 `NPUGraph` 微基准揭示核心物理机制：`QuantBatchMatmulV3`（262x）在 `W=16 → W=24` 仅增 `+0.107 ms`（确为 Memory-Bound），增延主要来自 `GroupedMatmulWeightNz`（路由行 768→1152，+1.21 ms）及多流 AIV/HBM 并发竞争（使 `DynamicMxQuant` 并发态由 `6.2 us` 拉长至 `12.7 us`，而单卡孤立仅 `2.97 us`）。因此 **`B15/K8 (W=16)` 为全场景最低 TPOT 甜点，`B23/K8 (W=24)` 为短上下文高吞吐/高 AL 甜点**。

---

## 三、Round 3 优化：【骨干共用算子】A5 原生共享 `RMSNorm + MXFP8` 多消费者回退（`d526a07`）

- **痛点**：在无预构建 CBD DSO 场景下，43 层 Attention 输入前的 `cbd.norm_input(self.input_layernorm, x, attn.wq_a, attn.wkv)` 回退返回 `(norm(x), None)`，导致 `wq_a` 与 `wkv` 各自重复做一次 `DynamicMxQuant(M, 5120)`（链式与树投机均受影响）。
- **方案**：实测确认 CANN 9.3.0.P253 原生 `torch_npu.npu_rms_norm_dynamic_mx_quant(scale_alg=0)` 仅需 `2.49 us` 且与 `npu_rms_norm -> npu_dynamic_mx_quant` 达到 **0 字节差异**；在 `vllm_ascend/ops/cannbot_dsl/__init__.py` 增加 `_native_rmsnorm_mxquant` 共享回退（仅当 `len(consumers) >= 2` 时启用，零改动受保护 Attention 3 文件）。
- **实测验证**：单卡 `M∈{7,16,24,32}` 与 `NPUGraph` 重放 0 bit mismatch；8 卡 Profiling 证实每步 `DynamicMxQuant` 由 **260 次降至 217 次**（精准消除 43 次 5120 宽度重复量化），对链式（`after_r3_b0_k7`）和树投机（`after_r3_bestfirst_b15_k8`）均 0 精度漂移生效，12 路并发（`BS=2`）全部稳健通过。

---

## 四、工程加速基础设施与后续优化方向

### 4.1 【工程提效基础设施】零 API Key「Gemini + Codex + RedRSI 热更新底座」
- 修复上游 `RedRSI-Serve` 在 FastAPI/Pydantic v2 下 `/orsi/control` 的 `HTTP 400 query.request` 缺陷（`dsv41_hotswap_entrypoint.py`），建成 `redrsi-hotswap-ctl` 控制栈；
- 8 卡实机验证 `hot-code --no-recapture` 仅 **43~70 ms** 完成全部 8 个 DP Worker 的代码热替换、`stats` 命中计数与 `commit`，将图外优化单轮迭代周期从 ~8 分钟冷重启缩短至秒级。

### 4.2 Round 4+ 后续演进方向（结合总 `BS=1/4/8/12` 与单卡 `BS=1/2/4/8` 实测新发现）
1. **【纯树投机专属 — 最高优先级】消除 `TreeMixedBatch`（Prefill + Decode）首步 5s Eager/JIT 尖刺**：总 `BS=1/4/8/12`（`MNS=2`）实测一锤定音——总 `BS ≤ 8`（每卡 `≤ 1` 请求，零混部步）时树投机在赤兔/in2048/128K 三场景全线大胜（`BS=8` 端到端 TPOT `-4.4% / -7.8% / -14.1%`，系统总吞吐 `+12.1% / +21.2% / +15.2%`），且 `ITL Max` 仅 `0.35~0.44 s`；而总 `BS = 12`（4 卡首次出现 `BS_per_dp = 2`）虽稳态纯 Decode `ITL p50` 仍占优（`R_step=1.128×~1.157×`），但三场景在同一临界点同步出现 **`4.97~5.56 s` 首步 `ITL Max` 与 `+2.2~4.3 s` `TTFT` 尖刺**（链式始终 `< 0.45 s`）。通过 Prefill/Decode 步隔离、混合步临时降级轻量路径或预热混合步核消除该尖刺，即可把总 `BS=12` 及单卡 `BS=2`（总 `BS=16`）的端到端收益立刻全线翻正。
2. **【纯树投机专属 — 高优先级】`BS` 自适应动态树预算（Adaptive Tree Budget）+ 放宽 `topk_lse_v2` 至 `M ≤ 128`**：实测 `B15/K8` 在 `DP8` 满载下 `BS=4` 为纯 Decode 盈亏拐点（`R_step ≈ 1.20×`）、`BS=8` 越过盈亏线（`R_step ≈ 1.25×` 且 `max_m = 104 > 64` 触发 `topk_lse_v2` 回退）。建议按实时并发动态收敛预算（如 `BS=1..2 → B15`、`BS=4 → B7/B10`、`BS≥8 → B0` 链式）并支持 `topk_lse_v2` `M ≤ 128`，实现全并发区间严格非劣于链式。
3. **【骨干共用算子】预构建离线 CBD DSO 包**：若在具备 `cannbot` 编译器的构建机上离线编译并挂载 `VLLM_ASCEND_CBD_CACHE_DIR`，可直接零代码改动激活已接入的 `clipped_swiglu_mxquant`（激活+量化二合一）、`kv_norm_partial_rope` 与 `rmsnorm_mxquant`（双输出省去独立 `RmsNorm`）。
4. **【纯树投机专属】同前缀反事实实验与评分校准**：开展离线同前缀归因实验，区分 K-miss / Budget-miss / Calibration-miss，探索 Markov 偏置强度 $\lambda$ 校准或接入 DSpark 现有 Confidence Head，进一步拉升 `B15/K8` 在全并发下的 `AL` 盈亏天花板。
