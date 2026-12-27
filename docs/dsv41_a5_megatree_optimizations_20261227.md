# DeepSeek-V4.1 Ascend A5 MegaTree V2 核心优化点总结（2026-12-27）

- **代码基线与交付**：`YzTongNiar/vllm-ascend@dsv41_tree_a5_main_rebase`（`f21167f` → **`d526a0788f9a611708c89ca9d6e5848fdba08744`**，配套 `vllm@c966421b` 0 核心补丁）
- **总体实测成效**（8× Ascend 950PR, DP8/TP1/EP8, `FULL_DECODE_ONLY`）：
  - **GSM8K 128K（99.02% Prefix Cache）**：ITL `25.4 → 23.1 ms`（**-9.1%**，已反超链式 `24.7 ms`），TPOT `5.8 → 5.2 ms`（**-10.3%**，较链式 `6.9 ms` **-24.6%**），OutTP `132.68 → 168.98 tok/s`（**+27.4%**）。
  - **赤兔 Chitu 4 场景**：`B15/K8` 下 ITL `25.6 → 23.3 ms`（**-9.0%**），TPOT `5.1 → 4.7 ms`（**-7.8%**，p90 `-9.7%`），OutTP `127.54 → 151.44 tok/s`（**+18.7%**）；`B23/K8` 下 AL 突破 **5.3204**，OutTP 飙至 **184.28 tok/s**（**+44.5%**），p50 TPOT 降至 **4.7 ms**。
  - **GSM8K-in2048**：ITL `25.3 → 23.0 ms`（**-9.1%**），TPOT `5.8 → 5.3 ms`（**-8.6%**，p50 `-9.5%`）；`B23/K8` 下 p50 TPOT 降至 **5.1 ms**。

---

## 一、Round 1 优化：MegaTree V2 框架收口与 Best-First 预算树搜索（`ed10d23`）

### 1.1 静态有界 Markov 转移表 + 单核 Triton `best-first` 树构建
- **痛点**：原 `legacy` 构建器在每一层先按固定宽度 `K=8` 做 Beam 截断，容易在浅层提前丢弃深层高概率路径；同时 DSpark 具有父节点条件 Markov 偏置，无法直接照搬上游共享候选表。
- **方案**：在 `vllm_ascend/worker/v2/spec_decode/tree/{scoring.py, builder.py}` 与 `vllm_ascend/ops/triton/spec_decode/tree/mega_tree.py` 引入数学上界容量 $P_d = \max\{j \le K P_{d-1} : \sum_{h=0}^{d-1} \lceil j / K^h \rceil \le B\}$（`B15/K8 -> [8,13,12,11,10,9,8]`、`B23/K8 -> [8,20,19,18,17,16,16]`），通过 `_pack_best_first_level_kernel` 与单核 `_build_tree_best_first_kernel` 在设备侧完成全局最佳优先展开，并经 800 组独立无限制 FP32 堆 Oracle 证明无截断缺陷。
- **配套减负**：在 `fused_layout.py` 提取 `_write_links` 与 `finalize_selected_tree_layout_triton` 免去重复剪枝排序，在 `greedy_reject.py` 将串行链表遍历重构为向量化整树并行匹配核。

### 1.2 MegaTree V2 生命周期解耦与单次 Commit 边界
- **痛点**：原提交、拒绝采样、提案状态刷新分散在多处，存在异步调度生命周期竞争风险与多余拓扑重置开销。
- **方案**：
  - 新建 `vllm_ascend/worker/v2/spec_decode/tree/verify_state.py`（`A5TreeVerifyState` 7 接口 + 单次消费 commit 守卫），在 `model_runner.py` 统一收口 `_sample_impl() -> sample() -> commit_spec_tree()` 顺序，完整保留 A5 零拷贝 packed scratch commit（`a5_packed_pages.py` / `node_commit.py` / `state_commit.py` / `fused_compact_query.py`）；
  - `rejection_sampler.py` 新增 `*, async_scheduling: bool` 异步输出 `.clone()` 生命周期保护并移除 sampler 内部 commit；
  - `tree_scheduler.py` 明确分离 `budget` 占位与 `tree_depth` 调度深度，`tree_config.py` 通过 `normalize_tree_config` 同时兼容 `tree_spec_decode` 与 `tree_spec_config`；
  - 消除提案跨步冗余失效与 D2H 同步，实机 Profiling 证实 Host Free Gap 压至 **0.246 ms/步**（99% 设备活跃），单步 ITL 相比 Before 旧树直降 **1.2~1.3 ms**。

### 1.3 8 卡真机初始化边界加固
- **`platform.py::_prepare_tree_capture_grid` 幂等重入修复**：`load_dspark_model` 调用 `replace(vllm_config, ...)` 二次触发 `VllmConfig.__post_init__` 时，原按树宽 `W=16` 回填的 `cudagraph_capture_sizes` 会与 core 按 `D+1=8` 重算冲突；新增 W-对齐派生字段识别与清空，保证任意次 `replace()` 幂等一致。
- **`worker.py::_execute_tree_warmup`**：对内部虚拟 warmup 请求在 `best-first` 模式下自动设 `temperature=0.0`（与原有 `logprobs=None` 对齐，保留真实推理请求的严格贪心校验）。

---

## 二、Round 2 优化：Profiling + MindIE Knowledge 驱动的深度算子融合（`1de6d5b`）

借助 `mindie-agent profiler analyze`（Ascend A5 Roofline C7）与 MindIE Knowledge 知识库，结合 Codex Ultra（`xhigh`）深度源码审计，锁定并攻克 4 大核心瓶颈：

### 2.1 A5 专用逐阶段 BF16 RN `clipped_swiglu_triton`（消除 387 个细碎激活核）
- **根因诊断**：在无 `cannbot` 预编译 DSO 的容器环境下，43 层（Target 40 + DSpark 3）Shared Expert 的 `AscendSiluAndMulWithClamp` 回退为 8~9 个独立 eager 算子（`2×Slice + 2×ClipByValueV2 + Muls + Sigmoid + 2×Mul + Adds`），每步发射 **387 个细碎设备任务**，累计 3.92~4.04 ms；多流时间线实测虽有 93.2%~94.4% 与 Routed MoE 重叠，但直接暴露 0.20~0.24 ms 并造成严重的 AIV 核与 HBM 带宽争抢；同时实测原生 `torch_npu.npu_clipped_swiglu` 存在 26.94% bit mismatch（`max_abs_err=0.5`）。
- **方案**：新建 `vllm_ascend/ops/triton/activation/clipped_swiglu.py` 并接入 `A5DeviceAdaptor.clipped_swiglu`（`CBD -> A5 Triton -> Torch fallback`），采用按行分块（`BLOCK_H=256/512/1024` 消除逐元素除模）、动态 64-AIV 调度与严格逐阶段 `fp_downcast_rounding="rtne"`。
- **收益**：单卡 43 项极端边界与 `NPUGraph` 重放 **`0 bit mismatch / 0 ULP`**，静态图纯 Device 耗时 **`1.90~2.56 us`（5.1×~5.9× 加速）**；在 8 卡多流并发中彻底消除 387 核争抢。

### 2.2 `topk_lse_v2` 三合一深度重构（动态 64 AIV + 融合 Markov Add + 解除 `M<=32` 断崖）
- **根因诊断**：
  1. `_choose_splits_block()` 硬编码 A2/A3 的 `48` 核，在 950PR 64 AIV 上并行度不足；
  2. `MarkovScorer.score()` 先执行 `logits = logits + bias` 物化全词表 BF16 张量再入 `_split_topk_lse`，每步多写读 **31.56 MiB（B15）/ 48.8 MiB（B23）/ 66.6 MiB（B31）** HBM 并多 7 次 add launch；
  3. 原融合门槛 `M<=32` 会导致 `B23/B31` 在 `BS=2` 捕获桶（`M=40/54`）直接回退极慢的 `torch.topk` + 独立 LSE；
  4. 全 `-inf` 异常行会写出有限均匀分。
- **方案**：在 `topk_lse_v2.py`、`scoring.py`、`dflash/aclgraph.py` 协同改为动态 `get_vectorcore_num()`、新增 `bias=` 融合加载相加（保持 BF16 RN 舍入兼容 `test_tree_regressions.py`）、放宽融合上限与捕获预留至 `M<=64`、修复生产全 `-inf` 行返回 `score=-inf, id=0`。
- **收益**：8 卡实机 `_split_topk_lse` 在包含融合 31.56 MiB Markov Add 的前提下，仍从 `0.327 ms` 降至 **`0.279 ms`（-14.7%）**；`B23/B31` 在 `BS=2` 全部命中融合核。

### 2.3 图外热路径优化（RedRSI 秒级热更新实证）与私有祖先评分调优
- **`rejection_sampler.py`**：调用 `greedy_tree_reject_triton` 时直传 `parents=tree.parents` 消除链表反推（`7.2 → 5.9 us`, **-18.1%**），并预留持久化 `num_rejected` int32 缓冲（保留 `async_scheduling` 三份输出 `.clone()` 安全性）；
- **`chain_pack.py`**：对 uniform decode 按 `(device, r, width)` 缓存静态 `(rows, owners, local)` 索引，消除每步 `torch.arange` + `torch.searchsorted`；
- **`metrics.py`**：合并 `TreeMetrics.record()` 冗余 Cast 与归约，BS=1 免归约；
- **`a5_joint_topk.py`**：扁平化 1D grid + 动态 64-AIV 调度，按 `W=16/24/32` 自适应 `4/2/2` head tiles，保持 `BH=4` FP32 归约顺序。
- **R2 综合效果**：`B15/K8` 同配置下实现 0 精度漂移、端到端 ITL 再直降 **1.0~1.1 ms**（`24.2~24.3 → 23.0~23.3 ms`）。

### 2.4 Wave 2B 大预算硬件规律洞察（`B15/W16` vs `B23/W24`）
- 8 卡 `B23/K8`（`W=24`）实测将赤兔 AL 推升至 **5.3204**（+6.5%，OutTP **184.28 tok/s**）、128K AL 推升至 **4.5792**，但 ITL 增加 `+1.5~1.7 ms`。
- 联合 8 卡 Profiling 与单卡 `NPUGraph` 微基准揭示核心物理机制：`QuantBatchMatmulV3`（262x）在 `W=16 → W=24` 仅增 `+0.107 ms`（确为 Memory-Bound），增延主要来自 `GroupedMatmulWeightNz`（路由行 768→1152，+1.21 ms）及多流 AIV/HBM 并发竞争（使 `DynamicMxQuant` 并发态由 `6.2 us` 拉长至 `12.7 us`，而单卡孤立仅 `2.97 us`）。因此 **`B15/K8 (W=16)` 为全场景最低 TPOT 甜点，`B23/K8 (W=24)` 为短上下文高吞吐/高 AL 甜点**。

---

## 三、Round 3 优化：A5 原生共享 `RMSNorm + MXFP8` 多消费者回退（`d526a07`）

- **痛点**：在无预构建 CBD DSO 场景下，43 层 Attention 输入前的 `cbd.norm_input(self.input_layernorm, x, attn.wq_a, attn.wkv)` 回退返回 `(norm(x), None)`，导致 `wq_a` 与 `wkv` 各自重复做一次 `DynamicMxQuant(M, 5120)`。
- **方案**：实测确认 CANN 9.3.0.P253 原生 `torch_npu.npu_rms_norm_dynamic_mx_quant(scale_alg=0)` 仅需 `2.49 us` 且与 `npu_rms_norm -> npu_dynamic_mx_quant` 达到 **0 字节差异**；在 `vllm_ascend/ops/cannbot_dsl/__init__.py` 增加 `_native_rmsnorm_mxquant` 共享回退（仅当 `len(consumers) >= 2` 时启用，零改动受保护 Attention 3 文件）。
- **实测验证**：单卡 `M∈{7,16,24,32}` 与 `NPUGraph` 重放 0 bit mismatch；8 卡 Profiling 证实每步 `DynamicMxQuant` 由 **260 次降至 217 次**（精准消除 43 次 5120 宽度重复量化），赤兔 OutTP 进一步升至 **151.44 tok/s**、TPOT p90 降至 **5.6 ms**，12 路并发（`BS=2`）全部稳健通过。

---

## 四、工程加速基础设施与后续优化方向

### 4.1 零 API Key「Gemini + Codex + RedRSI 热更新底座」
- 修复上游 `RedRSI-Serve` 在 FastAPI/Pydantic v2 下 `/orsi/control` 的 `HTTP 400 query.request` 缺陷（`dsv41_hotswap_entrypoint.py`），建成 `redrsi-hotswap-ctl` 控制栈；
- 8 卡实机验证 `hot-code --no-recapture` 仅 **43~70 ms** 完成全部 8 个 DP Worker 的代码热替换、`stats` 命中计数与 `commit`，将图外优化单轮迭代周期从 ~8 分钟冷重启缩短至秒级。

### 4.2 Round 4+ 后续演进方向
1. **预构建离线 CBD DSO 包**：若在具备 `cannbot` 编译器的构建机上离线编译并挂载 `VLLM_ASCEND_CBD_CACHE_DIR`，可直接零代码改动激活已接入的 `clipped_swiglu_mxquant`（激活+量化二合一）、`kv_norm_partial_rope` 与 `rmsnorm_mxquant`（双输出省去独立 `RmsNorm`）。
2. **同前缀反事实实验与评分校准**：开展离线同前缀归因实验，区分 K-miss / Budget-miss / Calibration-miss，探索 Markov 偏置强度 $\lambda$ 校准或接入 DSpark 现有 Confidence Head，进一步拉升 `B15/K8` 的赤兔与 128K `AL`。
3. **高并发 `BS=4 / 8` 与 `B31/K8` 扩展评测**：在确认高并发业务 SLO 后扩展 `MAX_NUM_SEQS=4/8` 捕获桶与吞吐-延迟帕累托曲线评估。
