# DeepSeek-V4.1 Ascend A5 MegaTree V2 实机测试与验证结果总览（2026-12-27）

## 1. 测试环境与版本锚点

- **实机环境**：`195.81.1.1`（容器 `dsv41_megatree_tyz`），8× `Ascend950PR_958d`（96 GB HBM / 卡，64 AIV），驱动 `26.3.0.b082`，`CANN 9.3.0.P253`，Python `3.12.13`，`torch 2.13.0` / `torch-npu 2.13.0.post1+dev20261216`，`triton-ascend 3.6.0+dev20261215`。
- **模型权重**：`/mnt/share/weights/DeepSeek-V4.1-Flash-1214`（原生 40 层全量 + 3 层 DSpark，`deepseek_v4_fp8`，`swiglu_limit=10.0`，`hidden_size=5120`，`moe_intermediate_size=2304`）。
- **部署与评测配置**：`DP8 / TP1 / EP8`，`FULL_DECODE_ONLY`，`--async-scheduling`，`--max-num-batched-tokens 4096`，`--max-num-seqs 2`，`--enable-prefix-caching`，`--engram-config '{"cpu_offload": true, "dp_shared_memory": true}'`；评测统一使用 `ais_bench -m perf --spec-decode` + `/metrics` 差分（`N=4, BS=1, max_out_len=1024, temperature=0.0, ignore_eos=True`；128K 先串行预热 8 轮 `warmup_prefix.txt` 达成 99.02% Prefix Cache 命中）。
- **代码 Commit 演进**（`https://github.com/YzTongNiar/vllm-ascend.git`，分支 `dsv41_tree_a5_main_rebase`，配套 `vllm@c966421b` 0 补丁）：
  - **Before 基线**：`f21167fdfe85dc64f202255f3e842f62af032ffa`（`f21167f`）
  - **R1（MegaTree V2 + Best-First 合入）**：`ed10d23`
  - **R2（ClippedSwiGLU Triton + 融合 Markov TopK-LSE 64-AIV + 图外热路径 + `M<=64`）**：`1de6d5b`
  - **R3（A5 原生共享 `RMSNorm + MXFP8` 多消费者回退，当前 HEAD）**：**`d526a0788f9a611708c89ca9d6e5848fdba08744`**（`d526a07`）

---

## 2. 8 卡端到端三场景实测对比（0 failures）

### 2.1 GSM8K 128K（`N=4`, `BS=1`, `PC_hit=99.02%`, `519168 / 524288`）

| 版本 / 配置 | Mean AL | 逐层接受率（pos 0..6） | ITL avg / p50 / p90 (ms) | TPOT avg / p50 / p90 (ms) | E2EL / TTFT avg (ms) | OutTP (tok/s) | 相对 Before 旧树 TPOT | 相对链式 `b0_k7` TPOT |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Before `b0_k7`（链式） | 3.6303 | — | 24.7 / 24.9 / 25.4 | 6.9 / 6.7 / 7.4 | — | 132.55 | — | — |
| Before `b15_k8`（旧 Beam 树） | 4.4411 | `{0:0.8973, 1:0.7427, 2:0.5827, 3:0.4443, 4:0.3405, 5:0.2530, 6:0.1805}` | 25.4 / 25.6 / 26.3 | 5.8 / 5.7 / 6.1 | — | 132.68 | — | -15.9% |
| R1 `best-first B15/K8` | 4.4592 | `{0:0.9021, 1:0.7334, 2:0.5898, 3:0.4614, 4:0.3406, 5:0.2448, 6:0.1872}` | 24.2 / 24.4 / 25.1 | 5.5 / 5.5 / 6.0 | 6344.3 / 744.4 | 162.60 | -5.2% | -20.3% |
| R2 `best-first B15/K8` | 4.4592 | 同 R1（逐位一致，`drafts=919, accepted=3179`） | **23.1 / 23.3 / 24.1** | **5.2 / 5.3 / 5.8** | **6096.5** / 736.7 | **169.15** | **-10.3%** | **-24.6%** |
| R2 `best-first B23/K8` (`W=24`) | **4.5792** | `{0:0.9040, 1:0.7980, 2:0.6362, 3:0.4654, 4:0.3426, 5:0.2556, 6:0.1775}` | 24.8 / 25.0 / 25.8 | 5.5 / 5.5 / 5.9 | 6381.3 / 786.8 | 161.11 | -5.2% | -20.3% |
| **R3 `best-first B15/K8`（最终）** | **4.4592** | 同 R1（逐位一致，`drafts=919, accepted=3179`） | **23.1 / 23.3 / 24.0** | **5.2 / 5.3 / 5.8** | 6104.8 / 744.2 | **168.98** | **-10.3%** | **-24.6%** |

### 2.2 赤兔 Chitu 4 场景（`N=4`, `BS=1`, `PC_hit=0%`）

| 版本 / 配置 | Mean AL | 逐层接受率（pos 0..6） | ITL avg / p50 / p90 (ms) | TPOT avg / p50 / p90 (ms) | E2EL / TTFT avg (ms) | OutTP (tok/s) | 相对 Before 旧树 TPOT | 相对链式 `b0_k7` TPOT |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Before `b0_k7`（链式） | 4.1687 | — | 24.7 / 24.9 / — | 6.0 / 6.0 / 7.5 | — | 114.85 | — | — |
| Before `b15_k8`（旧 Beam 树） | 5.0493 | `{0:0.9397, 1:0.8264, 2:0.7118, 3:0.5764, 4:0.4766, 5:0.3325, 6:0.1860}` | 25.6 / 25.8 / — | 5.1 / 5.2 / 6.2 | — | 127.54 | — | -15.0% |
| R1 `best-first B15/K8` | 4.9951 | `{0:0.9380, 1:0.8151, 2:0.7019, 3:0.5730, 4:0.4647, 5:0.3175, 6:0.1849}` | 24.3 / 24.5 / 25.5 | 4.9 / 5.0 / 5.9 | 7753.7 / 2706.6 | 146.23 | -3.9% | -18.3% |
| R2 `best-first B15/K8` | 4.9951 | 同 R1（逐位一致，`drafts=822, accepted=3284`） | 23.3 / 23.5 / 24.5 | 4.7 / 4.8 / 5.7 | 7564.5 / 2725.9 | 150.86 | -7.8% | -21.7% |
| R2 `best-first B23/K8` (`W=24`) | **5.3204** | `{0:0.9533, 1:0.8560, 2:0.7523, 3:0.6239, 4:0.5266, 5:0.3735, 6:0.2348}` | 24.9 / 25.1 / 26.3 | **4.7 / 4.7 / 5.6** | **5714.9 / 859.4** | **184.28** | **-7.8% (p50 -9.6%)** | **-21.7%** |
| **R3 `best-first B15/K8`（最终）** | **4.9951** | 同 R1（逐位一致，`drafts=822, accepted=3284`） | **23.3 / 23.4 / 24.5** | **4.7 / 4.8 / 5.6** | 7525.5 / 2693.6 | **151.44** | **-7.8% (p90 -9.7%)** | **-21.7%** |

### 2.3 GSM8K-in2048（`N=4`, `BS=1`, `PC_hit=0%`）

| 版本 / 配置 | Mean AL | 逐层接受率（pos 0..6） | ITL avg / p50 / p90 (ms) | TPOT avg / p50 / p90 (ms) | E2EL / TTFT avg (ms) | OutTP (tok/s) | 相对 Before 旧树 TPOT |
|---|---:|---|---:|---:|---:|---:|---:|
| Before `b0_k7`（链式） | 3.9614 | — | 24.7 / 24.9 / — | 6.3 / 6.4 / 7.5 | — | 42.07 | — |
| Before `b15_k8`（旧 Beam 树） | 4.3742 | `{0:0.7100, 1:0.6311, 2:0.5554, 3:0.4893, 4:0.4275, 5:0.3465, 6:0.2143}` | 25.3 / 25.5 / — | 5.8 / 6.3 / 6.9 | — | 43.68 | — |
| R1 `best-first B15/K8` | 4.4118 | `{0:0.7978, 1:0.6806, 2:0.5731, 3:0.4634, 4:0.3849, 5:0.3108, 6:0.2011}` | 24.0 / 24.2 / 24.9 | 5.5 / 5.9 / 6.4 | 22765.5 / 17135.4 | 45.15 | -5.2% |
| R2 `best-first B15/K8` | 4.4118 | 同 R1（逐位一致，`drafts=930, accepted=3173`） | 23.0 / 23.2 / 23.9 | 5.3 / 5.7 / 6.2 | 22443.6 / 17050.5 | 45.76 | -8.6% |
| R2 `best-first B23/K8` (`W=24`) | **4.5759** | `{0:0.8616, 1:0.7377, 2:0.6172, 3:0.4888, 4:0.3806, 5:0.2746, 6:0.2154}` | 24.5 / 24.7 / 25.5 | 5.4 / **5.1** / 6.6 | 22626.0 / 17083.2 | 45.35 | p50 **-19.0%** |
| **R3 `best-first B15/K8`（最终）** | **4.4118** | 同 R1（逐位一致，`drafts=930, accepted=3173`） | **23.0 / 23.2 / 23.9** | **5.3 / 5.7 / 6.2** | **22347.8 / 16955.9** | **45.94** | **-8.6% (p50 -9.5%)** |

> **精度一致性结论**：R1 → R2 → R3 在 `B15/K8` 下三场景的 `drafts`、`accepted`、`mean_AL` 及逐层接受率精确一致到小数点后第 4 位（零精度漂移）。

---

## 3. 8 卡 Profiling 与单卡 `NPUGraph` 微基准实测对比

### 3.1 8 卡稳态单步 Profiling 内核演进（活跃 DP Rank，Chitu Decode）

| 指标 / 关键内核 | R1 `B15` (`W=16`) | R2 `B23` (`W=24`) | **R3 `B15` (`W=16`)** | 演进说明 |
|---|---:|---:|---:|---|
| 稳态单步 Wall（含 Profiling 开销） | 25.269 ms | 26.316 ms | **24.735 ms** | 无 Profiling 实测 ITL：`24.3 -> 23.3 ms` |
| Device Active / Host Free Gap | 25.023 / 0.246 ms | 26.090 / 0.227 ms | **24.511 / 0.224 ms** | 99.1% 设备活跃，0 个 >50 us Host 空泡 |
| 43 层 `ClipByValueV2` + `Slice` + 拆散激活 | 3.923 ms (387x) | 0.021 ms (归零) | **0.021 ms (归零)** | 全部收口为 43 次单核 `_clipped_swiglu_kernel` |
| `_clipped_swiglu_kernel` (43x) | — | 1.626 ms (多流争抢态) | **1.439 ms** (单卡图仅 0.091 ms) | 释放多流 AIV/HBM 带宽竞争 |
| `_split_topk_lse` (7x/步) | 0.327 ms (未融合 add) | 0.422 ms (99 行含融合 add) | **0.279 ms** (64 行含融合 add) | 含 31.56 MiB Markov Add 仍反降 **-14.7%** |
| `_merge_topk_lse` (7x/步) | 0.043 ms | 0.043 ms | **0.045 ms** | 稳定 |
| `_build_tree_best_first_kernel` (1x) | 23.1 us | 30.7 us | **22.4 us** | 单核完成整树构建 |
| `greedy_tree_reject_kernel` (1x) | 7.2 us | 6.2 us | **5.9 us** | 直传 `parents` 消除反推（**-18.1%**） |
| `DynamicMxQuant` 次数 | 260x | 260x | **217x** | R3 精准消除 43 次 5120 宽度重复量化 |
| `aclnnRmsNormDynamicMxQuant` (43x) | — | — | **0.160 ms** (`3.7 us/次`) | 0 字节误差共享量化 |
| `QuantBatchMatmulV3` (262x) | 6.192 ms | 6.299 ms | **6.222 ms** | `W=16 -> W=24` 仅 +0.107 ms（Memory-Bound） |
| `GroupedMatmulWeightNz` (86x) | 3.107 ms | 4.315 ms | 3.738 ms | `W=24` 路由行 768→1152 是扩预算主要增延来源 |

### 3.2 单卡 NPU 0 `NPUGraph` 纯设备微基准（64 AIV）

- **`clipped_swiglu_triton` vs Eager vs 原生 `npu_clipped_swiglu`（`H=2304, limit=10.0, alpha=1.0, beta=0.0, BF16`）**：
  - `M= 7`：Eager `10.16 us` → Triton **`1.90 us`（5.35×）** vs 原生 `2.77 us`
  - `M=16`：Eager `12.54 us` → Triton **`2.14 us`（5.87×）** vs 原生 `2.82 us`
  - `M=24`：Eager `12.12 us` → Triton **`2.34 us`（5.18×）** vs 原生 `2.52 us`
  - `M=32`：Eager `13.05 us` → Triton **`2.56 us`（5.09×）** vs 原生 `2.92 us`
  - 精度对比：Triton **`0 bit mismatch / 0 ULP`**；原生 `torch_npu.npu_clipped_swiglu` 实测存在 `26.94%` bit mismatch / `max_abs_err=0.5`。
- **`npu_rms_norm_dynamic_mx_quant`（`M=16, H=5120, BF16 -> E4M3 + E8M0, scale_alg=0`）**：
  - 独立 `npu_rms_norm` `3.40 us` + 独立 `npu_dynamic_mx_quant` `3.18 us` = `6.58 us` vs 融合 **`2.49 us`**，且 `0/81920` FP8 byte mismatch、`0/2560` scale byte mismatch。
- **`DynamicMxQuant(M, 5120)` 静态图平直度**：`M=8/16/20/24/32` 单核均在 `2.46 / 3.09 / 2.83 / 2.97 / 3.14 us`，证实 8 卡 `W=24` 下 `DynamicMxQuant` 涨至 `12.7 us` 源于多流 AIV/HBM 并发竞争。

---

## 4. 门禁、并发回归与 RedRSI 热更新实机验证清单

| 验证门禁 | 执行范围 | 实测结果 |
|---|---|---|
| **Gate A Attention 零分叉终检** | `python3 tools/audit_tree_attention_parity.py --base f21167f` | **`PASS`**（3 个受保护文件 0 diff，33 项废弃设置通过） |
| **CPU 框架单测（6 套）** | `test_tree_{scheduler,request_state,verify_state,rejection_sampler,capture_contract,v2_contract}.py` | **`41 passed`**（0 failed） |
| **CBD 封装契约单测** | `tests/dsv41/test_stage2_cbd_wrappers.py` | **`50 passed`**（0 failed） |
| **单卡 NPU Triton 全量（6 套）** | `test_clipped_swiglu_a5.py` (43) + `test_topk_lse_r2_fused.py` (19) + 原 4 套含 `B31/K8`、`B23/K12` Oracle (175) | **`237 passed`**（0 failed，含非默认流 `NPUGraph` 重放） |
| **A5 隔离冒烟（2 套）** | `smoke3_swa_csa_c2_isolation.py`、`smoke4_engram_tree_hash_rollback.py` | **`PASS`** |
| **R3 共享量化单卡逐位验通** | `cbd.norm_input` 在 `M∈{7,16,24,32}` + `NPUGraph` 重放 | **`0/0 bit mismatch`**（`y`, `q_fp8`, `scale_e8m0` 精确匹配） |
| **RedRSI 8 卡零重启热更新闭环** | `redrsi-hotswap-ctl hot-code --no-recapture`（`rejection_sampler` / `chain_pack` / `metrics`） | 8/8 DP Worker **`43~70 ms`** 完成重绑定，4 条冒烟通过、`stats` 计数真实命中并 `commit` |
| **8 卡 `BS=2` 并发稳健性回归** | R3 常驻服务同时打入 12 路并发请求（命中 DP8 下 `BS=2` 静态图桶） | **`12/12 ALL OK`**（10.50s，零错误、零越界） |
