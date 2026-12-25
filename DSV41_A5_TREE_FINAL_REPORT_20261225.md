# DeepSeek-V4.1 Ascend A5 树投机主线 Rebase 与 RedRSI + CANNBot-DSL 性能优化最终报告（2026-12-25）

> **当前唯一最新版本**：本文档整合并取代早期 `2026-12-22` / `2026-12-23` 交接文档、旧版 `a1d7bcd` 性能基线与旧版 Rebase 计划，完整记录 **Stage 1（Clean-Room Rebase 到 `vllm-ascend` `upstream/main` + 主线算子全对齐）** 与 **Stage 2（RedRSI-Serve 常驻热更新 + CANNBot-DSL / Triton 粗粒度算子融合 RSI）** 的最终交付代码、实机验证数据、链式投机对照收益与复现指南。

---

## 一、代码仓库与精确版本锚点

| 仓库 | 分支 / Ref | 精确 Commit SHA | 角色与状态 |
| --- | --- | --- | --- |
| `YzTongNiar/vllm-ascend` | **`dsv41_tree_a5_main_rebase`** *(最新主力)* | **`f21167fdfe85dc64f202255f3e842f62af032ffa`** (`f21167fd`) | **已推送、工作区干净（`DIRTY=0`）**：基于 `upstream/main@32990265` 的 21 个 Clean-Room 提交（`94 files, +10,168 / -56`） |
| `vllm-project/vllm-ascend` (`upstream`) | `upstream/main` | `32990265abad8ff8369dfdc4b2813da9e36d76a1` (`32990265`) | Rebase 目标基线 |
| `vllm-project/vllm` | pin tarball | `c966421b26cc6fbb0bbaffdd97eaf24235f0a099` (`c966421b`) | **`vllm` 核心 0 补丁**（历史 `vllm_a5_idle_dp_zero_attn.patch` 已彻底退役） |
| `YzTongNiar/vllm-ascend` | `dsv41_tree_a5` *(历史只读)* | `a1d7bcda8d64840c532c667e82e3562ae5755f14` (`a1d7bcd`) | 永久只读历史锚点，未修改、未强推 |
| `RedRSI-Serve`（本地） | `a5-tree-hotswap` | `882c00f`（基于 `redai-studio/RedRSI-Serve@3fe886c`） | A5 V2 Tree ACLGraph & CANNBot-DSL 热更新 7 处加固（本地分支，未推送上游） |
| `YzTongNiar/dsv4.1-tree` | `main` | 本次提交 | 仅保留最新版最终报告、仓库索引与 A3 满血 `AL` 原始基线 |

### 验证硬件与软件环境（`141.61.41.212` / 容器 `dsv41_tree_tyz`）
- **硬件拓扑**：7× `Ascend950PR`（`Ascend950PR_958d`，32 Cube / 64 Vector / 7 AICPU，96 GB HBM）；4 卡健康服务拓扑严格绑定 **`ASCEND_RT_VISIBLE_DEVICES=0,1,3,5`**（`TP=1 / DP=4 / EP=4`；NPU 2 存在 `aivec` 故障、NPU 4 无 UB HCCL 链路），**`NPU 6`** 用于离线单卡编译、精度验收与微基准测试。
- **基础软件栈**：`CANN 9.3.0.P031`、驱动 `26.3.0.b081`、Python `3.12.13`、`cannbot_dsl 0.8.2`、`triton-ascend 3.6.0`。
- **隔离暂存主线算子包**（`worktrees/a5_ops_stage` + `worktrees/cann_ops_stage/py_stage`，零污染全局 `site-packages`）：
  - `flash_mla_ascend 0.1.0`、`deep_gemm 0.1.6`、`deep_gemm_pod 0.1.6`、`deep_ep 1.1.0`、`deep_select 1.0.0`、`tile_kernels 2.2.0`、`meteorjson 3.13.0`；
  - `cann_ops_transformer` `20261222` wheel（解锁主线 `cann_ops_transformer.ops.quant_lightning_indexer` `quant_mode=5`，复用容器已有 `libopapi_transformer.so`，无需重装 CANN）；
  - 本 worktree 现编 `_C_ascend`（`SOC_VERSION=ascend950pr_958d`, `COMPILE_CUSTOM_KERNELS=1`，导出 `kv_compress_epilog_v2` / `mega_post_sfa_gate` / `indexer_compress_epilog_v2` / `npu_sparse_flash_mla` / `npu_hc_pre_v2` / `npu_hc_post`）。
- **评测模型**：`DeepSeek-V4.1-Flash-1017-L28`（28 层截断权重），`num_speculative_tokens=7`，`FULL_DECODE_ONLY`，`b15_k8`（`budget=15, topk=8`）。

> **口径声明**：
> - **L28 4 卡实测（Measured）**：全部 `TPOT`、`wall`、`est_step_ms`、DP0 设备耗时与算子 launch 数均来自 `141.61.41.212` 4 卡（`0,1,3,5`）同套 5 轮脚本实测中位数。
> - **满血权重折算（A3 Projected）**：因 L28 截断权重无法体现真实语言模型的树投机接收长度优势（实测 `L28 AL ≈ 1.04–1.18`），满血 TPOT 折算按 `A3_TPOT = L28_est_step_ms / A3_AL` 计算，其中 `A3_AL` 严格引自 [docs/dsv41_a3_tree_acceptance_length.md](./docs/dsv41_a3_tree_acceptance_length.md)（`BS=1` 实测满血 `AL`：古文 `4.628 -> 5.664 (+22.4%)`、GSM8K `4.678 -> 5.678 (+21.4%)`、长诗 `3.353 -> 4.286 (+27.8%)`），不等同于满血 40L 8 卡实机实测。

---

## 二、核心结论：当前最优树投机（`f21167fd`）相对链式投机（`b0`）收益

我们在同一台 `141.61.41.212`（`0,1,3,5` DP4/EP4，L28，`FULL_DECODE_ONLY`）上使用完全一致的 5 轮 `BS=1/4/8` 压测脚本，完成了**两套严格口径的链式投机对照**：
1. **同代码基线严格对照（Pure Tree vs Chain）**：`f21167fd` 仅切换 `TREE_ENABLED=true (b15_k8)` vs `TREE_ENABLED=false (b0)`，两者共享相同的 `3× Multistream` 重叠与 Stage 2 CANNBot-DSL 融合算子；
2. **相对上游主线原生链式端到端总收益（Total Gain vs Upstream Stock Chain `#33 b0`）**：`f21167fd` Tree `b15_k8` 对比 `upstream/main@32990265` 原生链式 `b0`。

### 2.1 同代码基线严格对照：`f21167fd` Tree (`b15_k8`, `W=16`) vs Chain (`b0`, `W=8`)

| 并发 (BS) | Chain `b0` (`f21167fd` 融合版) `est_step` / TPOT / wall | Tree `b15_k8` (`f21167fd` Gate 4) `est_step` / TPOT / wall | 单步开销比 **`R_step = step_tree / step_chain`** | A3 满血折算 TPOT 收益 *(古文 `AL +22.4%`)* | A3 满血折算 TPOT 收益 *(GSM8K `AL +21.4%`)* |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **BS=1** | `19.91 ms/step` (`18.20 ms`, `2455.0 ms`) | **`20.68 ms/step`** (`19.55 ms` 默认 / **`18.06 ms`** 严格 0-ULP / `17.49 ms` S2) | **`1.0387×` (`+3.87%`)** *(历史 `a1d7bcd` 为 `1.156×`)* | **`-15.13%` TPOT** (`4.302 -> 3.651 ms`, **`+17.8%` 加速**) | **`-14.43%` TPOT** (`4.256 -> 3.642 ms`, **`+16.9%` 加速**) |
| **BS=4** | `24.73 ms/step` (`23.71 ms`, `3278.3 ms`) | **`28.27 ms/step`** (`25.68 ms` 默认 / **`25.04 ms`** 严格 0-ULP, `3616.5 ms`) | **`1.1431×` (`+14.31%`)** *(远低于 `+21.4%~+22.4%` 盈亏线)* | **`-6.60%` TPOT** (`5.344 -> 4.991 ms`, **`+7.1%` 加速**) | **`-5.82%` TPOT** (`5.286 -> 4.979 ms`, **`+6.2%` 加速**) |
| **BS=8** | `29.40 ms/step` (`27.97 ms`, `3968.3 ms`) | **`35.36 ms/step`** *(S3 `34.40 ms`)* (`31.63 ms`, `4491.9 ms`) | **`1.2027×`** *(S3 **`1.1701×`**)* *(低于 `+21.4%~+22.4%` 盈亏线)* | **`-1.73%` ~ `-4.39%` TPOT** | **`-0.91%` ~ `-3.60%` TPOT** |

> **关键发现**：
> - 在 `BS=1` 长诗默写场景（`AL 3.353 -> 4.286, +27.8%`），同代码满血折算 TPOT 收益高达 **`-18.74%`（`+23.1%` 吞吐加速）**。
> - **为什么 Stage 2 融合对树投机的收益远大于对链式投机的收益？** 实测 Chain `b0` 开/关 CANNBot-DSL 融合单步仅差 `0.04–0.17 ms`（`19.91 vs 19.87`、`24.73 vs 24.90`、`29.40 vs 29.50 ms`），原因是链式 `W=8` 向量负载较轻、已被 MoE 重叠隐藏；而树投机 `W=16` token 数翻倍导致 `ClippedSwiGLU` 在多流重叠下膨胀至 `12.53%`（`3.84 ms/step`）并引发 64 核 AIV 争用。Stage 2 的 `min(T,8)/min(T,16)` 动态网格 CANNBot-DSL 融合精准打掉树侧向量瓶颈，**将 `BS=1` 的 `R_step` 从历史 `a1d7bcd` 的 `1.156×` 极限压低至 `1.0387×`（`2×` 验证宽度仅付出 `3.87%` 单步代价）！**

### 2.2 相对上游主线原生链式基线（`upstream/main@32990265`, `#33 b0`）端到端总收益

| 并发 (BS) | 主线原生链式 `#33 b0`（L28 实测） | 当前最优树投机 `f21167fd`（L28 实测） | L28 实测直接收益（未计满血 `AL` 红利） | 叠加 A3 满血 `AL` 折算总收益（古文） |
| :---: | --- | --- | --- | --- |
| **BS=1** | TPOT `20.14 ms`（`AL=1.104`, `est_step=22.23 ms`） | `est_step` **`20.68 ms`**；严格 0-ULP TPOT **`18.06 ms`**；默认 `19.55 ms`（S2 `17.49 ms`） | 单步 **`-7.0%`**（`R_step=0.930×`，单步已反超主线链式！）；0-ULP TPOT **`-10.3%`** | **`-24.0%` TPOT（`+31.6%` 加速）** |
| **BS=4** | TPOT `31.64 ms`（`wall=5035.3 ms`） | 默认 **`25.68 ms`**（`wall=3616.5 ms`）；严格 0-ULP **`25.04 ms`** | TPOT **`-18.8%` ~ `-20.9%`**；wall **`-28.2%`** | — |
| **BS=8** | *(未单测原生 `#33 b0`；对比 Stage 1 Rebase `7e3dd322` 基线 `41.88 ms / 6418.9 ms`)* | 默认 **`31.63 ms`**（`wall=4491.9 ms`, `est_step=35.36 ms`） | 相对 Stage 1 Rebase：TPOT **`-24.5%`**、wall **`-30.0%`** | — |

---

## 三、Stage 1 + Stage 2 全阶段演进与算子融合明细

### 3.1 端到端演进总表（4 卡 `0,1,3,5` DP4/EP4，L28，`FULL_DECODE_ONLY`）

| 里程碑 | Commit | BS=1 TPOT（`est_step`） | BS=4 TPOT（wall） | BS=8 TPOT（wall） | DP0 总设备耗时 | DP0 总 Launch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stage 1 Rebase 无重叠基线 | `7e3dd322` | `20.31 ms` (`23.03`) | `28.04 ms` (`3897 ms`) | `41.88 ms` (`6419 ms`) | `2,220.6 ms` | `116,028` |
| Stage 2 Pre-Step（3× Multistream 重叠） | `7e3dd322` | `19.01 ms` (`21.92`) | `26.95 ms` (`3751 ms`) | `40.52 ms` (`6175 ms`) | `2,155.9 ms` | `115,943` |
| Stage 2 S1（`ClippedSwiGLU-BF16 [64]`） | `5272e4c9` | `18.29 ms` (`21.09`) | `26.70 ms` (`3674 ms`) | `32.54 ms` (`4563 ms`) | `~2,220 ms` | `102,917` |
| Stage 2 S2.2（6/6 S1 `[<=8/16]`） | `8056a9dd` | `17.49 ms` (`20.76`) | `24.95 ms` (`3570 ms`) | `30.95 ms` (`4495 ms`) | `1,979.3 ms` | `92,512` |
| **Gate 4 严格 0-ULP 无损模式**（`RMSNORM_MXQUANT=0`） | **`f21167fd`** | **`18.06 ms`** (`prose 1195/1195` 逐字一致) | **`25.04 ms`** | — | — | — |
| **Gate 4 默认全开冷重启**（5/5 融合全命中） | **`f21167fd`** | `19.55 ms` (**`20.68`** 新低) | **`25.68 ms`** (`3617 ms`) | **`31.63 ms`** (`4492 ms`) | **`1,913.1 ms` (`-13.85%`)** | **`93,057` (`-19.8%`)** |

### 3.2 Stage 2 全部融合算子微基准与硅上命中验证（`NPU 6` `CBD_RC=0` & `W2_RC=0`）

| 融合算子 | 文件路径 | 默认开关 | NPU 6 `NPUGraph` 实测加速 | 精度门控 | DP0 实机命中 |
| --- | --- | :---: | --- | --- | --- |
| `clipped_swiglu_bf16` (`H=2304, <=8`) | `ops/cannbot_dsl/clipped_swiglu_mxquant.py` | ON | `T=16`: **`8.76×`** (`1.82 vs 15.90 us`) | `0/0/0` 逐比特一致 | `aclnnClamp -97%` |
| `clipped_swiglu_mxquant` (`H=2304, <=8`) | `ops/cannbot_dsl/clipped_swiglu_mxquant.py` | ON | `T=16`: **`9.05×`** (`2.33 vs 21.06 us`) | `0/0/0` 逐比特一致 | `1,888` calls（`blk=8`） |
| `rmsnorm_mxquant` (`H=5120/1280/1536/512, <=16`) | `ops/cannbot_dsl/rmsnorm_mxquant.py` | ON | `T=16`: **`3.13× / 3.95× / 3.97× / 3.62×`** | `scale=0, fp8_no_tie=0, max_ulp<=1` | `5,664` calls（`3.01 us`）；`DynamicMxQuant -68.3%` |
| `kv_norm_partial_rope` (`H=512, <=16`) | `ops/cannbot_dsl/kv_norm_partial_rope.py` | ON | `T=16`: **`3.92×`** (`1.17 vs 4.58 us`)；`T=64`: **`3.60×`** | `0` 比特差异 | `1,888` calls（`2.48 us`） |
| Split-V `TopK(8) + Online LSE` (`M<=32`) | `ops/triton/spec_decode/tree/topk_lse_v2.py` | ON | `M=1/2`: **`2.29×`**；`M=8`: **`1.57×`**；`M=32`: **`1.03×`** | 低 ID 稳定平局 + NaN 捕获安全 | `420` calls；`TopkV2=0, Legacy_lse=0` |
| 4-Way `(n,4)` Head-Tiled Private Score | `ops/triton/spec_decode/tree/a5_joint_topk.py` | ON | 32h **`2.26×`**；64h **`2.78×`** | `0` 比特差异 | `305` calls（`blk=64`, `38.86 -> 17.79 us, -54.2%`） |
| `hc_post_collapse_rmsnorm_mxquant` (`H=5120, <=64`) | `ops/cannbot_dsl/hc_post_collapse_rmsnorm_mxquant.py` | OFF (opt-in) | `T=64 masked`: **`1.20×`** vs `HC+S1`（`1.34×` vs stock）；`T=16`: `0.85×` | `reg.vmadd` 修正后 `0` 残差差异 | 实机热切验证保持 opt-in OFF 最优 |

### 3.3 关键技术坑与工程治理结论
1. **Attention 后端零分叉**：`tools/audit_tree_attention_parity.py --base 32990265` 全程 PASS，0 diff on `mixed_quant_attention.py`/`packaged_attention.py`/`input_projections.py`，硅上 `NON_NATIVE_ATTN=[]`。
2. **`DeepGEMM MegaMoE` 在同驻 4 卡 BS=1/4 下劣化**：同驻 PD 模式下不开启 `low_latency` 且缺少 `x_active_mask`（空闲 DP rank 执行 4× dummy MoE），且 `mega_mhc` 引入 BF16 舍入偏移；因此同驻 4 卡主力采用 **Main MC2 + 3× Multistream 重叠 + CANNBot-DSL 融合**（代码保留 MegaStack 兼容以备分离式/大 BS 使用）。
3. **CANNBot-DSL 0.8.2 五大实机经验**：(a) `vcast(..., float8_e4m3fn, saturate=True)` 需先显式 clamp 至 `[-448.0, 448.0]` 否则溢出为 `0x7f` NaN；(b) `reg.vmadd(lhs, rhs, addend)` 会原地覆盖 `lhs`，必须把死临时变量放首位；(c) 传给 `dsl.load()` 的 `nn.Parameter` 必须通过 `as_subclass(torch.Tensor)` 零拷贝解包，否则触发 `ABI101_RUNTIME_ARGUMENT_REJECTED`；(d) 严禁原地覆写已 `dlopen` 的 `.so`，所有产物采用不可变 `<op>_<sha8>.so`；(e) `ProviderCallable` eager Python 派发约 `~130 us`，默认仅在图捕获态启用并在捕获前通过 `preload_all()` 预热加载。

---

## 四、RedRSI-Serve 7 处 A5 Tree 热更新加固收益评估（本地分支 `a5-tree-hotswap@882c00f`）

**明确结论：收益极高（已提交至本地分支 `a5-tree-hotswap`）**。

- **单轮迭代耗时加速 `~55–100×`**：4 卡常驻拉起需 `305–315s`，热更新（`hot-code` / `set-env` + 4-rank Tree ACLGraph 重捕获）实测仅需 **`2.8s–5.8s`**（0s 权重重载），使 Stage 2 全程多轮 CANNBot-DSL 与 Triton 消融得以在分钟级闭环。
- **7 处改动清单与具体价值**：
  1. `vllm_worker_extension.py`：支持 `TreeFullGraphManager` / `DFlashAclGraphManager` 4-rank 图重捕获、Triton `.cache`/`.device_caches` 与 `vllm_ascend.ops.cannbot_dsl.loader` 句柄清理，并**修复了热替换类方法时零参 `super()` `__class__` 闭包单元未重绑导致的 `TypeError`**；
  2. `vllm_entrypoint.py`：修复上游 `from __future__ import annotations` 导致 `/orsi/control` 返回 FastAPI HTTP 400 的阻断 bug；
  3. `engine_taxonomy.py`：将 `spec_decode/tree/` 归类为 `hot_graph` 避免误触发冷重启；
  4. `operator_probe.py`：将 `cannbot_dsl` / `ops` 加入算子探针白名单；
  5. `runtime/hotswap.py`：将多卡图重捕获 RPC 超时放宽至 `300s`；
  6. `runtime/evaluation.py`：支持 `REDRSI_STRICT_LOSSLESS=1` 严格无损门控；
  7. `tests/test_a5_tree_hotswap_hardening.py`：6 项单元测试在 A5 容器内 `6/6 PASS`。

---

## 五、复现与启动指南（`YzTongNiar/vllm-ascend@dsv41_tree_a5_main_rebase`, `f21167fd`）

### 5.1 离线构建并验收全部 CANNBot-DSL + Triton 算子（空闲 `NPU 6`）
```bash
export ASCEND_RT_VISIBLE_DEVICES=6
export SOC_VERSION=ascend950pr_958d
export REDRSI_STRICT_LOSSLESS=1
export VLLM_ASCEND_CBD_CACHE_DIR=/mnt/share/t00886357/dsv4.1_tree/redrsi_hotswap/cache/cbd_dso

# 1. Attention 零分叉与废弃环境变量静态守卫
python3 tools/audit_tree_attention_parity.py --base 32990265abad8ff8369dfdc4b2813da9e36d76a1

# 2. 构建并验证 Wave S1（6/6 DSO + nn.Parameter NPUGraph）与 Wave S2/S3（#3a-1/#3a-2/#3b/#3c）
python3 tests/dsv41/a5_smokes/build_verify_stage2_cbd.py \
  --config /mnt/share/t00886357/dsv4.1_tree/weights/DeepSeek-V4.1-Flash-1017-L28/config.json --iters 200
python3 tests/dsv41/a5_smokes/build_verify_stage2_w2.py \
  --config /mnt/share/t00886357/dsv4.1_tree/weights/DeepSeek-V4.1-Flash-1017-L28/config.json --iters 200
```

### 5.2 启动 4 卡常驻热更新服务（`0,1,3,5` DP4/EP4，纯默认最优配置）
```bash
# 树投机最优默认模式（5/5 融合默认开启：ClippedSwiGLU+MxQuant, RmsNorm+MxQuant, KV-Norm+RoPE, Split-V TopK+LSE, Head-Tiled Private Score）
docker exec -d dsv41_tree_tyz bash -c \
  'exec bash /mnt/share/t00886357/dsv4.1_tree/redrsi_hotswap/start_dsv41_rebase_hotswap.sh > /mnt/share/t00886357/dsv4.1_tree/redrsi_hotswap/logs/resident_gate4_tree_live.log 2>&1'

# 如需严格 0-ULP 逐字一致模式（关闭 RmsNorm+MxQuant 的 <=1 ULP FP32 归约边界，保留其余 4 项 0-bit 融合），支持 5s 零重启热切换：
python3 /mnt/share/t00886357/dsv4.1_tree/redrsi_hotswap/hotswap_ctl.py set-env VLLM_ASCEND_CBD_RMSNORM_MXQUANT=0

# 如需切换同基线链式投机对照（TREE_ENABLED=false）：
TREE_ENABLED=false BUDGET=0 TOPK=1 bash /mnt/share/t00886357/dsv4.1_tree/redrsi_hotswap/start_dsv41_rebase_hotswap.sh
```

---

## 六、完整提交栈（`32990265..f21167fd`，21 commits）

- **Stage 1 Clean-Room Rebase（11 commits）**：`145887fd6`（Attention 守卫 + 4 条 ABI 冒烟）→ `6cc6cee9e`（`additional_config.tree_spec_decode`）→ `44ec4e41c`（设备侧树框架与纯树 Triton）→ `315e1fa4e`（零拷贝 KV/C2/QLI/QSLI/Engram）→ `51ac4fe47`（R1 审计修复）→ `2d1be8a07`（Smoke 2/3 修复）→ `8614cd4e4`（FULL ACLGraph，0 vLLM 补丁）→ `a80ffb769`（TP1/DP4/EP4 + partial MC2 mask）→ `0b4b8ac52`（R2–R3 审计修复）→ `67a96d7d1`（KVBlockZeroer + CoW scratch 前缀）→ `7e3dd3227`（FULL warmup 对齐）。
- **Stage 2 RedRSI + CANNBot-DSL 融合（10 commits）**：`670fb37ad`（SwiGLU+MxQuant & RMSNorm+MxQuant）→ `5272e4c99`（±448 clamp + 图捕获门控）→ `5c93f1921`（RMSNorm 精确除法 + preload 预热）→ `657f193b5`（`min(T,8)/min(T,16)` 动态网格 + 幂等 scheme 热重载）→ `65d84ac4c`（Split-V TopK+LSE + Head-Tiled Private + HC 融合）→ `b42f57f87`（BS=4/8 Split-V + 对齐控制）→ `8056a9dd9`（`nn.Parameter` 零拷贝解包修复 ABI101）→ `928f2f4ca`（32-head 索引器 tile + Split-V 稳定平局）→ `7ed11cf3c`（`M<=32` 封顶 + `kv_norm_partial_rope`）→ `f21167fdf`（DSpark NaN ID 防护 + `reg.vmadd` 操作数修正）。
