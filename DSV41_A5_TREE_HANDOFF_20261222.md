# DeepSeek-V4.1 Ascend A5 零拷贝树投机工程交接手册

- **交接日期**: `2026-12-22`
- **代码基线**: `YzTongNiar/vllm-ascend` 分支 `dsv41_tree_a5`（HEAD = `1d7f8c7`）+ `YzTongNiar/vllm` 分支 `dsv41_pinned`（HEAD = `c0b6f74`）
- **原验证环境**: `141.61.41.212 / dsv41_tree_tyz`（`Ascend950PR_958d`, CANN `9.3.0`）
- **证据等级约定**:
  - **实测（Measured）**: 在真实 A5 NPU 硬件上采集的微测或端到端运行结果
  - **S0 仿真（S0 `structural_probe`）**: MindIE-Sim S0 roofline 结构探针结果，未经真实 trace `calibrate/reconcile` 标定
  - **目标/投影（Target / Projected）**: 基于公式估算、层数外推或 Wave-3 设计目标的参考值

---

## 1. 仓库状态与代码基线（已 Push 至私仓）

### 1.1 `vllm-ascend` 私仓

- **仓库地址**: `https://github.com/YzTongNiar/vllm-ascend.git`
- **分支**: `dsv41_tree_a5`（已 push，与 `origin/dsv41_tree_a5` 同步）
- **本地 HEAD**: `1d7f8c7`

| 顺序 | Commit SHA | 变更规模 | 摘要与核心文件 |
| --- | --- | --- | --- |
| 1 | `490ef1c` | 基线提交 | 上游 A3 树投机基线（`test(dsv41): make tree regression tests reproducible in a clean checkout`） |
| 2 | `fa2d9c3` (`fa2d9c39e19305cc84f6f5a861748838e1df755d`) | 16 files, `+1725 / -65` | A5 PR 原生零拷贝树投机完整适配（尾部 Scratch 页、行分区 Scratch Plane、MXFP4 Joint-TopK、直写 Commit、单通 Dual-KV、DP/EP 锁步三档位预捕获） |
| 3 | `f054535` | 16 files, `+1036 / -159` | 端到端算子与架构联合优化（`OP_A` / `OP_B` / `ARCH` 三组特性开关） |
| 4 | `1d7f8c7` | 4 files, `+998` | 独立验证、Oracle、AB/BA 赛马与 MindIE-Sim 筛查套件（位于 `tests/opt_bench/`） |

#### `fa2d9c3` 核心模块说明
- 尾部 Scratch 页保留：`cache_config.py`、`attn_utils.py`、`KVBlockZeroer`
- 行分区 A5 Scratch Plane、固定尾列 Block Table、ORI/CMP 稀疏索引：`a5_packed_pages.py`
- MXFP4 Prefix-only QLI/QSLI（`mask_mode=0`）+ 私有祖先联合 Top-512 合并：`a5_joint_topk.py`、`indexer.py`
- 直写 Scratch→History 字节拷贝 Commit 与 Folded Indexer 刷新：`node_commit.py`、`chain_pack.py`
- 单通 Dual-KV `mixed_quant_sparse_flash_mla`（`split_kv=False` 共享 metadata）：`dsa_v41.py`
- DP/EP 锁步三档位（`512 / 1024 / max_model_len`）`TreeTargetGraph` 预捕获与 padded DP 回放/Commit：`full_graph.py`、`aclgraph_utils.py`、`model_runner.py`

#### `f054535` 三组优化开关说明
- **`OP_A`（`VLLM_ASCEND_TREE_A5_OP_A=1`）**:
  - `a5_joint_topk.py`: 2-kernel UB 融合 MXFP4 打分 + 增量 Top-512 合并
  - `fold_indexer_cache.py` + `node_commit.py`: 8-row `int32` 宽向量化
  - `a5_packed_pages.py`: `build_a5_tree_ori_indices` 多行并行
  - `node_pool.py`: 8-node 批处理 `build_ancestors`
- **`OP_B`（`VLLM_ASCEND_TREE_A5_OP_B=1`）**:
  - `dsa_v41.py`: 跨层 `flat_slots` / `ori_bt` 复用 + FP32 `attn_sink` 预缓存 + C2 RoPE 复用
  - `indexer.py`: QLI/QSLI 元数据跨层缓存
  - `builder.py` / `scoring.py` / `rejection_sampler.py` / `greedy_reject.py` / `expand.py`: 融合降 launch
- **`ARCH`（`VLLM_ASCEND_TREE_A5_ARCH=1`）**:
  - `full_graph.py`: 在 `precapture_a5` 中同步预捕获全部 Target + Post + Query Graph、静态绑定全部 10 份 gathered `block_table`（`mutable paths=[]`）、Engram DP 计数缓存、shrinking-tail 精准清零
  - `chain_pack.py`: FULL 命中免 4x `.clone()`
  - `speculator.py`: 跳过重复 FULL draft 元数据构建
  - `model_runner.py`: 绕过冗余 host snapshot

#### `1d7f8c7` 验证与筛查套件（`tests/opt_bench/`）
- `a5_op_race_harness.py`
- `sim_formula_screen.py`
- `step_stage_breakdown.py`
- `audit_checklist.md`

### 1.2 `vllm` 配套仓库

- **仓库地址**: `https://github.com/YzTongNiar/vllm.git`
- **分支**: `dsv41_pinned`
- **提交**: `c0b6f74`（`[Benchmark] Add per-case kernel profiles to vllm bench forward (#61692)`）
- **工作区状态**: 无本地脏改动

---

## 2. 新 A5 环境配置与部署指南（完整可复现）

### 2.1 已验证软硬件栈（原环境 `141.61.41.212 / dsv41_tree_tyz`）

| 组件 | 版本 / 路径 / 备注 |
| --- | --- |
| 硬件 SKU | `Ascend950PR_958d`（原机仅 7 卡且 NPU 2 有 `aivec` 故障、NPU 4 缺 UB HCCL 链路，仅能跑 L28 4 卡 `0,1,3,5` DP4/EP4 或 L15 2 卡 `5,6` DP2/EP2；**新环境如具备 8 卡全健康 A5，可直接跑完整 40L DP8/EP8**） |
| Driver | `26.3.0.b081`（`ascendhal 7.35.23`） |
| CANN | `9.3.0`（`/usr/local/Ascend/cann-9.3.0.P031`, `ascendnpu-ir`, `nnal/atb`） |
| Python | `3.12.13` |
| `torch` | `2.13.0+cpu` |
| `torch_npu` | `2.13.0.post1+dev20261216` |
| `triton` / `triton-ascend` | `triton==3.6.0`, `triton-ascend==3.6.0+dev20261215` |
| 通用依赖 | `transformers==5.19.0`, `scipy==1.17.1`, `httpx==0.29.0` |
| CANN 算子库 | `cann_ops_nn==1.0.1`, `cann_ops_transformer==1.0.0` |
| 注意力算子包 | `flash_attn_npu==0.6.0.post2+npu950cann93torch213torchnpu2130post1apiallabitrue` |
| 线性注意力算子包 | `flash-linear-attention-npu-a5==26.11.0.dev20261210+f7a61ae` |
| 基准与仿真工具 | `ais_bench_benchmark==3.1.20261013`, `mindie-agent==0.2.0` + `/usr/local/bin/mindie-sim` |

### 2.2 拉取与安装命令

```bash
git clone -b dsv41_pinned https://github.com/YzTongNiar/vllm.git
pip install -e vllm --no-build-isolation --no-deps

git clone -b dsv41_tree_a5 https://github.com/YzTongNiar/vllm-ascend.git
pip install -e vllm-ascend --no-build-isolation --no-deps
```

> 确认自定义算子包目录 `vllm_ascend/_cann_ops_custom/vendors/custom_transformer` 已存在；若新环境需要重编，按仓库 `setup.py` / CMake 流程编译。

### 2.3 必配环境变量模板（Bash）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
CUSTOM_VENDOR=<WORK_DIR>/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export ASCEND_CUSTOM_OPP_PATH="${CUSTOM_VENDOR}:${ASCEND_CUSTOM_OPP_PATH:-}"
export LD_LIBRARY_PATH="${CUSTOM_VENDOR}/op_api/lib:${LD_LIBRARY_PATH:-}:/usr/local/lib"
export SOC_VERSION=ascend950pr_958d   # 按新机器实际芯片型号调整
export PYTHONPATH=$(echo "${PYTHONPATH:-}" | sed 's/^://; s/:$//; s/::/:/g')
unset VLLM_HOST_IP HCCL_IF_IP GLOO_SOCKET_IFNAME TP_SOCKET_IFNAME HCCL_SOCKET_IFNAME
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_DISABLE_COMPILE_CACHE=1   # 避免旧 torch_aot_compile 缓存引发 dspark NoneType 报错
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_BUFFSIZE=1600
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=8              # 8卡可设 8~10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# A5 树投机特性开关（均默认 1，设为 0 可做严格 AB/BA 消融）
export VLLM_ASCEND_TREE_O1_PRIVATE=0
export VLLM_ASCEND_TREE_O1_SHORT=0
export VLLM_ASCEND_TREE_O2_SWA=0
export VLLM_ASCEND_TREE_O3_OPT=0
export VLLM_ASCEND_TREE_O4_BARRIER=1
export VLLM_ASCEND_TREE_O6_ASYNC_PREFIX=1
export VLLM_ASCEND_TREE_TELEMETRY=1
export VLLM_ASCEND_TREE_A5_OP_A=1
export VLLM_ASCEND_TREE_A5_OP_B=1
export VLLM_ASCEND_TREE_A5_ARCH=1
```

### 2.4 常见踩坑排查（已定位并规避）

1. **旧编译缓存引发 `dspark` 报错**: 保持 `VLLM_DISABLE_COMPILE_CACHE=1`，并清理 `/root/.cache/vllm/torch_compile_cache/torch_aot_compile`，防止过期缓存导致 `dspark` 报 `'NoneType' object is not callable`。
2. **`set -u` 触发 `atb/set_env.sh` 报错**: 勿在 `source .../atb/set_env.sh` 之前开启 `set -u`（会报 `ZSH_VERSION: unbound variable`）。
3. **减层权重 vs 完整 40L 权重**: 新环境建议准备官方 MXFP 权重（如 `DeepSeek-V4.1-Flash-1214` 或 `DeepSeek-V4.1-Flash-1017`）。**减层权重仅用于架构/步时验证（接收长度 AL 会塌陷至 ~1.1–1.6），真实古文背诵/GSM8K 精度与 TPOT 验收必须使用完整 40L 权重**。

### 2.5 完整 8 卡 40L DP8/EP8 启动参数参考

基于原 `dsv41.sh` 与本次树投机参数整理：

- `cudagraph_capture_sizes`: 按 `num_reqs * (budget + 1)` 给出
  - `B15/K8` 对应 `[16,32,...,192]`
  - `B8/K4` 对应 `[9,18,...,108]`
- `--speculative-config`: `'{"method":"dspark","num_speculative_tokens":7}'` 或 `5`
- `--additional-config`:
  ```json
  {
    "enable_cpu_binding": false,
    "multistream_overlap_shared_expert": false,
    "combine_quant_mode": 4,
    "tree_spec_config": {
      "enabled": true,
      "budget": 15,
      "topk": 8
    }
  }
  ```
- 备注：`multistream_overlap_shared_expert: true` 可在新 8 卡完整环境进一步验证收益。

### 2.6 快速冒烟与回归命令

```bash
# 1. CPU 单元测试（131/131）
python3 <handoff>/tools/cpu_check.py <vllm-ascend-path>

# 2. 单卡 NPU Parity + NPUGraph 变异回放
python3 probes/test_a5_tree_parity.py

# 3. 独立 192 形态 Oracle + 384x 变异 NPUGraph + 成对 AB/BA 微测
python3 tests/opt_bench/a5_op_race_harness.py \
  --device 0 \
  --mode op_a \
  --flag-env VLLM_ASCEND_TREE_A5_OP_A \
  --out test_result.json

# 4. MindIE-Sim 公式筛查
python3 tests/opt_bench/sim_formula_screen.py \
  --results test_result.json \
  --out sim_results
```

---

## 3. 当前性能基线与优化实测全表

### 3.1 单卡 Ascend 950PR_958d 算子微测（实测）

- **测试条件**: NPU 5/6，192 形态 + 384x 变异 NPUGraph 100% PASS，成对 AB/BA

| 算子 / 子路径 | 配置 / 说明 | 基线耗时 | 优化后耗时 | 加速比 | 附加实测 / 外推说明 |
| --- | --- | ---: | ---: | ---: | --- |
| `merge_a5_tree_indexer_topk` | 32 heads, `max_q=8, topk=512`, `BS1 W=16` | `499.82 us` | `72.76 us` | **6.87x** | `exact_eq=True`, HBM `18.08 MB → 1.77 MB` |
| `merge_a5_tree_indexer_topk` | 32 heads, `max_q=8, topk=512`, `BS12 W=8` | `491.46 us` | `101.73 us` | **4.83x** | `exact_eq=True` |
| `merge_a5_tree_indexer_topk` | 32 heads, `max_q=8, topk=512`, `BS12 W=16` | `480.39 us` | `119.43 us` | **4.02x** | `exact_eq=True` |
| `accepted_slots_and_fold` | 8-row `int32` 宽向量化 | `188.70 us` | `62.01 us` | **3.10x** | 实测 |
| `build_a5_tree_ori_indices` | 多行并行 | `64.11 us` | `40.39 us` | **1.66x** | 实测 |
| `build_ancestors` | 8-node 批处理 | `74.41 us` | `52.51 us` | **1.53x** | 实测 |
| `op_b_two_layer_reuse` | `dsa_v41` 跨层 slot/table 复用（2 层） | `137.88 us` | `75.29 us` | **1.81x** | 2 层实测；28–40 层投影放大至 `~10x` |
| `set_tree_chain_layout` | FULL 命中去 4x `.clone()` | `52.49 us` | `3.50 us` | **14.76x** | 实测 |

- **`precapture_a5` 状态（实测）**:
  - 4 rank 均预捕获 **36 Target + 36 Post + 36 Query Graph**
  - 每卡总 workspace 仅 **2.9 MB**
  - **`mutable paths=[]`**（全部 10 份 gathered `block_table` 静态绑定）

### 3.2 端到端实测 — L28 4 卡 DP4/EP4（`NPU 0,1,3,5`, `DeepSeek-V4.1-Flash-1017-L28`, `fallback=0`）

#### (A) 成对 A/B：`B15/K8` Control (`0/0/0`) vs Combined Optimized (`1/1/1`)（实测）

| 场景 / 指标 | Control (`0/0/0`) | Optimized (`1/1/1`) | 绝对变化 | 相对变化 | 附加说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| Cold Warmup BS4（首请求冷启） | `56.211 ms` | `50.650 ms` | `-5.561 ms` | **`-9.89%`** | 消除 59 次惰性 PostGraph 捕获 |
| `BS1 prose` (`est_step_ms`) | `47.237 ms` | `46.906 ms` | `-0.331 ms` | `-0.70%` | `AL=1.2028` 一致 |
| `BS1 gsm (n=4)` (`est_step_ms`) | `49.750 ms` | `49.175 ms` | `-0.575 ms` | `-1.16%` | `AL=1.1765` 一致 |
| `BS4 prose (1/r)` (`est_step_ms`) | `57.446 ms` | `57.200 ms` | `-0.246 ms` | `-0.43%` | TPOT `45.450 → 43.965 ms` (`-3.27%`) |
| `BS12 prose (3/r)` (`est_step_ms`) | `58.270 ms` | `55.285 ms` | `-2.985 ms` | **`-5.12%`** | `265.27 → 279.61 tok/s` |
| `BS48 prose (12/r)` (`est_step_ms`) | `69.643 ms` | `67.821 ms` | `-1.822 ms` | **`-2.62%`** | `734.96 → 767.50 tok/s` (`+4.4%` 吞吐) |
| `BS48 gsm (12/r)` (`est_step_ms`) | `82.355 ms` | `80.077 ms` | `-2.278 ms` | **`-2.77%`** | `611.80 → 620.95 tok/s` |
| `>1100` tokens 长上下文 BS1（256 tok wall） | `7.534 s` | `5.754 s` | `-1.780 s` | **`-23.63%`** | 触发真实 C1/C2 QLI+QSLI+Joint-TopK |

#### (B) 横向对比：Chain-7 基线 (`fa2d9c3`) vs 优化后 `B8/K4` / `B15/K8`（实测，L28 DP4/EP4）

| 场景 | Chain-7 (`fa2d9c3`) | `B8/K4` 优化前 | `B8/K4` 优化后 | `B15/K8` 优化前 | `B15/K8` 优化后 |
| --- | --- | --- | --- | --- | --- |
| `BS1 prose` | `36.984 ms` | `38.618 ms` | **`38.450 ms`** (`1.040x` Chain-7) | `47.194 ms` | **`46.906 ms`** (`1.268x` Chain-7) |
| `BS1 gsm` | `39.733 ms` | `42.157 ms` | **`42.607 ms`** | `50.254 ms` | **`49.175 ms`** (`1.238x` Chain-7) |
| `BS48 prose (12/r)` | `51.638 ms` (raw TPOT `48.46 ms`) | `58.536 ms` | **`57.043 ms`** (`-2.55%` vs 原, `991.27 tok/s`, raw 28L TPOT **`43.31 ms`**, `-10.6%` vs Chain-7) | `69.423 ms` | **`67.821 ms`** (`-2.31%` vs 原) |
| `BS48 gsm (12/r)` | `65.053 ms` (raw TPOT `59.50 ms`) | `70.605 ms` | **`68.478 ms`** (`-3.01%` vs 原, `736.51 tok/s`, raw 28L TPOT **`57.40 ms`**, `-3.5%` vs Chain-7) | `82.108 ms` | **`80.077 ms`** (`-2.47%` vs 原) |

### 3.3 L15 2 卡 DP2/EP2（`NPU 5,6`）基线参考（实测，`fa2d9c3`）

| 场景 | Chain-7 | `B8/K4` | `B10/K6` | `B15/K8` |
| --- | --- | --- | --- | --- |
| `BS1 prose` | `25.700 ms` | `27.818 ms` (`1.082x`) | `29.670 ms` (`1.155x`) | `33.039 ms` (`1.286x`) |
| `BS24 prose (12/r)` | `37.132 ms` | `37.412 ms` (`1.008x`) | `39.541 ms` (`1.065x`) | `44.143 ms` (`1.189x`) |

### 3.4 MindIE-Sim S0 Roofline 归因（**S0 仿真**，非硬件实测）

- **配置**: `Ascend950PR_9579`, `deepseek-v4.1-flash` 40L, `DP4/EP4`
- **证据级别**: `S0 structural_probe`

| Batch | `p7` | `p8` | `p10` | `p15` | 主要瓶颈分解 |
| --- | --- | --- | --- | --- | --- |
| `BS1` | `46.640 ms` (`hbm_shared 88.2%`) | `49.052 ms` (`1.052x`) | `54.359 ms` (`1.166x`) | `63.118 ms` (`1.353x`, `hbm_shared 90.6%`) | 极度 HBM 带宽受限 |
| `BS48 (12/r)` | `140.948 ms` (`hbm_shared 69.1%`, `cube 14.5%`, `hccl 8.9%`, `vector_alu 7.2%`) | `151.128 ms` (`1.072x`) | `173.828 ms` (`1.233x`) | `219.209 ms` (`1.555x`, `hbm_shared 61.7%`, `cube 18.7%`, `vector_alu 10.4%`, `hccl 8.3%`) | HBM 主导，Cube / Vector / HCCL 占比随 budget 上升 |

---

## 4. 已知风险与 QA 审计待闭环项（来自 `qa-verifier` 对抗式审计）

1. **Flag 集中注册（`vllm_ascend/envs.py`）**:
   当前 3 个特性开关（`VLLM_ASCEND_TREE_A5_OP_A` / `OP_B` / `ARCH`）默认为 `1` 且分散在各自模块中（为避免多 Agent 并行合入冲突）。建议正式合入主干前统一收口到 `vllm_ascend/envs.py`，并确认是否默认开启。
2. **DP 锁步防御加固**:
   `arch-opt` 的 `preselected gear` 依赖所有 DP rank 收到一致的 `desc`。在 L28 DP4/EP4 下已实测 `fallback=0` 零挂死，但建议在生产代码增加跨 DP 的 fallback 协调或显式断言，防止极端不对称 miss 场景。
3. **Joint-TopK 极近截止点（1-ULP tie）差异**:
   Horse A 的 UB 融合改变了 FP32 累加顺序，并在同分时保留原 prefix winner。单卡 parity 为 `511/512–512/512` 重合；完整 40L 模型下需用真实古文背诵/GSM8K 精度评测确认 **0 精度退化**。
4. **CANN / A5 硬件差异**:
   若新环境芯片型号不是 `Ascend950PR_958d`（如 `9579` / `958b` / `9582`），需更新 `SOC_VERSION`，并重新跑一次单卡 `tests/opt_bench/a5_op_race_harness.py` 验证 UB 占用与编译。

---

## 5. 后续开发 ToDoList（按优先级 P0 → P3）

### P0 — 完整 40L 真实权重全量精度与 TPOT 终极验收（新 8 卡 A5 环境首要任务）
1. 部署完整 40 层 `DeepSeek-V4.1-Flash`（官方 MXFP 权重，8 卡 `TP1/DP8/EP8` 或按新机形态 `TP4/DP2`）。
2. 执行真实**古文背诵（prose/memorization）**与 **GSM8K** 端到端精度 + TPOT 验收（`BS1` 与 `BS12/rank`，对比 Chain-5/Chain-7 vs Tree `B15/K8`、`B10/K6`、`B8/K4`），用真实接收长度 AL 确认最终净 TPOT 收益与零精度损失。
3. 使用 `ais_bench` 完成标准化 GSM8K / 长上下文（`ctx=2K/4K/8K/16K`）基准回归，验证长上下文 QLI+QSLI+Horse A Joint-TopK 在 40L（全 C1+C2）上的大幅收益。

### P1 — 深度性能压榨（突破 S0 瓶颈与 `BS12/rank` 收益最大化）
1. **动态 BS 感知 Tree Budget/TopK 路由**:
   实测与 MindIE-Sim S0 均表明：`BS1` 适合 `B15/K8`（高 AL 拉低 TPOT），而高 BS（`12 reqs/rank`）受 MoE 唯一专家 HBM 读取 + Cube/AllToAll 放大影响，`B8/K4` 或 `B10/K6` 的步时开销仅 `1.04x–1.10x` Chain-7（注：该区间为工程归纳范围，具体实测值见第 3.2/3.3 节），性价比远高于 `B15/K8`。实现按实时 `num_reqs` 自适应切换 gear（或预算裁剪）可同时拿满 `BS1` 与 `BS12/rank` 最优 TPOT。
2. **开启并验证 `multistream_overlap_shared_expert=true` 与 EP8 通信重叠**:
   本次基线为对齐稳定性关闭了 `multistream_overlap_shared_expert`；在新 8 卡完整环境开启并做 AB/BA 验证。
3. **40L 真实 7 段耗时拆分与仿真标定**:
   使用 `tests/opt_bench/step_stage_breakdown.py` 拆分 7 段耗时（`draft_propose` / `stage_target` / `target_replay` / `rejection_sample` / `post_commit` / `compact_queries` / `other_host`），并用真实 profiler trace 执行 `mindie-sim calibrate` + `mindie-sim reconcile`，将仿真从 **S0 升级至 S1/S2 标定级**，指导下一轮算子与图优化。
4. **`merge_a5_tree_indexer_topk` Wave-3 压榨**:
   - 当前实测（`BS12 W16`）：总耗时 `119.43 us`（近似拆分：`_score_private_kernel ~77 us` + `_merge_private_kernel ~42 us`）
   - `mindie-sim formula-score`（投影/理论值）：物理下界 `L* = 2.48 us`，投影 `8.21 us`
   - 优化方向与目标：将 `_score_private_kernel` 的 3D `[BA, BH, 64]` 广播改为 2D per-valid-ancestor 循环（C2 仅 1–4 个有效祖先）或 Cube `tl.dot`，**目标**从 `119 us` 压至 `< 50 us`。

### P2 — 工程化与主干合入收口
1. 将 `VLLM_ASCEND_TREE_A5_OP_A/OP_B/ARCH` 统一迁入 `vllm_ascend/envs.py`，并补齐 DP 锁步 fallback 防御断言。
2. 扩展 `tests/opt_bench/a5_op_race_harness.py` 纳入 CI（新增 1-ULP tie 对抗用例与 poisoned-tail 回放测试），验证混合 prefill+decode（`mixed_batch`）长稳运行无泄漏。
3. 测试 `max_model_len >= 32K / 128K` 下 A5 3-regime 预捕获显存占用与超长上下文 QSLI 吞吐。

### P3 — 文档与知识沉淀
1. 将完整 40L 验收数据录入 `mindie-agent exp` 账本并执行 `promote-to-kb`，沉淀 Ascend A5 零拷贝树投机最佳实践。

---

## 6. 新环境交接执行检查清单

- [ ] `vllm` 检出至 `dsv41_pinned`（`c0b6f74`）并以 `--no-build-isolation --no-deps` 安装
- [ ] `vllm-ascend` 检出至 `dsv41_tree_a5`（`1d7f8c7`）并以 `--no-build-isolation --no-deps` 安装
- [ ] 确认 `vllm_ascend/_cann_ops_custom/vendors/custom_transformer` 就绪且 `ASCEND_CUSTOM_OPP_PATH`、`LD_LIBRARY_PATH` 生效
- [ ] 按新机器芯片型号设置 `SOC_VERSION`，并在 `source .../atb/set_env.sh` 之后再启用严格 shell 选项
- [ ] 确认 `VLLM_DISABLE_COMPILE_CACHE=1` 并清理 `/root/.cache/vllm/torch_compile_cache/torch_aot_compile`
- [ ] 依次通过 `cpu_check.py`、`probes/test_a5_tree_parity.py`、`tests/opt_bench/a5_op_race_harness.py`、`tests/opt_bench/sim_formula_screen.py`
- [ ] 使用完整 40L 官方 MXFP 权重启动 8 卡验证并记录古文背诵、GSM8K、`ctx=2K/4K/8K/16K` 实测结果
- [ ] 完成 `OP_A/OP_B/ARCH` flag 收口至 `vllm_ascend/envs.py` 与 DP 锁步 fallback 防御断言
