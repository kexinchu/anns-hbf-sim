# 仓库地图

先看本页，再进入具体目录。本仓库同时保存**当前模拟器**、**ANNS 系统设计的多个版本**、**冻结实验证据**和**论文工作稿**。目录按研究过程累积，不要把所有路径的能力合并成一个已经验收的系统。

硬件性能结论仍受 G3 HOLD 约束。正式 HBF 时序只采用 EventLab 详细协议模型。

## 现在从哪里读

| 要找的东西 | 入口 |
|---|---|
| 项目当前状态、实验登记、决策 | [PROJECT.md](../PROJECT.md) |
| 构建、测试、最小复现 | [README.md](../README.md) |
| 当前模拟器与设计代码分类 | [src/README.md](../src/README.md) |
| 设计版本怎么演进、两个工作树如何编号 | [DESIGN_LINEAGE.md](DESIGN_LINEAGE.md) |
| 编号实验 | [experiments/README.md](../experiments/README.md) |
| 论文主稿 | [paper/README.md](../paper/README.md) |
| 模拟器架构与证据边界 | [SIMULATOR_ARCHITECTURE_ZH.md](SIMULATOR_ARCHITECTURE_ZH.md) |
| 验收门槛 | [ACCEPTANCE.md](ACCEPTANCE.md) |
| 2026-12-08 之前的研究资产 | [RESEARCH_ASSETS.md](RESEARCH_ASSETS.md) |

## 五层，不要混用

```text
1. 当前模拟器     src/ + tests/ + vendor/EventLab
2. 当前 ANNS 设计  src/ 中的 GPU FTL / 页服务，加上各实验 code/
3. 冻结证据       experiments/E*/results/*/raw/source 与 analysis/
4. 历史路径       gpu/、calibration/、examples/anns-fast、page-candidate-small
5. 论文与写作     paper/ 与 docs/research/fast28-*
```

### 1. 当前模拟器

唯一正式 HBF 时序来自固定版本 EventLab，构建时生成 overlay，不改 `vendor/`。

| 角色 | 路径 |
|---|---|
| 详细读服务 | `src/hbf_detailed_read.cpp`，入口 `hbf_detailed_read` |
| SG3 配置与地址 | `src/sg3_profile.hpp`、`src/sg3_limits.hpp` |
| NAND / MQSim 对照 | `src/nand_read.hpp`、`src/mqsim_nand.*`，实验 [E061](../experiments/E061_nand-mqsim/README.md) |
| HBM 适配 | `src/online_hbm.hpp`、`src/bank_hbm.hpp` |
| 协议、复位、链路探针 | `src/*_probe.cpp`、`src/*_contract.cpp` |
| 构建 | 根目录 `CMakeLists.txt`，默认构建目录 `build/` |
| 实验本地目标 | `hbf_page_replay` 来自 `experiments/gpu-execution/readonly-page-merge/hbf-replay/`；`page_candidate_bridge` 来自 `page-candidate-small/` |

E036 是详细读路径的起点。E037 检查单栈 3 TB/s 假设。后续 ANNS 实验应接到这条时钟，而不是历史快速模型。

论文主路径的 ANNS 入口是 `anns_sg3_replay`、`rolling_page_server` 和 `hbf_detailed_read`。`src/anns_loop.cpp` 是早期 256×32 功能夹具，`src/haven_*` 是另一条 HAVEN 适配线，都不能当成当前系统设计。

### 2. 当前 ANNS 设计实现

主检出里，系统设计代码主要落在：

| 设计部件 | 当前源码 | 冻结它的实验 |
|---|---|---|
| GPU 读侧 FTL、页服务、滚动槽 | `src/gpu_ftl.*`、`src/rolling_page_server.cpp`、`src/anns_sg3_replay.cpp` | [E039](../experiments/E039_gpu-ftl-sg3/README.md) |
| 读保护与维护 | `src/gpu_maintenance.*`、`src/sg3_refresh.hpp` | [E040](../experiments/E040_sg3-sustain/README.md) |
| 槽分界与路由优先 | 实验本地 `code/`，复用 E039 时钟 | [E053](../experiments/E053_slot-flow/README.md) |
| 多槽回收 | 实验本地 `code/` | [E054](../experiments/E054_subslots/README.md) |
| 64 MiB 分块预取 | 实验本地 `code/` | [E062](../experiments/E062_fine-prefetch/README.md) |

论文第 4 章的设计叙述以 [paper/](../paper/README.md) 和 [T237 细化计划](research/fast28-design-details-20261229/README.md) 为准。计划里的联合对照、跨代安全与稳态服务尚未在主检出完成验证。

### 3. 冻结证据

每个编号实验目录保留自己的 `code/`、`configs/`、`results/`、`analysis/`、`verification/`。运行时会把当时的 `src/` 快照写进 `results/<run>/raw/source/`。这些副本是证据，不是待合并的重复代码。

`results/` 里的 `run.json`、小 CSV/TXT 和源码快照进入 Git。`.npz`、`.bin`、`.i32` 等大数组留在本机，清单见 [manifests/experiment-raw-local.md](../manifests/experiment-raw-local.md)。

复现时以该实验 README 和 `run.json` 记录的路径、哈希为准。不要用当前 `src/` 静默替换某次运行的源码。

### 4. 历史路径

这些目录仍然有效，但回答的是更早的问题：

| 路径 | 内容 |
|---|---|
| [examples/anns-fast](../examples/anns-fast/README.md) | 已降级的 ANNS 快速页计时。默认构建关闭 |
| `gpu/` | A6000 功能路径、驻留搜索、块 PQ。不校准 HBM/HBF |
| `calibration/` | 约 150 个机制与校准夹具。`haven-*` 最多；`hbf-*` 仍被 `rolling_page_server` 合同测试使用；带 `-v1` 的目录多为冻结证据 |
| `page-candidate-small/` | 32 节点页扩展功能夹具 |
| `experiments/layout`、`gpu-execution`、`prefetch`、`baselines`、`core-history` | 2026-12-08 归档的早期研究 |
| `experiments/E001`–`E035` | 快速模型时期的优化实验。QPS 不能直接接到详细模型 |

### 5. 论文与写作

- 正式稿：`paper/main.tex`、`paper/main.pdf`。`paper/` 是独立论文仓库的工作副本，被本仓库 `.gitignore` 排除。
- 写作过程：`docs/research/fast28-*`。这些是计划、预览和审阅记录，不替代 `paper/`。
- 当前设计章：第 4 章已合入主稿；图 2 仍是占位。T237 只交付细化计划，未改正式稿。

## 两个工作树

主检出是 `/home/kexin/anns-hbf-sim`。另一工作树在 `/home/kexin/.codex/worktrees/2b70/anns-hbf-sim`。

两边在 E001–E027 之后各自编号。**同一实验号在两边不是同一件事。** 引用时必须写完整目录名，并注明工作树。对照表见 [DESIGN_LINEAGE.md](DESIGN_LINEAGE.md)。

主检出缺号 E041–E045、E048、E051、E058–E060，是因为这些实验做在 2b70，不是记录丢失。

## 本地构建与大文件

根目录有多个 `build*`。它们被 Git 忽略，部分实验 README 仍指向自己的构建目录，例如 `build-e039`、`build-e061`。不要把某个 `build*` 当成唯一正式产物，也不要为了“看起来整齐”删除仍被复现命令引用的目录。

`build/` 目前约 379 GiB，主要是本地运行产物。原始大 trace 若存在，按 [RESEARCH_ASSETS.md](RESEARCH_ASSETS.md) 放在被忽略的 `artifacts/`。

## 以后改代码时

1. 模拟器协议、时序、资源约束改 `src/` 与 `tests/`，并补合同测试。
2. 某一版系统设计的驱动、计价、回放脚本放在对应 `experiments/E0xx_*/code/`。
3. 新实验先分配未占用的编号。主检出与 2b70 的编号空间已经重叠，新编号必须两边一起查。
4. 不移动、不覆盖已有 `results/`、`raw/source/` 和实验目录名。历史路径被 `run.json`、论文和复核脚本引用。
5. 协调者更新 `PROJECT.md`。实验负责人更新该实验的 README 与交接。

下列路径被测试、清单或复现命令直接引用，整理时保持原位：`vendor/`、`pins.json`、`bootstrap.py`、`calibration/` 中被 `tests/` 引用的目录、`manifests/research-assets.jsonl`、`paper/figures/`、`page-candidate-small/evidence/`、各实验 `results/` 与 `analysis/`，以及 README 里写明的 `build-e039`、`build-e061` 等构建目录。
