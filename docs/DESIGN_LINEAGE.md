# 设计版本与实验编号

本页记录系统设计如何分叉，以及两个工作树的编号冲突。数字结论仍以各实验 README 和独立复核为准。

主检出：`/home/kexin/anns-hbf-sim`  
另一工作树：`/home/kexin/.codex/worktrees/2b70/anns-hbf-sim`（下文称 2b70）

两边共享 E001–E027。从 E028 起各自编号，因此 **E028、E061、E062 等短号不能单独引用**。

## 主线：主检出上的系统设计

时间顺序按主检出实验号，不表示每一版都进入了论文默认方案。

| 阶段 | 实验 | 设计在回答什么 | 代码落点 | 状态 |
|---|---|---|---|---|
| 快速模型优化 | E001–E035 | 布局、发页、预取、剪枝、刷新切片 | 各实验 `code/`；时序后来降为 [Example](../examples/anns-fast/README.md) | 历史。QPS 不转入详细模型 |
| 详细读时钟 | [E036](../experiments/E036_detailed-hbf-p0/README.md) | 唯一 HBF 详细协议读路径 | `src/hbf_detailed_read.cpp` | 当前模拟器起点 |
| SG3 可达性 | [E037](../experiments/E037_hbf-sg3-validation/README.md) | 单栈 3 TB/s 的窗口与仲裁条件 | 同一 EventLab 引擎 | 条件结果，未做硬件校准 |
| 原 38k 设计回放 | [E038](../experiments/E038_anns-sg3-replay/README.md) | 旧 ANNS 请求接到 SG3 | `src/anns_sg3_replay.cpp` | 主假设被否决 |
| GPU 读侧 FTL | [E039](../experiments/E039_gpu-ftl-sg3/README.md) | GPU 常驻映射、发令、确认、双槽流水 | `src/gpu_ftl.*`、`src/rolling_page_server.cpp` | 当前只读设计基线之一 |
| 持续服务边界 | [E040](../experiments/E040_sg3-sustain/README.md) | 并行度、接口、动态刷新 | `src/gpu_maintenance.*`、`src/sg3_refresh.hpp` | 只读有条件成立；维护后未达 38k |
| 动机与基线 | E046、E047、E049、E050、E052、E055、E057 | 供数时间、方法对照、召回曲线 | 各实验 `code/` | 论文动机与对照，不是新存储设计 |
| 槽与路由 | [E053](../experiments/E053_slot-flow/README.md) | 首组分界、下一批路由优先 | 实验 `code/` | 只读窗口内提高吞吐 |
| 多槽回收 | [E054](../experiments/E054_subslots/README.md) | 4×1 GiB 限 3 组 | 实验 `code/` | 相对 E053 仅小幅增加 |
| 阶段预取 | [E056](../experiments/E056_phase-prefetch/README.md) | 按 GPU 阶段调节预取 | 实验 `code/` | 保留固定方案 |
| NAND 对照 | [E061](../experiments/E061_nand-mqsim/README.md) | MQSim 读延迟与多平面 | `src/mqsim_nand.*`、`src/nand_read.hpp` | 模拟器对照，不是新 ANNS 设计 |
| 小块预取 | [E062](../experiments/E062_fine-prefetch/README.md) | 64 MiB 槽与动态深度 | 实验 `code/` | 主假设未通过 |

论文当前主张见 [paper/README.md](../paper/README.md)。第 4 章设计已写入主稿；[T237](research/fast28-design-details-20261229/README.md) 细化供数、刷新与回收，联合验证仍待做。

E035 仍登记为 running / untested。不要用它的状态代替 E036 之后的详细模型结论。

## 旁支：2b70 上的刷新与维护设计

这些实验不在主检出的 `experiments/` 里。论文写作曾引用其中部分结果，引用时写 2b70 路径。

| 实验 | 主题 |
|---|---|
| E041 `sg3-maintenance` | 读扰刷新下能否维持 38k |
| E042 `sg3-die-service` | die 级服务 |
| E043 `anns-disturb-guard` | 扰动保护 |
| E044 `replica-credit` | 副本信用 |
| E045 `immutable-refresh` | 不可变刷新 |
| E048 `drift-refresh` | 漂移刷新 |
| E051 `host-visible-refresh` | 主机可见刷新 |
| E058 `page-refresh` | 页级刷新 |
| E059 `dynamic-reserve` | 动态读额度预留 |
| E060 `critical-refresh` | 关键路径刷新 |
| E061 `gpu-dispatch` | 双槽 GPU 调度。与主检出 E061 NAND/MQSim 同号不同题 |
| E062 `spann-refresh` | 原 SPANN 密集列表读刷新。与主检出 E062 小块预取同号不同题 |
| E063 `spann-forward` | 迁移读直交 |
| E064 `die-schedule` | 跨 die 擦写 |
| E065 `die-layout` | 分组布局 |
| E066 `wl-reclaim` | 字线级刷新 |
| E067 `hbfresh-fig2` | 介质与 HBFresh Fig.2 |

2b70 还从 E028 起使用了另一套 ANNS 实验名，例如 `E028_pipeline-schedule`、`E036_locality-service`。它们与主检出的 `E028_bank-feedback`、`E036_detailed-hbf-p0` 不是同一实验。

2b70 的 `src/` 另有 `r2_*.hpp`、`hbf_slc_*`、`sg3_refresh_extended.hpp`、`sg3_slack.hpp`。这些文件不属于主检出当前模拟器。

## 编号冲突速查

引用时写完整目录名。

| 短号 | 主检出 | 2b70 |
|---|---|---|
| E028 | `E028_bank-feedback` | `E028_pipeline-schedule` |
| E029 | `E029_ivf-device-pages` | `E029_split-shapes` |
| E030 | `E030_spann-fused-submit` | `E030_bandwidth-headroom` |
| E031 | `E031_spann-segment-submit` | `E031_coscore-direct` |
| E032 | `E032_ocp-bank-submit` | `E032_lossless-refine` |
| E033 | `E033_spann-refresh` | `E033_locality-throughput` |
| E034 | `E034_bounded-page-reuse` | `E034_cagra-vote-wave` |
| E035 | `E035_refresh-slicing` | `E035_arrival-rerank` |
| E036 | `E036_detailed-hbf-p0` | `E036_locality-service` |
| E037 | `E037_hbf-sg3-validation` | `E037_conomination` |
| E038 | `E038_anns-sg3-replay` | `E038_tile-consumption` |
| E061 | `E061_nand-mqsim` | `E061_gpu-dispatch` |
| E062 | `E062_fine-prefetch` | `E062_spann-refresh` |

主检出目前没有 E041–E045、E048、E051、E058–E060。2b70 目前没有主检出的 E039、E040、E046 及之后那一组对照实验。

下一个新实验号：先查两个工作树的 `experiments/`，取两边都未使用的编号。不要复用已经冲突的短号。

## 当前默认该用哪一版

| 用途 | 采用 |
|---|---|
| 新的 HBF 时序或 ANNS 性能判断 | 主检出 EventLab 详细模型，从 E036 路径接入 |
| 只读 GPU FTL + 双槽流水基线 | 主检出 E039，普通列表约 38,955 QPS 那条口径 |
| 只读槽调度后的较高点 | 主检出 E054 K4/L3，约 43,205 QPS |
| 刷新、维护、长期服务 | 主检出 E040 只证明边界；更细的刷新设计在 2b70 E041 之后，且多为短窗 |
| 论文正文 | `paper/` 主稿；设计细化以 T237 计划为待写入材料 |
| 历史 34k / 快速模型数字 | 只在原实验范围内引用 |

不同阶段的最好数字不能拼成一个系统收益。GPU 实测、详细协议模拟、快速模型和论文叙述是四类证据。
