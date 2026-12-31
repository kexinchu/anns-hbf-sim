# T062 · GPU 页表融合去重交接

协调者，2026-12-17 UTC，c58dd196480cca6343c08d92487a59fa3953a584 附工作区文件，以逐次清单和[源码快照](configs/versions/)为准。具体方法、主判据和适用范围见[实验记录](README.md)。T059 负责[工作量和静态索引](handoff-pairs.md)，T060 负责[回放时钟](handoff-replay.md)，T061 完成[独立审核](verification/review.md)。T062 实现与实测 CUDA 归属合并、分段控制，集成成本、执行正式运行并更新项目状态。

## 决策

H030 未通过。逐行归属使主目标吞吐两轮分别降低 2.30%、2.32%。仅并行分段作为较低成本的基线。静态表按最低活跃列表号去重满足精确评分一次的约束，以第二轮为准，连续范围 35,165 QPS、3.546 ms、1,195.77 GB/s。相较只并行分段的冷缓存计费多 0.638%。不给重复读的 HBM 争用减免时为 −0.264%。下一步需用目标 GPU 测物理事务与并发写入，优先判定约 12 µs 的增益是否可靠。当前结果保持 SPANN p35 的冻结路由，未改 IVF 或切换到其他候选集。

## 采集与恢复

项目根目录在 /home/kexin/anns-hbf-sim。GPU 采集复用现有 graph30 环境、CUDA 12.9、CuPy 13.6.0、NumPy 2.5.5 和 RTX 4060 Laptop 8188 MiB，驱动 595.99.02。CPU Python 3.12.3，NumPy 2.4.3，g++ 13.3.0。6 段设备锁合计 672.813 秒，少于 0.5 GPU 小时。回放两线程，BLAS 和 OMP 单线程。GPU 使用 build/laion-ivf/scale/data/30m.gpu.lock，模拟使用 /tmp/anns-hbf-e022-cpu.lock。耗时低于 50 分钟，目录小于 12 GB，无网络、无外部作业、未更改其他实验。

以下是按开始时间排列的归档命令。只分析旧数据时使用 README 与复核交接的命令。采集必须先以 `python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E022 NEW_ID` 申请新的待运行目录，将命令的本地输出 ID 和对 E022 的依赖同步换名。sim 的第二个输入 ID 指向 E021 的 main-001 或 confirm-001，需保留。运行器只接受空的 pending 目录。

```bash
bash experiments/E022_fused-pairs/code/reserve.sh smoke-001 gpu smoke  # exit 1
bash experiments/E022_fused-pairs/code/reserve.sh smoke-002 gpu smoke  # exit 0
bash experiments/E022_fused-pairs/code/reserve.sh gpu-001 gpu  # exit 0
bash experiments/E022_fused-pairs/code/reserve.sh head-smoke gpu smoke head second  # exit 0
bash experiments/E022_fused-pairs/code/reserve.sh main-001 sim gpu-001 main-001  # exit 0
bash experiments/E022_fused-pairs/code/reserve.sh gpu-002 gpu head second  # exit 0
bash experiments/E022_fused-pairs/code/reserve.sh split-001 gpu_split  # exit 0
bash experiments/E022_fused-pairs/code/reserve.sh confirm-001 sim gpu-002 confirm-001  # exit 0
bash experiments/E022_fused-pairs/code/reserve.sh repeat-001 sim gpu-002 confirm-001 repeat  # exit 0
bash experiments/E022_fused-pairs/code/reserve.sh parallel-001 split_sim split-001 main-001 confirm-001  # exit 0
```

## 异常及复现边界

- smoke-001 在验证首批 E016 页号时用浮点数作为数组切片，退出码为 1，退出清理又打印无栈异常钩子提示。未用该轮费用。保留失败原件和 gpu-smoke-001.py。转整数后 smoke-002、gpu-001 通过，早期版本在 gpu-001.py。head-smoke、gpu-002 额外用 GPU 生成携带列表号的元数据。保留各版启动器及完整清单。split-001 在设备上独立计时元数据，逐位验证 32 批计划，未重复装载相同向量。
- 单次即席 CSV 检查误用了无 NumPy 的系统 python3，改用仓库 .venv 后成功。正式运行器使用 .venv。没有借此更改原始数据。审核覆盖和 T060 的开发时对照日志差异见各自交接。
- [汇总](analysis/report.py)从原始记录生成 [GPU 对照](analysis/gpu.csv)、[全部 74 行](analysis/sweep.csv)、[筛选点](analysis/paired.csv)、[强对照](analysis/vs_parallel.csv)及[图](figures/pairs.png)。10 项清单含 1 个失败预检。第二轮的再次预热只用于重测稳定性，不能用于扩大查询样本。
