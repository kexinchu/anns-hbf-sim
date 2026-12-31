# T074 · 共享物理页判定的实验交接

2026-12-17 UTC。工作树底本 c58dd196480cca6343c08d92487a59fa3953a584。相关工作区含既有未提交资产，保留源码快照、外部输入及各次运行的哈希。设计、两种假设和结果见 [README](README.md) 及 [PROJECT](../../PROJECT.md)。完整记录在 [experiment.json](experiment.json)。

## 运行与任务

- T071 [构建](handoff-index.md)由 index25 执行，T072 [独立 CPU 判定](handoff-reference.md)由 ref25 执行，T073 [复查](handoff-review.md)由 audit25 执行。协调者编写 GPU 核、执行预检与标定，重放 HBF，复算全普通批次子集，生成表图并更新项目。
- [index-001](results/index-001/run.json)、[ref-001](results/ref-001/run.json)、[smoke-001](results/smoke-001/run.json)、[gpu-001](results/gpu-001/run.json)、[profile-001](results/profile-001/run.json)、[sim-001](results/sim-001/run.json) 均退出 0。预检首批 12 个分段逐字段与 CPU 一致后开始全轨迹。主模拟读取正式 GPU 轨迹及 CPU 校验表，独立于 Nsight 诊断。
- 系统默认 nvidia-smi 报 NVML 版本不匹配。使用仓库已核查的 graph30/env.sh 兼容环境，RTX 4060 Laptop 8 GiB，驱动 595.99.02，CUDA runtime 12090、CuPy 13.6.0、NumPy 2.5.5、g++ 13.3。三个 GPU 任务均用 build/laion-ivf/scale/data/30m.gpu.lock 排他执行，开始时无其他计算进程，锁内共 212.189 秒。GPU 标定报告的显存占用为 6,928,007,168 B。目标预算由全量索引、实际工作区和双缓冲另行核算。CPU 任务独立文件锁、每项最多两线程。未使用网络。实验目录约 3.6 GiB。
- 无失败归档。CPU 投影完整哈希校验 30m.f16。磁盘上的 posting.f16.img 是测试载荷来源，复核使用大小和修改时间，图像读盘不计入端到端时间。原始输出保留，诊断分析只读这些文件。

## 复现

以下是记录的原始命令。每次新采集先运行 `python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E025 NEW_ID`，按依赖替换命令中的运行 ID。禁止写已有运行。分析脚本固定引用本轮已归档 ID。已有结果的复算命令见[实验文档](README.md)和[独立校验命令](handoff-review.md)。

```bash
E=experiments/E025_shared-page
.venv/bin/python -B "$E/code/index.py" index-001
.venv/bin/python -B "$E/code/reference.py" ref-001 index-001
bash "$E/code/reserve.sh" smoke-001 gpu index-001 smoke
bash "$E/code/reserve.sh" gpu-001 gpu index-001
bash "$E/code/reserve.sh" profile-001 profile index-001 smoke
bash "$E/code/reserve.sh" sim-001 sim gpu-001 ref-001
```

[计时](results/gpu-001/raw/timing.csv)按 32 批、两种全库驻留表示、四个组内模式、两段和七轮计时保存，共 3,584 行。各表示分别测原控制、仅归属、全量判定、零阈值绕过。组内顺序随机，两个表示按批及遍交错顺序。GPU 判断增量用各自的原控制，单列归属与原控制用区间组。主 [账单](results/sim-001/raw/bills.csv) 调用 E023 无门控时钟，对齐 E022 的 parallel_cold_span。额外[普通批次复算](analysis/clean.py)复用对应的费用与页并集，移除混合批后重新推进时间。不能简单从完整时间线截取。

## 决策与后续

H035 通过，H036 未通过。保持仅并行分段和 G3。两套前端共用一次配对 GPU 测量。在相同的冻结查询上，四行方案的选择结果与 E023 静态投影完全相同。普通记录的摘要逻辑流量比省下的回传量大约 42 倍。下一步优先离线核算极少数低阈值查询能否在构建所有页归属之前筛出，并用独立数据排除重复输入造成的选择偏差。
