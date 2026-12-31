# T066 · 页级剪枝交接

2026-12-17 UTC，基线 c58dd196480cca6343c08d92487a59fa3953a584。在先前未提交的研究工作区上运行，版本还需各 run.json 中的输入和源码散列。沿用 [E022](../E022_fused-pairs/README.md) 的并行分段对照。[主结论](README.md)与[29 组对照](analysis/paired.csv)均按预登记口径报告。

## 交付和复现
- T063 负责[全库索引](handoff-bounds.md)，T064 负责[反馈依赖和控制器](handoff-gate.md)，T065 负责[独立复核](handoff-review.md)。协调者负责 GPU、收费重放、衍生表、绘图、实验和项目登记。
- 从仓库根目录执行。以下为实际历史命令。另跑时先以 `python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E023 NEW_ID` 为每个新运行分别建空目录，再在命令中换成对应 ID。不要复用旧输出目录。重新分析现有 GPU 数据可直接复用 gpu-001。无需重跑两个失败版本。
- 索引使用 CPU 锁 /tmp/anns-e023-index.lock。GPU 在 build/laion-ivf/scale/data/30m.gpu.lock 下串行，合计 327.077 秒。RTX 4060 Laptop 8188 MiB，驱动 595.99.02，CUDA 12.9，CuPy 13.6，NumPy 2.5.5。重放使用 /tmp/anns-hbf-e023-cpu.lock、两个 CPU 线程、g++ 13.3。未下载数据。输出占用约 2.2 GiB。

```bash
E=experiments/E023_page-prune
.venv/bin/python -B "$E/code/bounds.py" index-001  # exit 1
.venv/bin/python -B "$E/code/bounds.py" index-002  # exit 1
.venv/bin/python -B "$E/code/bounds.py" index-003  # exit 0
bash "$E/code/reserve.sh" smoke-001 gpu index-003 smoke  # exit 0
bash "$E/code/reserve.sh" gpu-001 gpu index-003  # exit 0
bash "$E/code/reserve.sh" sim-001 sim gpu-001  # exit 0
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$E/analysis/report.py"
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$E/analysis/figure.py"
```

[索引](results/index-003/run.json)校验全库 FP16 数据散列和全部 posting ID，镜像仅抽查向量内容。[预检](results/smoke-001/run.json)只核第一批，未混入结果。[正式 GPU](results/gpu-001/run.json)每批两次预热、七次交错，2,240 条段计时，五组有序键和 320 项段掩码。将第二遍对应批和第一遍相邻标定，共用只读镜像，时钟仍按原始两遍独立重放。板上夹具为打分分批预装载，费用只在 HBF 重放中计一次。[模拟](results/sim-001/run.json)使用冻结源码、真实保留页及真实评分工作量，重放 29 点。原始 log/键/计时/提交掩码/引用与账单均在各 raw 子目录。

## 失败与边界
前两次构建依次发现子进程状态检查冲突和 PCA 特征矩阵切片方向错误，历史程序和日志保留。第三次完成构建。直接调用主机 nvidia-smi 遇到 NVML 版本不一致，项目 GPU 启动器一直使用兼容环境并采集了开始和结束状态。系统缺少可选的 convert 预览工具，直接查看已生成的 PNG 并重新调整标注。上述诊断未改变原始数据。

固定单份 p35 和 1,024 条查询，不外推全局最优 QPS。主结果只针对 10 ms 内的固定 B64/W2 闭环。整页路径和另一套前端标定也未见净收益。最省页组节省 720,244 次请求和 2,278,425 次完整评分，判断仍需读取每个原始引用的元数据。强制延迟第二段会损失跨段重叠。实际硬件需要对并发批号和段做槽区绑定，未单列端点映射成本。后续先验证更紧的廉价界和无全批等待的调度，保留原对照。
