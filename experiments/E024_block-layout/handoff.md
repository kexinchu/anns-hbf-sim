# T070 · 块级联合界与页重排交接

2026-12-17 UTC，协调者，仓库 c58dd196480cca6343c08d92487a59fa3953a584。工作区有先前未提交的研究资产。复现时保留运行清单记录的实际版本和外部数据，单凭 Git 版本不能恢复。项目登记见 [PROJECT](../../PROJECT.md)，实验设计和结论见 [README](README.md)。

## 分工与运行
- T067 负责[全库置换和八带索引](handoff-layout.md)，T068 负责[冻结轨迹的独立 CPU 判断](handoff-reference.md)。T069 在[复核目录](verification/review.md)核对静态布局、GPU 判定和重放。协调者负责 GPU、时序、派生分析、图及登记。
- [layout-001](results/layout-001/run.json)、[ref-001](results/ref-001/run.json)、[smoke-001](results/smoke-001/run.json)、[gpu-001](results/gpu-001/run.json)、[sim-001](results/sim-001/run.json) 全部正常退出。以下从仓库根目录执行。每轮实测先以 `python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E024 NEW_ID` 登记一个从未使用的运行 ID，替换历史命令中的输出 ID 以及相应的输入依赖。运行器要求新的空目录。直接复算分析表和图无须重跑原始实验。

```bash
E=experiments/E024_block-layout
.venv/bin/python -B "$E/code/layout.py" layout-001
.venv/bin/python -B "$E/code/reference.py" ref-001 layout-001
bash "$E/code/reserve.sh" smoke-001 gpu layout-001 smoke
bash "$E/code/reserve.sh" gpu-001 gpu layout-001
bash "$E/code/reserve.sh" sim-001 sim gpu-001 layout-001 ref-001
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$E/analysis/report.py" --selection
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$E/analysis/report.py"
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$E/analysis/figure.py"
```

## 版本、资源与校验
GPU 独占锁 build/laion-ivf/scale/data/30m.gpu.lock。预检 42.92 s，正式计时 233.86 s，合计 276.78 s，低于 0.5 小时。RTX 4060 Laptop 8188 MiB，驱动 595.99.02，CUDA 12.9、CuPy 13.6、NumPy 2.5.5，开始时没有其他计算进程，桌面仍可使用显卡。命令均通过项目兼容环境。CPU 构建、参考、重放、核验使用独立文件锁和每项最多两线程。Python 3.12.3、g++ 13.3。约 2.9 GiB 目录空间，无网络。建库中主机读盘一度变慢，未计入 GPU 或 HBF 服务时间。预检首批的 32 段和 CPU 逐一匹配后才开始正式 GPU 计时。

原始 [GPU 观测](results/gpu-001/raw/timing.csv)按模式、批、段记录七次交错采样。全轨迹 32 批 × 16 配置 × 2 段。每个布局独立排序后重新装入真实向量，成对批重用镜像，正式时钟仍按原顺序分两遍运行。分段按实际发出的保留页序、范围和评分长度重放。E023 的 [控制器](../E023_page-prune/code/gate.cpp)两段无门控，E022 [账单](../E022_fused-pairs/results/parallel-001/raw/bills.csv)作锚。旧布局无剪枝排名键另与 [E023 已交叉核验的 GPU 轨迹](../E023_page-prune/results/gpu-001/raw/trace.npz)直接比较。重放结果保留全量 [46 点](results/sim-001/raw/grid.csv)、[2,944 行费用](results/sim-001/raw/bills.csv)及[时间线](results/sim-001/raw/timeline.npz)。

T069 初稿涉及旧页成员排序、冻结种子及派生表字段的校验问题，旧脚本留在 [history](verification/history)，校正后重新验证。各正式结果均未修改。ref-001 中 unique_queries 为每遍数据记录数，实际逐位不同向量 1023 个。仅对两条重复记录关闭剪枝的反事实不进入性能时钟。

## 结论与限制
H033 达成，真实布局贡献最多约 1.08 页/查。H034 未达，最优重排剪枝比仅并行分段 QPS 低 1.74%，实际有效带宽低 1.86%。保持 G3，沿用原对照。判定元数据按全库计费，标定只载入活跃列表片段，设备缓存行为仍需在目标上检查。GPU 测量和 H200 + HBF 条件重放不可混为目标设备实测。下一步优先离线检验共享判断能否显著扩大每次可排除的候选集。
