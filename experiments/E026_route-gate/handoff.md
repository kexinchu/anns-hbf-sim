# T077 · 路由后按需判定

2026-12-17 UTC，协调者。基于 c58dd196480cca6343c08d92487a59fa3953a584 与各归档哈希锁定的工作树。原始研究目录在 Git 之外也有既存数据，复现需保留工作树和清单所列的输入。项目登记见 [PROJECT](../../PROJECT.md)。实验、分析和结论见 [README](README.md)。

## 执行范围

T075 由 oracle26 负责[前缀截断与整列表的理想上限](handoff-oracle.md)。T076 由 review26 执行[独立复核](handoff-review.md)。T077 负责路由阈值分支、区间二分、物理并集和静态第十半径补充检查，以及汇总与项目登记。

[route-001](results/route-001/run.json)、[oracle-001](results/oracle-001/run.json)、[oracle-002](results/oracle-002/run.json)、[tighten-001](results/tighten-001/run.json) 均退出 0。归档约 2 MiB。只用 CPU，Python 3.12.3、NumPy 2.4.3、g++ 13.3。本轮使用 /tmp/anns-e026-route.lock、/tmp/anns-e026-tighten.lock、/tmp/anns-e026-oracle.lock 和 /tmp/anns-e026-review.lock，单任务最多两线程，无外部网络。复核脚本有三次 NumPy 类型转换错误，已保存[原稿和错误日志](verification/history)，修正后原始数据和全部表格均通过。[核验结果](verification/review.md)说明了范围。

## 复现命令

从仓库根目录执行。以下为历史命令。再次采集时先执行 `python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E026 NEW_ID`，每次使用新 ID，保留原始目录。汇总程序默认读取本轮四次归档。

```bash
E=experiments/E026_route-gate
.venv/bin/python -B "$E/code/route.py" route-001
.venv/bin/python -B "$E/code/oracle.py" oracle-001
.venv/bin/python -B "$E/code/oracle_ceiling.py" oracle-002
.venv/bin/python -B "$E/code/tighten.py" tighten-001
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$E/analysis/report.py"
```

## 后续

H037 成立，H038 未通过，G3 保留。统计结果来自固定轨迹。未修改在线 GPU 搜索程序，也未预测 QPS。下一步可先离线测用少量带上界的候选压缩码提前估计第十名的改善幅度，只有能覆盖建队列、调度和列表筛选成本时再实现 GPU 版本。不得在第一次发页前使用精排结果计算的阈值。
