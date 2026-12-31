# T012 · E006 交接

实施者 adaptive_budget，仓库 c58dd196480cca6343c08d92487a59fa3953a584。仅写本目录。SPTAG 6529a77c3875d325d55e6812f57ab5dd6116e49a，原生 SearchIndex 第 162–168 行。运行 grid-001 使用同一 p64 排名、独立 256 条校准与两遍 1,024 条测试，1 线程 CPU。见 [README](README.md) 的原始命令、[run.json](results/grid-001/run.json) 的版本和 [配置](configs/grid.json)。

- CLI 建立 grid-001 及 code/run.py grid-001 均退出 0。第一次 analysis/compare.py grid-001 对压缩 NPZ 重复解压，表格已生成而前沿计算缓慢。手动中止自己的分析进程并改为一次读入矩阵，复跑退出 0。前后表格 SHA-256 均为 c34b9e8e3805f9874109efb6f2b9d13f94881a7c871114e2eddfed95acdc9ba9。原始运行记录保持原样。非严格结构检查通过。
- F060–062 均属推导。原生 1.464 × 35 的校准点在新查询覆盖为 94.600%，低于目标。事后 95% 最省页 1.418 × 40，每查询 8,735.44 页。冻结策略 95.215% 与 7,568.48 页，相对该强对照节省 13.36%。严格同覆盖 95.215% 得到 1.405 × 44，冻结策略相对节省 17.38%。网格只量化给定路由的读量，不能说明全系统速度。
- T013 协调者独立审阅冻结输入、真正达标点、批内共享和一次校准过程。审阅后登记 verification 并执行 CLI validate . --experiment E006 --strict。
