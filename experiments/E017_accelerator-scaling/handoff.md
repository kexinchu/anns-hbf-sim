# E017 交接

- T039 在 [hardware.md](hardware.md) 记录官方硬件依据和模型边界。T040 在 [handoff-media.md](handoff-media.md) 记录介质时钟、分支等价性与复现命令。T041 在 [verification/review.md](verification/review.md) 复核标定和首轮。T040 另对协调者新增的逐页写入积分作[独立复核](verification/ticks_review.md)。
- T042 在提交 c58dd196480cca6343c08d92487a59fa3953a584 的工作区执行，沿用未提交的项目资产，实际使用的代码校验和以各 run.json 为准。实机使用 RTX 4060 Laptop GPU、项目的 595.99.02 兼容库和 Nsight Systems 2026.5.2。没有 H200 实测，没有物理 HBF。所有 GPU 任务通过 build/laion-ivf/scale/data/30m.gpu.lock 顺序执行。CPU 重放至多两线程。
- [首次探测](results/probe-001/run.json) 在加载插桩模块前失败，未产生有效性能数据。补齐生成模块后，[探测](results/probe-002/run.json)、[标定 1](results/profile-001/run.json)、[标定 2](results/profile-002/run.json)、[介质时钟](results/cache-001/run.json) 和[窗口预留模型](results/sweep-001/run.json) 均退出 0。前两次实机标定每次各覆盖 62 个批次，逐批验证有序输出。首轮模拟重现原 E016 所有 158 个主点。所有原始注册目录保留。
- 模型只加速可归因的 CUDA 部分。距离核因访问不规则，热载荷对照给出缓存敏感性，不能当成真实热集命中率。CAGRA 参数生成、主机整理、D2H、同步、其他未识别的时间与 GPU 峰值缺乏线性关系，单独保留。特意保留同一点对这些假设的敏感性。
- [逐页时序](results/ticks-001/run.json) 追加 HBF 写流量占用的区间积分，同时增强设备与主机减半的对照。复现命令、结果及后续建议见 [README](README.md)。生成图表使用项目已有的绘图库和 Noto 字体，不需要额外安装依赖。直接查看 [PDF](figures/h200.pdf) 或 [全部 158 个主点](analysis/primary.csv)。
