# T019 · E009 交接

2026-12-16 UTC，协调者。实验目录内保存配置、源文件、[归档命令、工作区指纹及环境](results/paired-001/run.json)、[阶段时间](analysis/components.csv)、[服务结果](analysis/service.csv) 与[步骤](README.md)。GPU 文件锁下正式运行约 68 秒，峰值采样 3.118 GiB。smoke-001 与 paired-001 退出 0，复算分析退出 0。哈希基于本轮工作区，含已有未提交依赖。外部数据仅在本机保留。

按 1024 B 对齐副本为对照，单份组合吞吐保留 94.73%，P99 增 0.162 ms。 T020 source_scout [复核通过](verification/review.md)。适用范围为归档头路由、实测打分与模拟介质。须单独验证真实控制器开销，避免把容量变化解释为提速。
