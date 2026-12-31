# E018 流式精排实验交接

工作区基线 c58dd196480cca6343c08d92487a59fa3953a584，沿用本地未提交资产。七个注册运行均退出 0。GPU 通过项目原有的 30m.gpu.lock 排他使用。主机为 RTX 4060 Laptop，GPU 基准使用现有项目兼容环境、CUDA runtime 12090、CuPy 13.6.0。生成数据的源文件与输入摘要、GPU 版本、命令、时间及输出摘要见各 run.json。没有安装或更新系统库，没有在真实 H200 或 HBF 上运行。

|运行|用途|
|---|---|
|[slabs-001](results/slabs-001/run.json)|T043 分段介质时钟和占用前缀。源与单测见 [交接](handoff-media.md)|
|[work-001](results/work-001/run.json)|T044 物理页序、逐查询分段引用与重复 ID 对照。详见 [交接](handoff-work.md)|
|[whole-001](results/whole-001/run.json)|T046 不切分 HBF 服务的整批介质时钟|
|[gpu-smoke](results/gpu-smoke/run.json)|T046 42 组、1,708 条真实有序输出冒烟校验|
|[gpu-001](results/gpu-001/run.json)|T046 700 组、34,216 条输出的实机分段核配对验证。B48/64 全量，其他 B 抽样|
|[sim-001](results/sim-001/run.json)|T046 4,019 点含敏感性，主时序去重后 1,898 份，含阶段和每次租用归还记录|
|[control-001](results/control-001/run.json)|T046 整批共用池的 1,810 种阈值与窗口组合，强对照后发现 B48/W2 吞吐略优于流式|

T045 负责[独立复核](verification/review.md)。[本地冒烟复算](verification_local.py) 使用 gpu-smoke 在两个目标上核对静态回放、不同段大小及时序守恒。正式结果仅使用 gpu-001。复现命令、数据表、结论、限制和下一步见 [README](README.md)。分析结果中 whole_pool 及 same_pool_gain 是初始整 MiB 最大池，正式的等容量比较以 [paired.csv](analysis/paired.csv) 为准。

执行中本地镜像供数曾受磁盘负载影响，未计入 HBF 时钟或增量核的 CUDA 计时。微基准的准备墙钟可能受主机系统状态影响，报告给出两倍开销等反事实。实际 HBF 端点是否支持按段申请和发布状态、并发 HBM 写入代价及跨段取消排空仍未由物理硬件验证。没有对每个分段大小执行完整搬运设备原型。不同采样轮次间的最佳值仅为描述性比较。
