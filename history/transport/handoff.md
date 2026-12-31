# T024 交接

2026-12-16 UTC，source_scout。工作区基准 c58dd196480cca6343c08d92487a59fa3953a584。交付 [F130–139 核查](README.md) 及 [E009 理论上限复算](bounds.py)。本次无 GPU 工作、无新增硬件时延采样、无外部脚本执行。

- 核查 OCP HBF v0.7.0 的 AXI、Host Read、CAP、BUCCAP、BUCC、跨通道示例，原始论文、NVIDIA GDS、CUDA 和 Intel 产品文档。URL 与章节见综述。NVIDIA 文档的总入口只显示导言，已转至 API 及最佳实践正文验证。文章里的 GORIO、ConStore、HAVEN 采用预印本，只作先例。没有将第三方时钟外推为本地实测。
- 利用 lscpu、lspci -nn、/proc/meminfo 及 /sys/bus/pci/devices/0000:01:00.0、02:00.0、03:00.0 的 max_link_speed、max_link_width、current_link_speed、current_link_width 核实主机和链路。DMI 表不可读，EDAC 未提供内存条条目。无特权提权。实际系统内存频率、通道、有效带宽未知。GPU 显存频率取历史只读审计作为情景。
- 仓库根目录执行 `env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B history/transport/bounds.py` 退出 0，核对 E009 正式记录哈希与同一有序答案。另用 Python 核查 F130 到 F139 和全部本地链接，退出 0。
- 区分软件请求、设备命令、介质页、可消费槽位。接收按页与链路并发处理，不能累加两次。维持 90% 的新增开销比较量为单份增量减去全副本增量除以 0.90。预取和部分复制优先看实际少等多少，以及是否降低接收字节。
- T025 将在 E011 独立审查提交、通知、落位和模型的实现，能检验本机原型的成本。未来推进到硬件结论仍需确定产品 MOCS、事务尺寸、跨设备完成与真实 DMA 路径。项目元数据由协调者维护。
