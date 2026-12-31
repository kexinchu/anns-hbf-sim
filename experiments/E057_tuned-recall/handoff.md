# E057 交接

T208–212，H087。工作目录为仓库根。按[每次运行的命令](analysis/runs.csv)和各自的 raw/source 恢复当时版本。所有结果均留存在 results 下。重新执行须分配新编号并切换对应的上游路径。单次启动器 code/record.py 在锁内执行，末尾追加本次绝对输出目录。GPU 锁为 build/laion-ivf/scale/data/30m.gpu.lock，使用本机已有驱动库，具体路径在对应 run.json。未改系统驱动。核验只需本地输入和归档，无需重新标定 GPU。

1. BANG 的 bang-001 依据逐轮父节点重新分批，bang-002 做专门复核。lists-001 与 lists-002 导出列表主网格和容量边界。gpu-001 采集图阶段计时，cagra-001 重建图访问。
2. ivf-scan-001 重新追踪冷页。ivf-cal-001 至 003 因原生分配池上限终止，保留日志，未取其计时。ivf-cal-004 完成 79 种形状的 948 次无探针测量、474 个 Nsight 窗口。ivf-memory-001 逐形状重开句柄测量 18 个工作区，ivf-001 导出两种适配器。详见[分段计费与不确定性](analysis/ivf.md)。
3. 18 次 clock 任务在独立 CPU 锁内对不同配置运行同一版 E047 可执行程序。时钟程序及费用表均核对 SHA-256。clock-b 是 BANG，clock-c 是图遍历，clock-l 和 clock-s 是列表主网格及补测，clock-i 是两种 IVF 路径。超容量点不生成设备时间。aggregate-001 保留失败、可行及入选点，输出 8 张表。
4. figures-001 的标题与图例重叠。figures-002 修正图例位置和图形标记。已检查三幅图渲染效果，按指定路径同时发布 PDF 与配套 PNG，旧图文件与 E055 首次出图一致。code/index_runs.py 核验原始文件、汇总和图件摘要并写入运行索引。

下一步若用于论文，需明确校准得到的应用时间、BANG 固定批宽、CAGRA 适配器范围以及 IVF 尾批。可用独立查询复验已选参数，测量完整数据移动和真实组批延迟。本次没有扩展到这些负载。

2026-12-28 补充[绘图包](../../paper/figures/recall-qps/README.md)。以 point 对齐 points.csv 和 frontier.csv，保留 114 行及 98 个前沿标记。解包后测试三种版式和三种横轴范围，original 的三张 PNG 均与 figures-002 逐字节一致。在临时目录用论文样式编译单栏插图示例通过。下一步可修改 plot.py 顶部样式后重新出图。未改实验原件、论文正文或主 PDF。

2026-12-28 T213。作者当前单栏 PDF 仅含五种方法。旧跨栏版本在 [S135 归档](../../paper/figures/recall-qps.zip) 的 recall-qps/recall-qps-wide.pdf，实验索引改为引用现有归档。实验的原始六方法记录继续保留。
