# OCP 整块重写与原导出槽迁移的独立核验

同一套 HBF 模拟器可把逻辑数据从一个导出块复制到另一个导出块，并在成功后切换主机映射。OCP §5.7 描述的块数据刷新则从报告地址算出原导出块的第 0 页，依次把数据写至该块的最后一页。本检查用 OCP 给出的地址计算方法与实际完成的 NAND 程序事件比对，分别验证写入地址及页数。源数据可来自备份，规范给定的目标写入序列本身不足以确定源块读取数。[OCP §5.7，第 63 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=63) · [§11.5.1.4，第 119 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=119)

## 何时刷新、谁来做、按什么计数

- §4.4 将每个块的页读计数交给 Base die。§5.3.1 规定按 64 B 传输，完整 4 KiB 可使用多个命令或产品支持的突发读取；它还区分命中页缓冲和需要在 Core die 发起感测的读取。§4.6 规定 Base die 到 Core die 的最小数据单元是 4 KiB。§11.5 的 X 针对物理 NAND 块，数值由产品提供，主机可以用 CSR 检查块读数；v0.7.0 没有规定缓存命中或每一次内部重试怎样更新面向主机的计数，也没有为每块 X 给出固定 MMIO 偏移。现行服务采用每次真实 `sense-issue` 记一的物理模型。独立实测在同一页连续读 64 个不同的 64 B 扇区，全部载荷正确，面对 X=8 仅计一次物理感测，零次刷新。[§4.4，第 19 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=19) · [§4.6，第 23 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=23) · [§5.3.1，第 56–57 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=56) · [§11.5，第 118 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118)
- 表 33 规定通电、85°C 的 24 小时保持基准，§9.1 的主题是工作结温；§11.5 要求产品公布通电及断电的保持期，由主机安排刷新。主机可以安排维护窗，也可与前台工作同时进行，此时须错开同一 die 的刷新和读。§11.5 没有规定全库定期逐页读巡检、固定计时器算法或必须产生 ECC 告警才可重写。表 9 给出日志、区域重映射、容量等管理命令，没有单独的数据刷新管理操作码；§5.7 的操作通过向计算出的各 DLU 发写请求完成。§5.4.1 的第 0 页写触发内部自动擦除。这些章节足以区分主机逻辑重写与设备自治搬移。[表 33，第 106 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=106) · [管理命令，第 43 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=43) · [主机写，第 58 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=58)
- 表 12 中 CECC 状态 0x5 返回有效数据，UECC 状态 0x4 返回无效数据，两者的附加信息 1/2 分别区分读数高于阈值和读数仍在阈值内的块健康问题。块退役使用另一状态 0x8，可报告块、bank、die 或通道范围。0x14C REDCAP 仅报告端口容量是否已缩减，实际每块可用位图由 CSR/ADMIN 0x0A、类型 0 返回，偏移单位 64 B、每比特一块、1 表示不可用。规范要求主机初始化或上电后读取。已有容量测试覆盖运行中收到 0x8/块级信息并隔离导出槽，归档已明确记录掉电后 CSR 恢复和更大粒度的限制。[表 12，第 59–60 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=59) · [§5.2.4.7，第 50–51 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=50) · [§5.9.2.19，第 76 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=76) · [已有退役验证](../hbf-ftl-extended/README.md)

## 写入地址和页数

检查独立于任何整块重写功能实现。选择每个 4 KiB 在通道间轮转的布局，共 16 通道、每通道 1 die、16 bank、每块 256 页。用全局页 66,357 内第 2 个 64 B 扇区触发一次真实 CECC 返回。由所选条带和 §5.7 算得源位于通道 5、bank 3、块 1。原块的通道内 DLU 为 4,099、4,115、…、8,179，对应全局页 65,589、65,845、…、130,869。程序检查全部 256 个地址，也按所用几何独立计算另一导出槽的地址。三次模拟均在无隐藏坏块时进行，因此可由物理 NAND 坐标无歧义地核对导出地址。对 LAION 两通道两 die 的归档则按其各自的条带和通道数重新计算。[§4.6 的通道内映射](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=22) · [§5.7 的局部地址序列](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=63) · [独立程序](check.py)

下表来自旧搬移策略的三次原生运行。同一逻辑读收到状态 0x5/原因 2，随后读取相同四页，全程 16,448 B 与外部真值一致。三个映像的前四页内容相同，其余已安装页显式填零。各自在导出备用槽的第 0 页起顺序重写，并在最后成功写响应后发布，原导出块的写入数均为零。每次只有一次目标自动擦除，维护时间采用 START 至 COMMIT 的模拟时钟。

| 源已安装页 | 实际写目标页偏移 | 完成写页数 | 对照整块页数 | 维护时间（ms） |
|---:|---|---:|---:|---:|
| 4 | 0–3 | 4 | 256 | 2.314026 |
| 232 | 0–231 | 232 | 256 | 20.211884 |
| 256 | 0–255 | 256 | 256 | 22.095869 |

从 232 页到 256 页，这种同一搬移策略多花 1.883985 ms。改变已安装页会同时改变实际复制读和目标程序数；这三次实跑只量化本策略的占用长度效应。备份来源、原址擦写、是否阻塞其他请求都会影响另一种主机策略的端到端时间。[逐次计数、映射与时序](result.json)

## 已有实际查询受影响的部分

下表把归档中每次已提交的迁移都按 256 个目标写重新计数。它固定迁移次数，比较写入长度；原地址重写与换槽的目的地址仍有差异。没有用页数线性修正查询 P99、预警提前量或实际物理感测数。

| 归档 | 提交次数 | 已编程页 | 同次数整块写页 | 差额 |
|---|---:|---:|---:|---:|
| SIFT128 IVF，X336，任一顺序/栈数 | 15 | 3,840 | 3,840 | 0 |
| SIFT128 Graph，X336，正序任一栈数 | 823 | 204,192 | 210,688 | 6,496 |
| SIFT128 Graph，X336，逆序单栈 | 825 | 204,703 | 211,200 | 6,497 |
| LAION 完整语料 q0，线性字线图 | 40 | 10,117 | 10,240 | 123 |
| LAION 稀疏快照 q0，IVF 细网格有界保持 | 3 | 197 | 768 | 571 |
| LAION 稀疏快照 q0，图细网格有界保持 | 9 | 1,549 | 2,304 | 755 |

- SIFT 正序、逆序的 Graph 分别至少有 32、24 条查询可以直接归因于前缀较短，这些查询的两个边界均没有进行中的迁移。另有 51、58 个查询窗口与迁移端点交叉，程序没有对其逐条归因。所有 X0 组都没有触发迁移。已单列可归因的查询 ID 和逐查询页差。[SIFT 整组归档](../sift-hbf-service-distribution/README.md)
- LAION 稀疏保持快照的两次额外老化刷新，在两个算法中都是总计 10 页，对应整块目标写总计 512 页。原有热轨迹、保持余量和提前量阈值均与原工作量相绑定。LAION 完整库的字线线性图中仅全局块首页 491525 较短，实际成功编程 133 页。反序图、IVF 字线工况、两个 CECC 工况和所查 LAION 开放到达工况的所有已完成刷新都写满 256 页。[保持快照](../laion-retention-transient/README.md) · [字线对照](../laion-wordline/README.md) · [CECC 回放](../laion-cecc/README.md) · [开放到达回放](../laion-query-arrivals/README.md)

从仓库根目录运行 `python3 calibration/hbf-ocp-rewrite-oracle/check.py`。程序固定旧服务二进制 `be035291` 和官方 PDF 的 SHA-256，三次搬移和一次缓存读均重新执行；随后读取 SIFT、LAION 归档，并逐个解析 LAION 字线工况的实际程序完成地址。完整 JSON 保留所有数值和适用范围。
