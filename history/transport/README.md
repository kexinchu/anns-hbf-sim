# HBF 给出的带宽能否被 GPU 检索消费

T024，2026-12-16 UTC，F130–139。固定于 [OCP HBF High-Level Base Die v0.7.0](https://www.opencompute.org/projects/storage/) 和 [E009](../../experiments/E009_aligned-replica/README.md) 的 LAION 30M 配对轨迹。下文区分接口要求、已有方案、条件推导和设备实测。没有启动 GPU、实际 HBF 或新的存储测试。

**关键限制在传输的两端。** 发送侧必须同时准备足够多的独立物理页，且能按控制器允许的事务粒度提交。接收侧必须以相同速度消费有效返回。单份布局每批返回 271.53 MB，E009 对齐多副本为 161.59 MB。即使 HBF 可在 251 µs 内返回前者，若整批都写入理论接口带宽为 256.032 GB/s 的显存，光写一遍就至少需要 1.061 ms。把写入与 HBF 服务按页重叠，仍受较慢端约束。设计判断应先声明数据最终放在哪、何时能开始打分。

## 硬件边界

**F130　HBF 的读协议。** [规范 §4.2 表 2–4](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=15) 的最高接口档按 16 通道、32 GT/s、每通道 8 B、75% 效率得到 3,072 GB/s。[§5.2.1–5.2.4 表 8，页 38–42](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=38) 规定 AXI over UCIe，主机适配器将描述符翻译成 AXI 信号，AR 传地址、ID 和长度，R 传回 ID、数据、响应状态和最后一拍。不同 ID 可乱序完成，在同一 ID 上保序。主机可以用 ID 将返回匹配到目标槽。表中没有规定 GPU 可直接写入的目标物理地址、NVIDIA 缓存一致性、PCIe 门铃、NVMe SQ/CQ、每次完成多少纳秒或本机达到的落位速率。E011 的队列格式、批提交和信用释放点都需要作为实现参数报告。

**F131　页并发与命令并发。** [§5.3.1–5.3.2，页 56–57](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=56) 写明无突发时取整页要发 64 个不同 ID 的 64 B 读，支持突发才可用连续多拍。相同 bank 内的 sense 有顺序规则，另有两个缓存缓冲区。batch read 是让设备提前调度已收集命令的提示，不能据此算出一次主机门铃替代多少次 AXI 命令。表 8 与 §5.3.2.2 对提示位编号表述不一致，因此这里不指定编码。产品的读事务上限见 [§5.9.1.7，页 68](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=68)，BUCCAP 和 BUCC 的 MOCS 见 [§5.9.2.1–5.9.2.3，页 69–72](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=69)。每通道基底命令队列支持和主机所选的上限因实现而异，表内最高列到 16,384 条。

若每通道一个队列，每条子读各占一个命令信用，且整页所有子读同时在途，16 × 16,384 条信用折合下表。该表只算命令槽位。若先读一个子块触发 sense、后续利用 bank 缓冲补读，或能提前回收子命令信用，应单独重放，不能沿用同一换算。

| 单命令有效数据 | 一页命令数 | 信用折合页数 | 每秒 3,072 GB/s 所需命令 |
|---|---:|---:|---:|
| 64 B | 64 | 4,096 | 480 亿 |
| 256 B | 16 | 16,384 | 120 亿 |
| 512 B | 8 | 32,768 | 60 亿 |
| 4 KiB | 1 | 262,144 | 7.5 亿 |

**F132　怎么接近满带宽。** 项目假设 20 µs 冷读，维持 3,072 GB/s 的最低独立在途量约 15,000 个 4 KiB 页。按 16 个通道平均约 938 页/通道。实际需要考虑同 bank 串行、链路排队、响应落位、命令信用和尾部。QD 512、4,096、20,000 在忽略其余约束时的带宽上界分别约为 104.86、838.86、3,072 GB/s。规范 [§13.1.1 图 47](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=125) 的连续权重案例通过跨通道及 bank 交织取得并行度，ANNS 的稀疏读集要另算同时可发的页和被击中的不同 bank。1,250 个等效读单元/通道、20 µs、全局 20,000 页、按页号取模都是本项目情景。20,000 个页描述符不自动产生 20,000 个并行 sense。

## 控制、落位和先例

| 证据 | 原始工作与位置 | 已解决的部分与本项目差异 |
|---|---|---|
| F133 | [BaM，ASPLOS 2023，§3.1、§3.3、图 2](https://arxiv.org/pdf/2203.04910#page=4) · [CAM，ICDE 2025，§III.B、图 7](https://wangzeke.github.io/doc/cam-ICDE25.pdf#page=6) | BaM 让 GPU 操作存储队列并合并门铃写，轮询和回收完成项。CAM 让 GPU 生成块号并批量通知 CPU 代理，数据直接传入 GPU，异步计算后再等待。代理进度、控制器响应、GPU 轮询占用和每批同步不能由一次设备本地标志写代表。 |
| F134 | [GORIO，2026 预印本，§3.2–3.3](https://arxiv.org/html/2607.04415v1#S3.SS2) · [FlowANN，OSDI 2026，官方摘要](https://www.usenix.org/conference/osdi26/presentation/zhao) | GORIO 的图检索已将页号、目标缓存槽、依赖写入描述符，由主机推进远端 NVMe-oF，GPU 查就绪表恢复任务。FlowANN 通过异步边传输及动态协调与 GPU 计算重叠。仅将生成页请求移到 GPU、给返回指定目标槽或令部分查询先运行已有先例。两者都未给出本模型中 HBF 地址提交的固定延迟。 |
| F135 | [NVIDIA GDS 最佳实践 §2.3.2–2.3.6](https://docs.nvidia.com/gpudirect-storage/best-practices-guide/api-usage.html) · [cuFile 批 API §3.5](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html) · [GPUDirect RDMA §3.7](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html#synchronization-and-memory-ordering) · [CUDA Driver API 的 cuFlushGPUDirectRDMAWrites](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html) | 合适的平台、注册和对齐条件下可以让设备直接写入消费区域，非对齐请求可能使用内部 GPU 中转缓冲。队列完成、设备写入对 GPU 可见、依赖任务能读取是不同事件。跨设备同步须依平台承诺和可见域处理。GPU 同流内的栅栏只能验证本地实现。上述接口是 PCIe 和存储路径的参照，不能证明 HBF 自带相同接口。 |
| F136 | [SPANN，§3.2.2–3.2.3](https://papers.nips.cc/paper_files/paper/2021/file/299dc35e747eb77177d9cea10a802da2-Paper.pdf#page=5) · [FusionANNS，FAST 2025，§3.1–3.2](https://www.usenix.org/system/files/fast25-tian-bing.pdf#page=7) · [ConStore，2026 预印本，§4.2 与 §5](https://arxiv.org/html/2610.21676v1#S4.SS2) · [Ko 等，RETRIEVE 2026，§IV.C、§V](https://research.ece.cornell.edu/retrieve/camera-ready/retrieve26-final50.pdf#page=4) · [HAVEN，§3.1](https://arxiv.org/html/2603.01175v1#S3.SS1) | SPANN 保留边界归属，FusionANNS 已分离多归属 ID 与单份向量并用 PQ 过滤。ConStore 基于候选稳定度和剩余时间做有界预取，按共取关系放置，场景是检索后的文档内容。Ko 已比较 HBF 上 ANNS 路径的并行度和页利用率。HAVEN 把精排下推，省掉原向量返回。值得验证的差异是固定全部逻辑归属时，物理复制预算与接收、命令信用怎样共同决定精确扫描或先过滤的分界。 |

## 本机证据和计算

**F137　把三种带宽分开。** 以下为只读核验和历史值，本轮没有测新带宽。

- 2026-12-16 05:03–05:05 UTC 的本地 Linux 信息显示 i7-12650H，单 NUMA 节点，MemTotal 为 32,589,740 KiB。[Intel 处理器页](https://www.intel.com/content/www/us/en/products/sku/226066/intel-core-i712650h-processor-24m-cache-up-to-4-70-ghz/specifications.html) 列出最多两个通道和 DDR4-3200、DDR5-4800 等选项。当前权限无法读出 DMI，未识别实装内存通道与传输率。双通道各 64 bit 的两种示例峰值为 51.2 和 76.8 GB/s，不能当作本机实测。历史 [1M DRAM 数据](../../experiments/laion-ivf-rabitq/scale256/figure/strong_scale.csv) 的 CPU 本地精排工作点约 8.13 GB/s，含整个查询流程，不能代入连续 DMA 模型。
- 01:00.0 的 GPU 链路由 sysfs 读到最大和当时协商值均为 16 GT/s ×8。按 [Intel PCIe Gen4 编码表](https://cdrdv2-public.intel.com/743835/743835-004.pdf#page=118) 的 128/130 编码，单向理论上限 15.754 GB/s，尚未减事务协议。本机另有两个 NVMe 端点，各自为 8 GT/s ×4 和 16 GT/s ×4。端点同时达到峰值、P2P 路由和 GDS 支持都未验证。不能用本机 PCIe 上限限制假设的 UCIe 直连 HBF。
- [NVIDIA 移动 GPU 规格表](https://www.nvidia.com/en-us/geforce/laptops/compare/) 列出 RTX 4060 Laptop 为 8 GB GDDR6、128 位。[本地历史审计](../../experiments/baselines/ivf-shared-layout-2026-11-18/INGRESS_RESOURCE_AUDIT.md) 记录相同型号显存时钟 8,001 MHz，按 [CUDA 最佳实践 §9.2](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#bandwidth) 的双倍数据率公式，理论为 256.032 GB/s。仅作条件上限，不声称本轮时钟、持续写带宽或 DMA 接收实测。若数据不经过显存而直入片上消费单元，需要给出该单元带宽、缓冲、可见性和验证数值，不能将 256.032 强加给所有架构。

**F138　E009 的逐批约束。** [复算脚本](bounds.py) 读取 [E009 的原始记录](../../experiments/E009_aligned-replica/results/paired-001/raw/batches.npz)。默认 512 个批次，每批 4 条。十进制字节和带宽。下列活跃带宽为物理字节总和除以对应时间总和。

| 量 | 对齐全副本 | 单份 |
|---|---:|---:|
| 每批完整页返回 MB | 161.59 | 271.53 |
| 仅 HBF 模型忙时 GB/s | 1153.94 | 1080.60 |
| E009 总服务时间折合 GB/s | 92.11 | 146.62 |
| 256.032 GB/s 写一遍的最低 ms | 0.631 | 1.061 |
| 若另做一次完整显存拷贝，最低增量 ms | 1.262 | 2.121 |
| 假设经本机 Gen4 ×8 同量单向传输，最低 ms | 10.257 | 17.236 |

对单批总返回字节 V，若落位必须等待 4 KiB 第一页返回，接收能力 B，每页允许与后续返回重叠，接收阶段下界为 `max(原始 HBF 完成时间, 20 µs + 4096/192 GB/s + V/B)`。保留原 GPU 和控制时间并逐批计算，在 256.032 GB/s 下，两条路径的乐观吞吐上界分别为 1,766 和 1,492 QPS。两上界的比值约 84.49%，并不构成实际保留率的数学上界。该计算没有模拟接收反馈和附加命令时间，应以 E011 的逐页模型检验。若落位能在一个页的首拍便开始，需把对应首拍时间纳入该分支。

## 成本和可证伪检验

**F139　用统一完成条件核算。** 在同一批的相同输出被 GPU 确认可读且精排完成时停表。逐项记录以下边界。

1. 路由只计一次。E009 的对齐路径把元数据放在打分阶段，单份放在发布阶段。比较两侧合计。若 E011 重测了同一阶段，应替换 E009 的旧值。控制器若支持连续范围，可以每个列表一个描述符；若只支持按页，增加双方按页提交的对照。以 16 B 提交、8 B 完成、每页一项为例，3,072 GB/s 仅对应的单向记录载荷就有 12 和 6 GB/s，不含队列的本地读回与同步；批门铃次数单独计量。
2. 区分软件等待发布页、控制器已接收命令、正在 sense 的不同 bank、已回到链路末端和对 GPU 可见的页数。按页到达时间更新共享接收端的可用时间，落位完成再释放指定信用。外部设备实际能早释放或独立缓存时，给出缓冲容量和规则。已包含串行写入服务的逐页完成时间不再加一遍整批写入，也不再加完整 HBF 等待。
3. 直接目标槽分支写一次。中转分支若要搬整页，另计一次显存读和写；使用实测 D2D 整体时长时不再叠一份理论折算。只搬有效向量、片上消费、原位精排都是新的数据流，应分别验证地址正确性和有效字节。完成通知须在规定的可见性之后再消费，不能用同流标志的成本代表总线和控制器耗时。
4. 预取以首次因果可见的页号和可分配目标槽为起点。测量未来必需页的覆盖、错误页、重复 sense、每个 bank 的积压、页完成时间与最后一个阻塞打分的页。相同吞吐下若只增加物理 GB/s，不能认定有效利用率提高。比较无预取、已知地址前发、跨批滚动与有未来信息的上限，保留同一容量与在途查询数。
5. 部分复制以全单份为起点，比较等预算随机、共取频率、一份额外拷贝能消掉的完整页数，以及能否移除最慢 bank 的最后一轮。保留同一批候选和 ID，记录新增空间、索引显存、读放大、最慢 bank、写入字节和 P99。若新增副本不能减少每批接收字节，且已在接收端饱和，改善 bank 均衡很难单独挽回端到端吞吐。
6. 对齐和单份原平均服务时长为 Tᵣ、Tₛ，新开销分别为 R、S。维持 90% 的条件是 `S − R/0.90 ≤ Tᵣ/0.90 − Tₛ`。右端在 E009 默认点为 97.31 µs/批，QD 4096 为 41.60 µs/批。若重测整个路径，直接比较新时长并报告分量变化，不能再扣旧预算。若精排按到页分块启动，则用实际依赖的最后完成时间和整批屏障对比，保留占用同一显存端口与 SM 时的争用。

上述文献核查限制在已核实资料，不能排除其他重复工作。所有示例为现有轨迹的理论约束，设备侧提交延迟、真实 DMA、跨设备一致性开销、故障重试、刷新和持久化不在这些数字内。
