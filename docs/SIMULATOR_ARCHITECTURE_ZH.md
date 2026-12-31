# GPU–HBM–HBF ANNS：框架、设计与证据边界

**2026-12-24 更新。** [E040](../experiments/E040_sg3-sustain/README.md) 在同一 SG3 详细读入口增加可选并行度、发令和接收限制。GPU 负责[引用、候选和版本](../src/gpu_maintenance.hpp)。[维护重放](../src/sg3_refresh.hpp)在组发布时冻结地址，按实测增量计价，在同 die 排空已发读后执行复制并共用 Core。只有完整目标和旧版零引用才允许回收。GPU 使用记录的事件顺序和真实媒体复核迁写。该入口限定为每 die 一项任务，预设 8 MiB 同条带群组，未做多窗口长期稳态证明。

**2026-12-24 更新。** [E039](../experiments/E039_gpu-ftl-sg3/README.md) 增加 GPU 只读映射、命令和完成队列。SG3 只读 FTL、通用详细读与 ANNS 共用[设备描述和地址转换](../src/sg3_profile.hpp)。公开的每通道 16 个 bank 与内部 128 个 plane 位置分别编码。末拍、接收确认和评分分别释放读 ID、页信用和槽。原 rolling 动态维护配置保留。[接口与适用边界](../experiments/E039_gpu-ftl-sg3/code/README.md)

**2026-12-23 更新。** 全局 HBF 时序采用同一 EventLab Host/Device 内核。[E036](../experiments/E036_detailed-hbf-p0/README.md)跟踪页内范围从准入、64 B 命令或可选 burst、bank 感测、有限 Core 搬运到最后一拍交付。图搜索与滚动页服务是同一内核的不同调用方，适用配置各自验收。驻留 GPU 研究、独立裁判和 [ANNS 快速计时 Example](../examples/anns-fast/README.md)不提供新的 HBF 硬件预测。下文保留 12 月 3 日的架构快照。

整理日期：2026-12-03。依据当前工作树源码与已保存验收档案；本次没有重跑实验或核验 GitHub CI。Git HEAD 为 `ea763b7`，但本文涉及大量尚未提交的工作树实现，不能把 HEAD 当作全部代码的可复现版本；具体实验以证据目录的源码快照和哈希为准。

## 1. 用一句话介绍

我们搭建的是一个**面向分层存储图搜索的研究平台**：用真实 CUDA 搜索验证算法与数据正确性，用离散事件模型表示 HBF 协议和有限资源，用独立参考与实机探针检查实现及模型假设。

研究问题是：当图及完整向量不能全部驻留 GPU 时，页面布局、常驻压缩路由与块内扩展如何改变搜索依赖、页面读取和额外计算？我们希望最终预测硬件延迟，但目前尚未通过足以支持 HBM/HBF 性能结论的校准。

**当前可用性：功能与工作量分析可用；同平台原型软件延迟可测；目标 HBM/HBF 硬件延迟预测未验收。**

## 2. 框架图：三条执行路径，不能误画成一条已校准流水线

```mermaid
flowchart TB
    I["冻结输入：同一张图、查询、GT、布局、PQ 与配置"]
    I --> P["协议与生命周期验证\nEventLab Host / Device + 页面服务"]
    I --> G["真实 CUDA 搜索\n全驻留 B2 / 分页 PQ device-v1"]
    G --> T["搜索轨迹与地址适配\nfrontier、访问地址、工作量"]
    T --> M["时序研究模型\nLiveEngine：发射、缓存、CTA 与依赖"]
    P --> H["有限 Core、媒体与 HBM 适配器\n命令完成、frame 可见性与回收"]
    P -. "已有版本的 FETCH / CONSUME 桥接" .-> G
    R["独立 CPU 参考、解析不变量、负向测试"] --> P
    R --> G
    R --> M
    A["A6000 实测与冻结盲测"] --> M
    H --> E["事件轨迹、资源计数、模拟时间"]
    G --> O["Recall、rounds、页面流量、CUDA 与软件 E2E"]
    M --> E
```

虚线表示已有特定版本的功能桥接，**不表示最新分页 CUDA 控制器已经与所有协议、故障、HBM 和缓存模型共同验收**。目前最新分页延迟实验直接从 host sidecar 提供页面，没有在计时中运行完整 EventLab 链路。

三条路径的职责分别是：

| 路径 | 主要入口 | 回答的问题 | 不能由它直接证明 |
|---|---|---|---|
| 协议/资源功能闭环 | `src/anns_loop.cpp` 的多个构建目标；`src/graph_page_server.cpp`；各协议 probe | 命令是否正确接收、排队、完成；数据何时可见；资源是否正确回收 | 实际器件带宽与端到端 QPS |
| 真实 CUDA 搜索 | `gpu/resident_fused.cu`；`gpu/block_pq_device.{py,cu}` | 实际距离、选点和结果是否正确；真实软件实现成本是什么 | A6000 GDDR6 结果等同 HBM/HBF |
| 地址级时序模型 | `scripts/research_anns_acceptance.py --protocol ...live-v1...` → `gpu/anns_live.py` | 地址访问、缓存干扰、依赖与多 CTA 资源状态如何相互影响 | 已经准确预测整个 GPU 内存系统 |

`live-v1` 是轨迹驱动的地址级模型，不是让真实 GPU kernel 在模拟器时钟内逐指令执行。不同算法产生不同访问轨迹时，必须重新生成轨迹；不能只替换一个平均带宽数字。

## 3. 模块划分：复用了什么，自己补了什么

| 层次 | 设计职责 | 代码与实现边界 |
|---|---|---|
| 实验合同 | 冻结图、查询、fit/validation、布局、参数、时间口径和源码 | `calibration/`、`gpu/evidence/`；未知容量使用 null，不能默认为无限 |
| ANNS 算法 | graph traversal、beam、visited、frontier、PQ 路由、精确距离与 Top-10 | `block_pq.py` 为 CPU 参考；`block_pq_device.cu` 为设备实现。使用 CAGRA 构造的图，但搜索 kernel 是自定义实现 |
| 页面管理 | 版本、有限 frame、消费许可、脏页写回、迟到 ACK、失效与资源回收 | `versioned_pages.hpp`、`eventlab_page_writeback.hpp`、`eventlab_page_group.hpp`；完整故障能力存在于专门功能路径，不应归给最新只读 benchmark |
| HBF 命令与媒体 | Host 拆分、地址映射、Device 准入、read/write/erase、组装、队列、cache、sense/program、响应 | 固定版本 EventLab + `prepare_eventlab.py` 构建 overlay；有限 Core 等扩展不直接改 vendor |
| HBM 功能后端 | burst 拆分、有限准入、PC 并行、bank 调度和完成依赖 | HBXim 后端、`online_hbm.hpp`、`bank_hbm.hpp`、`bank_adapter.hpp`，按实验选择，不是一个可混写的统一控制器 |
| GPU 缓存/并发时序 | CTA 准入、每 SM 发射、L1/L2、在途合并、依赖流和完成事件 | `anns_live.py`；载荷必须给地址，不接受预先算好的服务时间替代访问过程 |
| 校验 | 独立协议参考、标量距离/ADC、逐步差分、错误注入、memcheck、外部测量 | `tests/`、`scripts/*acceptance*` 与原始证据目录；按机制和配置说明通过范围 |

EventLab 提供 HBF 协议和事件实现，HBXim/HBFSim 的 HBM 代码参与主路径构建。SlugLab 固定版本的原生 MQSim 适配器和 EQ3 维护后端均已单独构建运行，分别用于前台媒体时序和程序失败后的跨实现对照。两套对照通过各自的接口提交工作。[版本清单](../pins.json) · [原生前台对照](../calibration/slug-hbf-anns/README.md) · [原生维护对照](../calibration/slug-hbf-maintenance/README.md)

### HBM 的三个名字必须讲清楚

- **HBXim 单 burst 后端 / OnlineHbm**：在线适配器有限准入，每 PC 一个 burst 在途，不同 PC 可以并行。`graph_page_server` 当前使用这一分支。
- **BankHbm + BankAdapter**：已接入 `anns_loop_bank` 功能闭环，按 cycle 调度；四 bank、单 PC、1 KiB row、1 ns cycle 是合成配置。适配器明确拒绝开启未实现的 refresh。不能说它已经校准为目标 HBM 控制器。
- **LiveEngine 的 GPU 缓存/服务模型**：解释 GPU sector 访问与 CTA 争用；不是上述 bank 控制器的完整替代，也没有自动把每个 sector 发到该 HBM 后端。

README 早期“bank 模块尚未接入”的段落描述的是历史阶段；后续已有功能接入。反过来，功能接入也不能被扩大为“最新 SIFT1M 分页路径已经采用完整 bank 时序模型”。

## 4. 当前分页图搜索到底怎样运行

以最近的 SIFT1M/PQ 实验为例：

1. **冻结图与布局。** 1M 个 128 维向量、每节点 32 个邻居；重排只改变物理位置，不改变逻辑节点 ID 和图边。使用同一官方查询/GT。
2. **页面格式。** 每节点 512 B FP32 向量 + 128 B 邻接表；每个 4 KiB 页面装 6 个完整节点，剩余 256 B padding。最后一页按实际节点数处理。
3. **常驻状态。** 16-byte/node PQ codes、逻辑/物理映射、候选与搜索状态驻留 GPU。只有 8 个页面 frame 驻留；host backing 是 HBF 页面的软件替身。
4. **GPU 选下一目标。** 按 `(PQ ADC, logical ID)` 排序，选择候选池中最近的未展开节点；主机仅取得缺页请求。
5. **取得页面。** 查软件 LRU；miss 时将完整 4 KiB 页面上传空闲/可替换 frame。当前快速路径利用同一 CUDA stream 和完成 mailbox 保证使用结束后才复用 frame；不能将它说成已启用全部版本化故障恢复机制。
6. **比较策略。** k0 强基线只扩展目标；k1 对同页未展开节点计算精确距离，再选最多一个额外节点展开。完全块扩展另有 k5 对照。剪掉的节点不自动进入最终 Top-10。
7. **GPU 更新状态。** 读取 frontier 的邻居，计算新候选 PQ ADC，去重、更新 expanded、排序截取 beam，并维护已展开节点的精确 Top-10。
8. **结束与记录。** 无可扩展候选或达到冻结预算后输出结果；记录 Recall、展开节点数、依赖批次、页面数、精确距离/PQ 次数以及计时。

内存预算不能只写“8×4 KiB”：当前 1M 配置另有约 16 MB codes、8 MB 映射、17 MB 每节点搜索状态，以及 LUT/候选池等；CUDA context、allocator reserve 和调试轨迹另列。8 frames 是**页面载荷预算**。

**Round 的定义固定为展开一个节点并处理其全部邻居。** 一次 kernel 扩展两个节点是两个 rounds、一个依赖批次；不能通过换统计名称制造 round 改善。

## 5. 时间模型与资源计费

必须同时区分四种时间：

| 时间 | 含义 | 可支持的结论 |
|---|---|---|
| 模拟器运行墙钟 | Python/C++、事件循环、IPC、日志等花了多久 | 工具效率 |
| 真实软件 E2E | 本次查询启动至主机拿到结果，含规定范围内同步与拷贝 | 同平台实现对比 |
| CUDA 区间 | 设备实际执行区间，可能含访存及设备调度 | 该实现、该设备的阶段成本 |
| 模型事件时间 | 在声明资源与时序参数下算出的完成时刻 | 给定假设下的预测；校准前不能冒充实测 |

事件模型遵守“准入 → 资源可用 → 服务 → 完成 → 下游可见”。排队等待不能遗漏；每一资源服务只计费一次；不同资源能否重叠要有明确规则。缓存 miss 的 fill 发生在完成时，不能在发射时就让后续请求命中。

已有 `FETCH/CONSUME` 桥接版本用 `max(HBM_read_end, CUDA_end)` 避免重复加上包含 GDDR6 访问的 CUDA 时间。这只是显式重叠假设，存在掩盖 HBM 成本的风险；它不是当前已校准的统一答案。后续地址模型把 payload 和 non-payload 分开，但非载荷控制流量、共享 L2 吞吐和真实在途容量仍有缺口。

目前 `LiveEngine` 的完全相联 LRU、跨 SM sector 合并、每 SM 计算队列、placement 都需要作为假设公开。`physical_outstanding_sector_capacity` 与 `shared_L2_bandwidth` 仍为 null。不得依据一条曲线饱和反推唯一硬件容量。

## 6. 正确性证据分层：不要用测试总数代替可信度

| 证据层 | 已有例子 | 能证明到哪里 |
|---|---|---|
| 独立参考 | Python 逐命令协议参考不导入 EventLab 状态；独立标量 ADC/距离；list-cache/FIFO 参考 | 所声明协议子集或局部机制在给定输入上的行为正确 |
| 实现差分 | CPU 与 CUDA 的 frontier、候选池顺序、距离、计数和答案比较 | 优化保持冻结搜索语义；共同假设仍可能有错 |
| 不变量与负例 | credit/字节守恒、一次完成、禁止提前可见、拒绝旧 ACK、非法输入/故意数据破坏、memcheck | 检查器确实能发现所注入错误；不代表所有故障穷尽 |
| 外部校准 | A6000 实测与独立缓存/并发盲测；论文曲线审查 | 只有同配置、同时间口径且通过门槛时才能说明预测准确 |

当前重要证据快照：

- 最新分页 GPU 控制器：36 个合成配置逐步差分；192 个真实查询/配置参考对照；16 份完整 held-out 轨迹；1152 次正式执行的结果与计数通过检查；memcheck 0 errors。
- 地址模型：局部 issue 与 cache 各 200 个独立参考用例、7 个非法输入测试通过；历史 ANNS 档案五档 beam 回归通过。
- **外部机制时序仍失败**：首轮/热缓存 12 组仅 2 组通过；多 CTA 反例预测低估约 29.1%。对 354 个盲测配置采集到数据不等于完成了 354 点预测验收；该争用数值只覆盖一个反例。
- CTest 的构建类型、开关与工作负载范围在文末的验收记录列出。CUDA 实机盲测另有独立的通过条件。

最近软件对比的正确表述：同图、同 96 查询、同 beam256、三次交错重复，k0/k1 Recall 为 99.583%/99.688%，平均 E2E 为 25.80/22.67 ms。剪枝的软件延迟降低约 12.1%，但 rounds 从 260.16 增至 440.13；依赖批次从 260.16 降至 220.06，页面从 249.05 降至 218.09。**这是原型实现内的收益，不是 HBF 实机加速。**

## 7. OCP、HAVEN 和真实硬件各自扮演什么角色

常规读、逐页编程、刷新、可靠性和主机接口均按条款核查，文末另列本次重读的 v0.7.0 条款与可执行证据。

- **OCP**：用于约束命令、访问粒度、状态与资源行为，检验声明的 normal-read 子集；不能用来自动得到媒体延迟、Core 仲裁或 GPU cache 参数。
- **已有协议功能**：命令准入/响应、写入组装、cache、有限 Core、地址映射、多通道完成聚合，以及 reset/错误恢复的特定功能测试已存在。完整 DeviceDriver reset 验证比独立端点更进一步，但仍只覆盖已测交错。
- **尚未闭合的产品符合性**：完整 AXI 字段到内部 ID/order group 的映射、Regular/Batch 歧义处理、完整 UCIe flit/CRC/握手/retry、真实电气/PHY 等。内部页面 generation/token 是生命周期信息，不能被当成真实链路自带的旧包身份标签。
- **HAVEN**：可作为外部研究设计与曲线对齐目标；它的近存 MAC/sorter 路径不同于把页面搬到 GPU 上计算的路径。媒体模型输入、轨迹和原始数据不足，尚未完成同口径外部曲线复现。不能把两种部署的带宽和时间拼接成一个验证结论。
- **A6000**：提供实际 CUDA 执行、数值与软件开销证据，显存是 GDDR6；将来更换 HBM 设备需要重新校准，HBF 媒体与链路仍需独立依据。

详细条款以 [OCP normal-read 审查](OCP_NORMAL_READ_AUDIT_ZH.md) 和 [UCIe 生命周期审查](UCIE_LIFETIME_REVIEW.md) 为准。恢复机制不是本阶段继续扩展的重点。

## 8. 向老板或审稿人怎样讲

### 90 秒讲稿

> 我们研究的是图搜索在 GPU 与大容量分层存储之间的计算—数据移动权衡。平台输入是真实的 CAGRA 图、查询和 ground truth；图与向量按页面组织，GPU 保留压缩路由和有限页面缓存。我们比较只重排、块内扩展和剪枝，检查它们是否在相近召回率下减少依赖和读取，以及额外计算是否值得。
>
> 实现分三层证据：协议层用离散事件模型和独立参考保证资源与数据可见性；算法层用真实 CUDA 和逐步 CPU 差分保证搜索语义；时间层用实机独立探针校准缓存、发射和争用。最近已把约 220 ms 的 Python 控制原型降到约 23–26 ms，说明必须先排除实现开销，再讨论算法。
>
> 目前可以可信地报告 Recall、展开节点数、页面流量和同平台软件延迟；还不能预测实际 HBM/HBF 系统的 QPS。缓存干扰和多 CTA 时序盲测仍有明确失败，未知容量保持未知。这些失败和通过的证据都保留，避免把内部一致性当成硬件准确性。

### 建议五页汇报顺序

1. **问题与研究变量**：相同图/Recall/预算，改变布局、路由与块内扩展。
2. **框架与一次查询**：展示三路径图和分页搜索数据流；标明真实执行与模拟部分。
3. **资源与时间边界**：完整显存预算、frame 生命周期、四种时间和不能重复计费的资源。
4. **证据与一个具体结果**：逐步差分/负例 + 25.80/22.67 ms；同时展示 rounds 增加，避免只放有利指标。
5. **适用范围与剩余门槛**：时序盲测失败、OCP 子集边界、下一步最小闭环验收。

### 常见追问及回答

- **“这是不是完整 GPU 模拟器？”** 不是。没有完整 ISA/SASS 执行、所有缓存和互联的周期精确仿真；当前是任务/地址事件模型加真实 CUDA 执行。
- **“是不是原生 CAGRA？”** 图可来自官方 CAGRA；自定义遍历与官方 kernel 是不同实现。已有官方全驻留 A、自定义全驻留 B、模型 C 的对照路线，分页结果不能直接与 A 的 QPS 相除。
- **“独立验证是什么？”** 不共享被测实现内部状态的参考，或独立解析/标量判据；使用同一搜索函数生成预期结果只能叫内部一致性。我们按这一层级报告。
- **“模型准确吗？”** 局部功能正确性有证据，部分历史曲线回归吻合，但独立时序盲测失败，因此尚不具备全域性能预测资格。
- **“现在可以拿来做 design 吗？”** 可以筛选工作量和依赖上的设计、构造反例、检验功能与实现成本；不能据此给出产品级加速比、P99、功耗或容量结论。

## 9. 真正需要关闭的下一阶段门槛

1. **选定一个具体部署/profile**：GPU 计算的分层分页路径与 HAVEN 近存计算路径分别定义。锁定命令映射、数据布局、资源预算、到达方式和计时起止。
2. **让选定路径完成同一闭环验收**：最新 GPU 控制器、页面服务、目标链路/内存后端按实际连接验证；每次请求可追溯到访问、完成、消费与资源回收，不能用各模块单测拼成端到端 PASS。
3. **关闭已暴露的时序缺口**：首轮/热缓存行为、多 CTA 共享服务、非载荷缓存流量；无法辨识的参数继续未知，不能靠调带宽追曲线。
4. **重新冻结外部验证**：修改后的旧盲测转为开发集，另选未见场景；同时验证局部机制与同图同查询完整曲线。获取真实 HBM/HBF 参数/实测后再开放硬件性能结论。

当前不需要继续扩展故障清单来替代这些门槛，也不需要因历史测试很多就提升模型可信度评级。

## 资料索引

- [最新分页控制器与阶段开销](BLOCK_PQ_DEVICE_V1.md)
- [PQ 路由与块内剪枝合同](BLOCK_PQ_V1.md)
- [地址级主路径与明确失败项](ANNS_LIVE_V1_20261203.md)
- [全驻留 A/B/C 对照](RESIDENT_B2_C2_20261203.md)
- [分页桥接和统一时钟假设](PAGE_RUNTIME_UNIFIED_CLOCK_20261202.md)
- [OCP 正常读取审查](OCP_NORMAL_READ_AUDIT_ZH.md)
- [HAVEN 路径与外部曲线边界](NORMAL_READ_FREEZE_ZH.md)
- 机器可读证据：`gpu/evidence/block-pq-device-v1/{artifact-audit,summary}.json`、`gpu/evidence/live-v1-20261203/status.json`。

## 2026-12-12 补充验证：主机 FTL、保持期限与垂直导热

本节的原始测量使用 `rolling_page_server --ftl` 的主机备用槽迁移策略。OCP §5.7 的同导出地址整块写回由 `--ocp-block-replay FULL` 单独选择。以下前缀迁移的测量不可直接用于整块写回。原策略从当前物理块读出页面，经共用的有限 HBM 通道暂存，在同一 die 的备用块擦除并逐页编程，最后发布映射。可选的逐扇区载荷沿 EventLab 的读写数据路径传递。每个 die 最多执行一个块迁移。其他 die 仍可服务需求读。NAND sense、program、erase 的测试时序由命令行显式指定。OCP 规定了同 die 读与刷新的发令约束，也把读扰阈值和许多介质参数交给产品定义。[OCP HBF v0.7.0 §5、§9、§11.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)

**时间口径。** 镜像初始化排除在工作负载之外，初始数据在 READY 时具有相同参考年龄。后续块从最早目标页面完成编程开始计龄。保持年龄是 `∫ exp[(Ea/kB)(1/Tref − 1/T(t))] dt`，绝对温度使用 K。`--retention lifetime-ps reference-mC activation-meV` 设置保持期限，`--retention-lead` 指定开始巡检的提前量，单位为参考温度下的等效 ps。`RET-LATE` 返回已发布迁移数、超过源块期限才发布的迁移数及最大等效逾期。它以整块发布时刻作保守判据。超过期限后的真实误码概率需要另行标定。OCP 给出上电时 85°C 保持 24 h，1.04 eV 来自 3D NAND 器件研究，其外推受老化状态和实验温区限制。[OCP 表 33](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=106) · [HeatWatch](https://users.ece.cmu.edu/~saugatag/papers/18hpca_heatwatch.pdf)

**热模型。** `--thermal-profile FILE` 给出每层热容、相邻层热导、零号层到恒温热沉的热导、各层背景功率，以及各逻辑 lane 对应的物理高度。最远层为绝热边界。初始化后的每一次物理 sense、program、erase 在发令时将指定能量注入对应层。常功率区间内按线性 RC 方程解析传播。早期对照把采样到的温度保持到下一次采样；连续变温试验另用 `--retention-thermal bounded` 在各区间保守计算保持年龄。`THERM layer` 输出最近采样时间和温度，以及截至当前命令的三种物理操作数。采样与操作同刻时先采样，再处理器件事件。在仅启用热反馈的配置中，查询开销来自排队和占用同一 die 的迁移。文末的可选页请求门控进一步实现 §9.2 的四档热状态。GPU、封装基片和冷却液的动态耦合仍需单独建模。对应参数和横向平均假设需要针对目标封装验证。[热模型](../src/hbf_stack_thermal.hpp) · [温度与保持期限的连接](../src/hbf_thermal_feedback.hpp) · [独立积分检查](../tests/hbf_thermal_feedback_contract.py)

**验证结果与范围。**

- 解析单层与两层瞬态、8/16 层稳态热流均通过。定向脉冲试验只在远端层发出一次 sense，两层的第一条保持巡检通知分别在 1.604 ms 和 3.433 ms 出现，零能量对照均为 5 ms。该脉冲按机制试验放大。一个单层升温试验中，保持温度采样从 200 µs 缩短到 12.5 µs 后，巡检时点对细网格积分的误差从 84.11 µs 降至 5.18 µs。[解析合同](../tests/hbf_stack_thermal_contract.cpp) · [热反馈回放](../build/hbf-ftl-audit/thermal-feedback-integrated-release.json)
- 对持续过载的 die，调度器发现同一批块循环续期且有读在等待时，在后续发布点给一个合格的读请求服务机会。三条同 die 请求均返回原始字节。85°C、5 ms 保持期限、提前 200 µs 的测试中，一块按期发布；三块同时到期时有两块逾期，最迟约 171 µs。两个 95°C 块的最迟逾期约为 418 µs 等效时间，与高精度独立积分吻合。[保持与过载合同](../tests/hbf_retention_contract.py) · [运行记录](../build/hbf-ftl-audit/retention-lead-integrated-release.json)
- LAION 1M 的两条不同查询按 0、1、0、1 执行，读集按原始页序紧凑重排。CPU 回放逐页哈希，IVF 复用冻结的 256 个候选，图搜索用返回的原始向量逐轮选取扩展节点。微缩热配置以 100 ms 为参考寿命。50 µs 采样时，在操作热之外给上层加 5 W，四次查询的模拟 HBF/HBM 服务总时间由 0.429 增至 2.210 ms（IVF），由 1.599 增至 10.613 ms（8 轮图搜索）。两种负载均在上层迁移 32 块。25 µs 采样时，加热组时间分别相差 0.357% 和 0.073%。[LAION 回放入口](../tests/hbf_ftl_laion_closure.py) · [50 µs](../build/hbf-ftl-audit/laion-stack-thermal-release/verdict.json) · [25 µs](../build/hbf-ftl-audit/laion-stack-thermal-25us-release/verdict.json)
- 按 FlashLab 的一节点封装对照取 45°C 热沉、2 W 背景功率、2 K/W 和 0.3 J/K，分别设置 4 µs、75 µs、2 ms 的 sense、program、erase 时序。模拟 24 h 后温度达到 49°C，IVF 与图搜索均未触发保持刷新。1,024 次和 3,660 次页交付的温升分别落入按总注入能量和访问起止时刻推导的区间。这个对照使用整栈平均热容和热阻。加速保持试验使用独立的分层参数。[FlashLab 参数来源](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/docs/reference/thermal-parameters.md) · [绝对时间回放](../build/hbf-ftl-audit/laion-24h-package-control/verdict.json)
- RTX 4060 Laptop GPU 的独立实验重跑原生 IVF 候选搜索和 24 轮精确图搜索。先在直接使用原始语料的 CUDA 路径取得参考答案及每轮所需页集，再关闭 GPU 打分路径的语料旁路，使用服务端返回的页面重跑。每页以原始 SHA-256 核对，最终有序 Top-10 也与历史归档一致。在这两条查询中，IVF 的候选 ID 集合一致。扩大到 16 条查询后出现了边界同分时的候选集合差异，详见下文。两种查询模型采用不同的图搜索参数，CPU 与 GPU 的时延及 Recall 应在各自对照内解释。[CUDA 回放入口](../tests/hbf_ftl_cuda_closure.py) · [CUDA 读扰对照](../build/hbf-ftl-audit/laion-cuda-closure/verdict.json)

上述紧凑布局证据覆盖正常读和成功块迁移、查询依赖、触发条件及指定参数下的服务时间。后续对照覆盖了 1M 原始地址布局、轻节流的页准入，以及严重过热时的主机命令反压。下文补充了页编程失败、隐藏备用块和重放验证。部署级容量、掉电持久化、按层误码/ECC，以及目标 HBF 器件时序仍需独立验证。

### 物理读扰账本与原始地址布局

从 `READY` 起，`RD-PHYS` 分别统计前台、复制和总 NAND sense、单一物理块单个擦除周期内的最大次数、达到和超过阈值的周期数，以及超阈值的 sense 次数。擦除完成才重置该物理块的周期，缓存命中不计 sense。默认 FTL 在前台 sense 数达到 X 时开始迁移，迁移也可能对源块发出物理读。可选 `--disturb-headroom` 对每个逻辑块按实际已编程前缀 L 预留 L 次 sense，余下 X−L 供前台使用，包含已经放行且可能触发 sense 的请求。带空洞的前缀也要搬迁。当前正常读路径每复制一页最多一次 sense，故单个源块的本周期总数不超过 X；运行时逐物理块检查该界。X≤L 的块无法同时保留一次前台读取和最坏复制额度，严格模式在 READY 前拒绝该配置。这是一种保守的主机策略。规范将具体阈值留给产品，实际读扰误码和可纠正性仍需器件数据。[OCP §11.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118) · [独立事件与返回扇区检验](../tests/hbf_disturb_headroom.py)

以 X=6 交错访问不同长度的块，159 个请求逐字节一致。默认策略观察到 17 个物理擦除周期超限，峰值 10。启用预留后峰值 6，迁移由 17 增至 57；叠加定时保持刷新后峰值仍为 6。在 LAION 紧凑布局上，实际 CUDA IVF 的 X=12、图搜索的 X=96，默认/保护的物理峰值分别为 20/12、162/96。两条路径均由 64 次迁移增至 256 次。最终有序 Top-10 全部与参照一致，图搜索的每轮候选和有序 beam 也一致。归档保留每批证据和相同的 GPU 等待序列。[定向结果](../build/hbf-ftl-audit/disturb-headroom-directed.json) · [CUDA 逐查询结果](../build/hbf-ftl-audit/laion-cuda-physical-verified/verdict.json)

把 1M 个 512 维 FP32 向量恢复为原始顺序的 500,000 个 4 KiB 页，完整写入 1,984 个活跃块后，结果发生了实质变化。查询顺序为 0、1、0、1。逐页核对结果字节、图遍历的归档页序和每次发令的等待。关闭刷新时，原地址和紧凑布局的四查询累计模拟前台等待分别为 IVF 0.438/0.429 ms、图搜索 3.817/3.809 ms。以默认策略阈值 12/96 触发时，紧凑布局两条路径各迁移 64 次，原地址均为零。反过来，采用 X=268 的保护策略，完整的 256 页块只剩 12 次前台 sense 配额，原地址图查询能够触发迁移，紧凑布局中的小块仍有充足额度。IVF 的路由索引和图的邻接表驻留 GPU，此路径将候选向量页放在 HBF。性能比较必须保留被研究的物理布局和实际访问时序。[原地址复算入口](../tests/hbf_ftl_address_layout.py) · [按块形状和逐查询结果](../build/hbf-ftl-audit/laion-original-layout-verified/verdict.json)

### 感测时序、保持年龄和热准入的外部参照

- 在同一通道、die、bank 和页上，用单独编译的 FlashLab HBFSim 与本服务各自运行物理读。三档 tR 下，冷读、同页热读、同 bank 四页、四 bank 并发的延迟对 tR 的斜率均分别为 1、0、4、1。tR=4 µs 时，同 bank 四页在两套模型中分别用 17.110/16.401 µs。EventLab 的每次 bank 释放还等待 256 ns 的 core 传输。在真实原地址查询中，将相同的逐页发令时间给独立引擎，IVF 的 256 页、图的 1,936 页均判定为冷读。单页配对时差有正有负，FlashLab 相对本地的平均差为 +53 ns 和 +43 ns。对照的结束点为 HBF 数据返回，HBM 暂存和 CUDA 计算另计。[受控小负载](../calibration/hbf-read-cross-model/README.md) · [真实查询的逐页对照](../calibration/laion-hbf-page-cross-model/README.md)
- 独立进程将保持巡检时钟与公开烘烤方案比较，固定 80°C、11.16 h 和 1.10 eV 后，60°C 和 100°C 的巡检分别在 97.738 h 和 1.608 h 出现。已发表器件实验中，同一名义保持年龄、同为 3,000 次擦写，温度历史不同能使原始误码率相差约 3 至 4 倍。时钟验证的结论只及于刷新发令时刻。[独立复算和实测来源](../calibration/retention-external-v1/README.md)
- 配合 `--thermal-profile`，`--thermal-io RTT-mC LTT-mC STT-mC shutdown-mC light-gap-ps severe-host-timeout-ps` 按采样点的最高层温度控制普通 I/O。Normal 立即放行，Light 按全栈最小间隔准入前台和迁移页。Severe 同时阻挡新的全局页，以及已准入页中尚未交给设备的普通命令，包含 64 B 分片和故障恢复重放。已交接命令继续接收确认和应答。冷却后恢复发令，受阻命令即使是唯一等待者也受主机超时约束。Shutdown 锁存并对在途或新到达的普通 I/O 报链路故障。`THERM-IO` 报告页准入和等待计数，`WIRE` 跟踪本地命令交接、接受与应答。轻节流间隔、关断点和主机超时是模拟输入。[OCP §9.2](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=107) · [状态机](../src/hbf_thermal_admission.hpp) · [页准入](../src/hbf_page_io_gate.hpp)
- 在固定版本 `4ca4db86` 的定向试验中，4 KiB 读取于 10 ns 转入 Severe，此前已经设备接受的 39 条命令仍收到应答，余下分片在 87.55 µs 冷却后继续发送。第二个试验在 124.999650 µs 真实触发编程失败，新的 4 KiB 重放命令在 125 µs 受阻，192.30 µs 冷却时才发出。把受阻预算改成 8 µs，会在 133 µs 终止。前一恢复版本 `4a9854f2` 在两项本应超时的场景中均成功排空。恢复版本的全套 CTest 为 126/126，`4ca4db86` 的定向回归为 8/8。[全套回归日志](../build/hbf-ftl-audit/recovery-full-regression.log) · [逐命令证据与复算](../calibration/hbf-thermal-wire/README.md)
- 单层热脉冲独立解析的降温时点是 876 µs，服务器恰在该采样点放行等待中的缓存命中。双层试验中，远层达 98.904°C，近层仅 75.095°C，发往近层的新请求同样受严重模式阻挡。四次依赖读在相同 RC 热输入下，本服务与 FlashLab 在轻节流时用 882.958/882.829 µs，严重模式用 1,307.578/1,471.194 µs，两者均在关断条件下停止完成新读。严重模式的 −11.12% 差异限制了此配置下的绝对时延结论。[页面级验证](../tests/hbf_thermal_io_contract.py) · [跨引擎温度与时延记录](../calibration/thermal-throttle-external-v1/README.md)
- 在受控的双层 95°C 配置上，CUDA 重跑 IVF 和 24 轮图查询，分别调节启用阈值以隔离门控效应。关闭门控与启用 Normal 的逐查询等待及物理账本相同。令 Light 的页发令间隔为 40 µs、严重阈值为 100°C 后，两条路径仍各完成 64 次读扰迁移、页字节与 Top-10 保持一致。四查询模拟前台等待从 6.110 增至 81.934 ms（IVF）、从 51.398 增至 676.440 ms（图）。两类迁移请求均受影响。40 µs 是为了测量灵敏度选取的参数，不能据此换算目标芯片的限速倍数。[实机 CUDA 与模拟 HBF 门控配对](../build/hbf-ftl-audit/laion-cuda-thermal-io-light/verdict.json)
- 先前 100 ms 加速保持寿命的 5 W 上层热源对照中，改用 35 ms 等效提前量，同样的 32 次迁移可提早到查询前的空闲期完成。IVF 和图的逾期发布数均从 32 降到 0；零提前量下的最大等效逾期分别为 11.957 和 30.799 ms。这组 CPU 字节回放单独考察保持时钟，未启用热准入。24 h 公开封装参数的对照在最新 Release 再次重跑，除可执行文件哈希外，逐项结果与旧版相同。[零提前量](../build/hbf-ftl-audit/laion-stack-thermal-lead0/verdict.json) · [35 ms 提前量](../build/hbf-ftl-audit/laion-stack-thermal-lead35/verdict.json) · [24 h 复算](../build/hbf-ftl-audit/laion-24h-thermal-io-regression/verdict.json)

### 完整原地址 CUDA 查询与读刷新

LAION 1M 的 500,000 个原始 4 KiB 页面完整安装。将 4,096 条归档查询等分成 16 段，每段取中间位置，逐条运行。两组共用原地址、搜索参数、CUDA 计算间隔及八个主机帧，FTL 均启用。对照组关闭读扰触发，实验组将物理阈值设为 288，预留复制整个已写前缀的感测余量。物理介质、HBM 与前台计时由模拟器产生，GPU 输入使用返回的实际字节。此项实验使用固定二进制 dcac3853。[抽样、硬件设置、各查询与独立账本](../build/hbf-ftl-audit/laion-cuda-original-16-verified/verdict.json) · [CUDA 运行入口](../tests/hbf_ftl_cuda_original_sample.py)

| 16 条查询 | 模拟器返回的页 | 关闭触发的迁移 | X=288 的迁移 | X=288 的复制页数 | 检索结果 |
|---|---:|---:|---:|---:|---|
| IVF–RaBitQ | 4,096 | 0 | 0 | 0 | 16 组有序 Top-10 与参考一致 |
| 24 轮图搜索 | 36,557 | 0 | 94 | 24,064 | 384 个前沿及 16 组有序 Top-10 与参考一致 |

图搜索涉及 33,146 个不同原始页，前台产生 36,553 次物理感测。开启严格刷新后，94 个物理块擦除周期到达阈值，无周期越线。16 条查询的累计前台媒体等待从 16.132 ms 增至 427.471 ms。该差值同时依赖阈值、块内数据量、时序参数和访问分布，是此压力配置的维护成本。图的有序结果与参考一致，其对全库真值的命中数为 154/160。IVF 则为 160/160。

IVF 的成对媒体对照固定一次原生搜索选出的 256 个候选，以便隔离两种刷新配置。随后对每条查询独立运行 24 次原生检索。第 1664 条产生 24 个不同候选集合，有 19 个 ID 随运行变化，其存在时的近似分数都精确等于当次第 256 位的分数。其余 15 条查询的集合相同。全部 384 次按各自的真实候选独立做 FP32 精排，得到相同有序 Top-10。候选集合的变化可在存储服务之外复现。

对查询 ID 1664 另做 16 次现场候选搜索，得到 16 个不同集合。每次将同一份新候选分别交给关闭触发和严格读扰保护的两条媒体路径，再用各自返回的原始页在 GPU 精排。两组各返回 4,096 页，32 次 CUDA 精排与独立 CPU 复算及归档的有序 Top-10 相同。19 个变动 ID 均处于返回边界同分区。严格组完成 8 次迁移，物理块在同一擦除周期内的峰值感测恰为 288，越界次数为零。[现场 CUDA 与物理账本](../build/hbf-ftl-audit/laion-q1664-live-media/verdict.json) · [逐次独立复算](../build/hbf-ftl-audit/laion-q1664-live-media/independent.json)

### 单栈的物理高度、通道和主机帧

OCP v0.7 表 4 给出速度档允许的最大高度和主机通道能力，§4.3–4.6 说明每个通道有独立的存储范围，并给出局部地址的 die 选择示例。服务选项 `--ocp-single-stack` 要求每通道 die 选择器最多 4 个取值、全栈独立 die 数符合速度档，且分层热模型中的 die 与高度一一对应。此前的 `eight_high_shared_link` 将两个通道各自的八个逻辑 die 重用在相同八个高度，仅适用作逻辑并发压力配置。[OCP §4、表 4](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=16) · [拓扑合同](../tests/hbf_ftl_contract.py)

两通道、每通道四 die 的八层实验将两个通道交错映射到偶数和奇数高度。真实 GPU 重跑 IVF、图各两条查询，每条执行两次。紧凑布局下每条路径均发布 128 次读扰迁移，物理峰值为 IVF 10/阈值 10、图 81/阈值 81，八层各擦除 16 次。独立检查原始轨迹，全部 256 次发布前都已完成目的块的所有前缀页编程。最终每条路径的 24 个主机备用块均可再次分配。[八层 CUDA 对照](../build/hbf-ftl-audit/laion-cuda-single-stack-eight/verdict.json) · [逐次映射发布](../build/hbf-ftl-audit/laion-cuda-single-stack-eight/physical-publications.json)

`--host-channels N` 支持 1、2、4、8、16 个通道，默认 2。`--frames F` 调节前台在途页，默认 8。改变通道数时重新计算每 bank 的块行数，用户地址窗口维持 2 GiB，两份搬移区或显式备用池位于该窗口之外。各 die 的暂存页也要占用 1 MiB staging HBM 的容量。16 die 的三种分配 4×4、8×2、16×1 都验证了最高用户块行到备用块的映射、返回字节、实际 16 层的擦除与编程，以及低主机并发时的排队。[边界和迁移测试](../tests/hbf_full_stack_channels.py)

在同一真实原地址查询的冻结前沿上，保留 16 帧、提高通道数时，下表的等待没有随 core 排队下降而缩短。每个通道配置一条 16 B/ns 的 core link，通道数、总链路带宽和页到 bank 的分布同时变化。将 16 通道的主机帧从 8 提至 16，则两条查询的模拟媒体等待分别下降 42.64%、38.57%。使用相同原始页号、相同计算间隔、同一速度档 3 和相同的 16 个物理热层。每轮检查返回的 4 KiB 及 FP32 Top-10。此项为冻结 CUDA 前沿的 CPU 回放，工作阶段无迁移。[逐轮验证与复算](../calibration/laion-stack-channels/README.md)

| 主机通道 × die/通道 | 主机帧 | IVF 256 页媒体等待 | 图 24 轮共 1,936 页媒体等待 |
|---|---:|---:|---:|
| 4 × 4 | 16 | 61.514 µs | 512.003 µs |
| 8 × 2 | 16 | 61.786 µs | 515.206 µs |
| 16 × 1 | 16 | 61.980 µs | 521.179 µs |
| 16 × 1 | 8 | 108.058 µs | 848.358 µs |

### 刷新写失败、备用块和重放

主机的 `--pool` 按 die 管理可见的搬移目的块。设备的 `--device-spares-per-bank` 在每个 bank 提供隐藏替换块，默认零。`--program-fault source-page reusable|unusable count` 在真实迁移编程完成位置注入可复用或不可复用故障。主机按 EventLab 协议从目的块 page 0 重放到失败页，成功后才继续复制和发布。原逻辑块在发布前仍指向源。命令 `MAP` 输出主机可见的目的位置，`MEDIA-MAP` 解析设备内实际物理位置，`RECOVERY` 返回已注入故障、恢复任务、重放轮次、重放命令、实际编程尝试、已成功复制的逻辑页数。`--replay-buffer-pages` 控制独立于 FTL staging 页的主机重放保留容量，默认 4 MiB，`REPLAY-BUFFER` 按字节报告使用量和上限。重放通过真实链路并实际占用 NAND，保留区的额外主机内存访问延迟未单独计费。[服务实现](../src/rolling_page_server.cpp) · [故障、容量与隔离合同](../tests/hbf_program_recovery.py)

定向测试中，3 页源块在写第 2 页失败一次后，重放前两页。基线和故障组均成功复制 12 个逻辑页，实际编程尝试从 12 次增至 14 次。首次映射发布从 171.205 µs 推迟到 311.888 µs。给 2 页主机重放容量即可恢复，减为 1 页时返回 MissingRecoveryData。隐藏备用块耗尽返回设备状态 0x8，持续失败超过重放上限返回 RecoveryBudgetExhausted，三类失败均未发布新地址。测试还发现，原驱动在替换一个坏块时失效了其他通道的缓存，额外触发一次无关迁移。修正后仅失效坏物理块，无关通道两次读取只产生一次感测。[分场景结果](../build/hbf-ftl-audit/program-recovery-contract.json) · [设备补丁入口](../scripts/prepare_eventlab.py)

冻结前沿的完整 q0 上分别在 IVF、图的一次真实搬移中注入不可复用错误，两条路径均通过一轮两页重放，物理编程尝试为 258/498，逻辑复制为 256/496。发布后逐页从隐藏备用块感测并查验 4/31 页，随后再迁移一代。24 轮图和 IVF 的 CPU 精排均获得与原 CUDA、全库真值相同的有序 Top-10。另一个保持时间试验验证，后续巡检从替换块第 0 页成功编程时重新计龄。[完整查询的故障对照](../calibration/laion-program-recovery/README.md)

OCP §5.4.1 规定从主机观察到的目的块 page 0 自动擦除。旧源在发布后解除映射，留待下次重新写入 page 0 时擦除。在同一 channel/die/bank、源块 0 到目标块 32，取 tR=4 µs、tPROG=75 µs、tBERS=2 ms，逐页串行依赖。4 个冷页的 EventLab 和 FlashLab 物理耗时为 2318.734/2319.121 µs，本地含 HBM 暂存的真实刷新为 2319.642 µs。分别改变三种时序，总时间斜率在三条路径上均为 4、4、1。双方都只计一次目标擦除。两种模型在 page 0 分片未收齐即超时时对擦除开始点的解释不同，不能把成功路径的吻合外推到该失败路径。[OCP §5.4.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=58) · [两套模型的源码、逐页时间和预擦对照](../calibration/hbf-migration-cross-model/README.md)

### 已纠正读告警、完整容量与开放到达

在 OCP 表 12 的已纠正读告警路径上，`--cecc-at <原始逻辑页> <该页第几次物理感测>` 在指定感测上产生一次数据仍有效的 0x5 状态。主机收到状态后搬移源块。完整 LAION 1M 上，真实 CUDA 分别执行 q0 的 IVF 和 24 轮图检索，每种方法有关闭告警、仅开启告警两组，每组连跑两次。两个开启组均记录一次生成、一次主机收到和一次发布，分别发生 256 次复制感测、256 次顺序编程和一次目的块擦除。下一次查询从新映射发出物理感测。八次查询的有序 Top‑10 均与原生结果、全库真值相符。告警注入频率为试验输入。[原始 CUDA 与逐页证据](../calibration/laion-cecc/README.md) · [独立复查](../calibration/laion-cecc/independent.json)

`--ocp-512gib` 提供 16 个主机通道、每通道一颗 die、每 die 16 个 bank；`--block-mib` 可选择 1、2、4 MiB 块。512 GiB 指设备导出的地址容量，包含主机备用区域和条带对齐余量，隐藏设备备用块另外计数。三种块大小都检查了 4 与 32 GiB 边界、高地址同余页、故障重放及搬移后的末字节。将原始 q0 的页号整体平移到 480 GiB，冻结的 IVF 256 页、图 1,936 页均返回预期内容，有序 Top‑10 保持一致。该试验将指定页及其必要编程前缀写入稀疏映像。[容量定义和复算](../calibration/hbf-ocp-capacity/README.md) · [高位真实页结果](../calibration/hbf-ocp-capacity/laion-high.json)

热准入按命令交接时刻区分在途和新到工作。在 q0 的强化热回放中，IVF 共交接 16,384 条 64 B 命令，图共交接 123,904 条，严重过热窗口内均无新交接。两个版本首次进入 Severe 之前具有相同轨迹，旧实现随后各新增 4 次感测，在同一窗口内加强命令准入后降为零。对完整查询累计，媒体等待增加 0.71% 和 1.05%。[真实查询温度与命令证据](../calibration/laion-thermal-wire/README.md) · [冷却、失败重放与超时](../calibration/hbf-thermal-wire/README.md)

`OFFER` 在当前模型时刻提交带标签的一组页；`POLL` 在最早页完成或给定到达时刻返回。驱动可以继续提交另一条查询，并按标签分别等待每组完成。单独比较两个独立 HBF 引擎的设备端争用时，将 q0 的首轮所有页一次交给两边。EventLab 和 FlashLab 的 IVF 页响应 P99 为 27.325/22.383 µs，图首轮为 12.113/9.224 µs。逐页发令间隔放宽到 4,096 ns 时，各组分别为 3.062/3.121 µs。这些分位数以单轮内的页为样本。[跨模型排队证据](../calibration/hbf-open-arrival-contention/README.md)

两条真实查询在全库原始页号上用开放到达接口交错发令。关闭读扰触发，图 q0 单独、与 IVF q1 同时到达、以及两者首轮恰好同时就绪且先交 IVF 时，响应分别为 2.935191、3.036516、3.047395 ms。相同到达时刻下反转首轮提交次序，图快 67.200 µs，IVF 慢 52.372 µs。启用 X=261 的严格预留后，图单独运行迁移 4 次，27.490276 ms；IVF 提前 100 ms 运行完再启动图，共迁移 9 次，图响应 58.162769 ms。两查询同时到达仍迁移 9 次，图响应 58.264151 ms。此前查询留下的读计数和即时竞争可通过这两项对照分开估计。12 个工况共 21,920 个真实 4 KiB 页与原地址逐字节一致，由 CPU 根据返回内容核对图的各次 beam 与两条查询有序 Top‑10。计算间隔取自归档 CUDA，GPU 跨查询排队另需测量。[完整工况、时间表与复算](../calibration/laion-query-arrivals/README.md) · [设备发令和实际返回的独立检查](../calibration/laion-query-arrivals/independent.json)

合并已纠正读告警、高位容量、异步查询和命令级热约束后，主 Debug 构建的全套 CTest 为 131/131，通过耗时 403.93 s；其中包含读健康状态、映射发布、OCP 容量和重叠查询的定向合同。上文的应用回放按各自注明的固定 Release、输入和模型配置单独归档。[全套回归日志](../build/hbf-ftl-audit/all-features-full-ctest.log)

### 不可纠读、按阶段重试与失败隔离

OCP 表 12 的 0x4 和 0x6 均返回无效数据。§11.5.1.6 规定主机在同一地址发起重试，并把上一回执的 RUSER[8:6] 复制到 ARUSER[8:6]。`--read-fault 逻辑页 物理感测序号 retry|uecc 次数` 在真实感测完成时注入这两类回执。此测试配置保留阶段零给普通读，其余阶段由设备给出。失败的感测不会安装新的有效缓存项，同页的其他 64 B 分片可以自己取得数据。带阶段码的重试指令，即使另一分片刚填充了这个页的缓存，也必须重新发往 NAND。注入 0x4 时，主机根据是否有成功的来源读取来处理刷新。本配置没有外部备份。[OCP 表 12](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=59) · [OCP §11.5.1.4–6](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=119) · [Host/Device 线路测试](../tests/hbf_read_retry_wire.cpp)

设置 `--read-retry-budget N` 可限制每个 64 B 指令的重试次数。到达预算上限或收到 0x4 后，服务为该前台页返回 `PAGE-ERROR` 或带请求组标签的 `ASYNC-PAGE-ERROR`。该条回复无载荷，其他请求可以继续。前台 0x4 可以触发单独的块刷新。刷新读取本身失败时，原映射保持有效且该逻辑块在本次运行中停止服务，部分写入的目的块退回备用池，下次使用须从页零重新擦写。试验验证了页零已成功编程、页一源读失败、同 die 的另一逻辑块随后重新使用该备用块的完整路径。其他对照覆盖了隐藏替换块中的真实重试、过热期间暂缓重试交接和冷却后继续。`READ-RECOVERY` 报告实际发出的错误、主机收到的重试回执、接受的重试数、0x4 回执、失败迁移以及有读扰阈值时额外的前台感测。[服务合同与字节验证](../tests/hbf_read_error_recovery.py) · [逐用例计数](../calibration/hbf-read-error/result.json)

严格物理读上限必须覆盖迁移的源页读取以及失败恢复。`--disturb-headroom --read-recovery-headroom N` 在每次擦除后的物理预算中额外预留 N 次感测。各块一律使用同一额外额度。未指定时，注入场景按每个失败最多一次普通分片重新填充及一次带阶段码的重读，保守取注入次数的两倍。对比有、无读错的性能时，两边可显式给定相同的 N。`READ-LIMIT 页` 返回物理上限、严格模式、附加额度和该块的普通前台额度。每次真实感测仍独立记入 `RD-PHYS`。在 3 页已编程前缀、阈值 8、额外预留 4 时，健康组和故障组的普通额度都是 1。[同预算及重定位后回读用例](../calibration/hbf-read-error/result.json)

在完整原始 LAION 1M 语料、q0 的活 CUDA 路径中，IVF 的 256 个返回页、图的 24 轮 1,936 个返回页都逐字节核对。单页注入两个 0x6 后各多花 3 次感测，包含一次同页普通分片重新填充。IVF 的模拟媒体等待从 109.863 增至 111.496 µs，图从 866.006 增至 867.683 µs，两个有序 Top‑10 均与全库真值一致。IVF 的重试预算降为 1 时，服务给出 255 个有效页和一个错误。查询没有进入精排，也没有输出答案。时延使用各例指定的 NAND 参数与频次。[真实查询、错误页及复算命令](../calibration/laion-read-retry/README.md)

### 封装高度与芯片内字线的独立验证

封装高度影响温度，芯片内字线的邻接影响读扰。对封装模型，采用相同几何、热容、导热率和散热边界的硅柱，与独立编译的 EPFL 3D-ICE 3.1 比较全部层的瞬态温度。16 层时，外部步长从 8 µs 缩到 0.5 µs，十个采样时刻的最大差从 0.020985 K 减至 0.001625 K。旧解法在允许的极端层间/散热导热比上误拒合法输入。改用物理边上的耗散能计算模态导热，八层和十六层的弱模态可通过高精度矩阵指数独立检查。相同远端稳态温升能对应两组不同的导热参数，需添加近散热面温度或瞬态样本才能区分。该比较验证数值求解和层方向，具体 HBF 封装的参数需要实测。[独立硅柱、解析扩散和能量收支](../calibration/hbf-thermal-diffusion/README.md) · [EPFL 3D-ICE](https://github.com/esl-epfl/3d-ice/tree/e215fdbf57502740eef77f6393a0ec22b20ab4cb)

OCP 定义页零与顺序编程，未给出所有逻辑页到实际字线和串的厂商映射。指定 `--wordline-profile 文件` 后，模型才用配置的局部页号到串域、字线编号的映射。文件依次给出 `threshold`、`self`、`adjacent`、`other` 四个整数、`map` 及块中全部页的三列映射。一次物理感测只累加同一串域中有已编程数据的受害字线，分别使用同字线、相邻字线和其余字线对应的权重。各物理块独立计数，在真实擦除完成时清零。前台首次到达阈值触发该逻辑块刷新。刷新读中跨阈值被记录，当前迁移结算一次。`WL-DISTURB` 输出配置阈值、观测到的总感测数、前台首次跨阈次数、复制中首次跨阈次数、由字线告警触发的已提交迁移数和历史峰值。权重代表场景中定义的扰动单位。真实 3D NAND 的实测邻接与早期保持损失说明有必要区分这些机制，特定器件上的比值不能直接当作 HBF 的位错误率或重试频率。[OCP 块内编程](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=121) · [Chun 等的邻接读扰表征](https://arxiv.org/abs/2501.02517) · [Luo 等的层间变异与保持损失](https://ghose.cs.illinois.edu/papers/18sigmetrics_3dflash.pdf) · [无字线映射的基线](../calibration/hbf-wordline-resolution/README.md)

在 5 页已编程前缀中固定先后感测局部页 0、2。阈值为 8，相邻权重 4，其余同域权重 1，同字线权重 0。线性映射下字线 1 连续受到两次相邻读，累计 8 并发布一次刷新。交换页 2 和页 4 的字线映射后，峰值只有 5，无刷新。独立程序从实际 NAND 轨迹逐项更新每个有效受害字线，复核原地址、擦除、复制读以及四次连续映射发布。这是明确给定映射的因果对照。[集成用例](../tests/hbf_wordline_refresh.py) · [逐次跨阈记录](../calibration/hbf-wordline-refresh/result.json)

在 LAION 原地址 q0 上，另取两个单串域的合成配置。每四个局部页共用一条字线，64 条线的编号在两组中分别取顺序号和六位倒序号。同字线包含的页保持相同，改变的是哪些字线相邻。两组均只对邻线增加 2 个单位，触发阈值为 4。每条查询等候前台真实 4 KiB 返回的总时长如下。计时结束后单独排空后台维护，图每轮使用返回的 FP32 向量更新 beam。

| 查询 | 无字线策略 | 顺序映射 | 倒序映射 | 三组对应的已提交刷新数 |
|---|---:|---:|---:|---:|
| IVF q0，256 页 | 0.109863 ms | 6.212196 ms | 0.109863 ms | 0 / 2 / 0 |
| 图 q0，24 轮共 1,936 页 | 0.866006 ms | 182.189111 ms | 117.496688 ms | 0 / 40 / 30 |

六组的 6,576 个返回页逐字节一致，有序答案保持相同。图的两组字线场景前台实际感测同为 1,936 次，但刷新另发起 10,117 与 7,680 次源感测。两组的扰动峰值都达到 20。阈值控制何时发起维护，不会追回已经受理的指令，也不会免去复制源块的读取。单看前台读取数或峰值会遗漏两组的成本差异。厂商映射和真实干扰阈值尚未标定，表中倍数只适用于所列的假设。[原始前沿、映射和六组结果](../calibration/laion-wordline/result.json) · [逐页与物理账本的独立复核](../calibration/laion-wordline/independent.json)

### 同卡提交顺序对模型响应的影响

用一张 RTX 4060 Laptop 实测两个原生查询的首批候选何时可用，同时区分 GPU 流和主机提交线程。两线程向两条流提交时，图首批约 34.5 µs 就绪。同线程先调用 IVF 再提交图，图要到约 1,025.3 µs 才就绪。将测得的首段就绪时刻送入同一个 HBF 服务，后续阶段沿用归档 CUDA 间隔，完整比对每个返回页和最终有序结果。X=261 下两组都迁移九次。两线程提交的 IVF/图响应为 7.394/57.573 ms，单线程先交 IVF 时为 1.270/58.593 ms。相同的迁移计数掩盖了不同查询等待维护的时间。该组结果将首段实机测量与其余阶段的回放结合，跨查询性能仍取决于提交模型。[217 次 GPU 前缀实测及 14 组控制器回放](../calibration/laion-shared-gpu/README.md)

### 已上电快照与查询期间的保持刷新

可以给已有索引声明每个块最早写入页的参考温度等效年龄，也可以以真实装盘时第一页成功编程的时刻作为年龄原点。用三块独立完成事件重建巡检时刻，并用 1 ps 边界、两个不同温度 die、过期块的首个前台读和实际映射提交校核。封装温度与节流可在关闭时间巡检时独立运行。在相同热输入、同一串读且对照组实际未触发巡检时，两种配置的原始线路事件和返回数据相同。[接口、时钟约定和测试](../calibration/hbf-retention-history/README.md)

在 LAION 1M 的完整 500,000 页原始映像上，固定 85°C、24 h 保持寿命、10 ms 提前巡检。只改变一个块的上电快照年龄，使它在查询开始的 1 ms 或 8 ms 到期。两组都复制 256 个页、发生一次擦除，均在保持期限内发布。原生 CUDA 的 256 个 IVF 候选、24 轮图前沿、收到的数据页与有序 Top‑10 均分别与原参考一致。

| q0 的模拟媒体等待 | 新写快照 | 1 ms 开始具备巡检资格 | 8 ms 开始具备巡检资格 |
|---|---:|---:|---:|
| IVF | 0.110 ms | 0.110 ms | 6.214 ms |
| 图搜索 | 0.866 ms | 6.979 ms | 0.866 ms |

图在约 0.671 ms 发出第一组数据请求，IVF 约在 7.956 ms 准备好重排。原始 NAND 事件与逐页就绪时刻可还原重叠区间，这解释了为什么相同的搬移量对两条查询的影响会翻转。这里选择了与特定查询相遇的到期时刻。真实到期分布需记录安装历史、块龄、温度和主机巡检策略。[结果与逐页复算](../calibration/laion-retention-phase/README.md) · [OCP 规范表 33](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=106)

### 图邻接的数据放置、并发读与暂存带宽

SIFT1M 的 100 万条 128 维 FP32 向量完整装入 125,000 个 4 KiB 页，以官方 q0–q3 做第二语料验证。对同一算法的全内存执行，逐轮比较候选和最终有序答案，独立全库扫描核对官方近邻距离。这四个查询的官方 Recall@10 分别为 IVF 19/40、图 30/40。两条算法各自受前沿限制，应分别做同质量、同工作量对照。[SIFT1M 原始验证](../calibration/sift-hbf/README.md)

在同一份向量和图物理映像上，关闭扰动刷新后，把邻接从主机移至独立设备页会多读 124 个 4 KiB 页，向量页仍为 3,133 个。四条图查询的 HBF 服务时间从 1.488 ms 增至 1.715 ms。依赖关系要求每一轮先取得父节点的邻接，才知道应读哪些子向量。进一步将邻接与向量放在同一页，读到候选时留下它的邻接，服务时间回到 1.479 ms，物理映像增加 6.67%。这一版同时改变了块布局。严格读扰压力下三种方式实际搬移 273、274、236 个块，四条查询的计算前沿均一致。独立检查覆盖八组工况的 25,540 次整页返回。[数据布局、时间和核验](../calibration/sift-hbf-adjacency/README.md)

在 73 个交叠请求组中，分别关闭或采用两种读扰保护。每组测试的 208 个结果、117,760 字节逐项比对。90/102 次提交的两组中，分别有 66/62 个请求在自身逻辑块迁移期间到达；这些请求直到映射发布后才返回。在服务的 SG3、512 GiB 导出、16 通道单栈配置上，以 512 个真正冷页检验整条路径。8 帧与 128 帧交付 10.051、17.195 GB/s。当前 HBM 暂存控制器每伪通道允许一个在途 burst，每次有效读取先写再读，估算上界 19.051 GB/s。此处的端到端交付量与 OCP 表 2 的 3,072 GB/s 有效接口额定值具有不同的观测端点。[并发与分级带宽验证](../calibration/hbf-cohort-reuse/README.md) · [OCP 表 2](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=16)

### 封装层温度、芯片字线与介质寿命的证据限度

用独立 3D-ICE 验证给定封装边界下的层温，用显式页到字线配置验证读扰的访问账本。另从真实 3D NAND 实验原图复算，HeatWatch 的 10,000 次 P/E 样本在各自 70°C 和 0°C 编程与读取的条件下，两者 RBER 比值在保持 5 秒时为 0.403、1,000 秒为 3.237。另一组器件在编程后同为 50 分钟的条件下，10,000 次与零次 P/E 的 MSB、LSB 误码率相差 15.90、9.02 倍。两页 FTL 回放的旧物理块在两次迁移后再次成为目标，内容逐字节一致，累计擦除数由 1 至 2 再至 3，第二次巡检从新写第一页的时刻计龄。结论分别支持日程、数据和物理磨损账本。产品 RBER、ECC 后的 UBER、每层和温度相关的重试概率仍需单独标定。[逐图数据和复算](../calibration/3d-nand-retention-device/README.md) · [HeatWatch 原论文](https://users.ece.cmu.edu/~saugatag/papers/18hpca_heatwatch.pdf#page=7)

对同一个解析峰值为 99°C、在 Severe 阈值以上停留 182.322 µs 的测试脉冲，1 µs 采样能捕获过温。200 µs 的采样在脉冲临近前后两个不同相位时会分别漏报和捕获，导致随后同页缓存读等待约 0.064 µs 或 996.729 µs。提供峰值和平均温度仍不足以估计线路节流的尾延迟；这还依赖传感器的时间分辨率与迟滞。[采样对照](../calibration/hbf-retention-history/sensor-sampling.json)

### 独立论文的混合读写尾延迟与本服务的维护阻塞

SK hynix America 的 Zhang 等人使用 SimGrid，和本项目固定的 HBF-EventLab 属于不同实现。作者公开的 arXiv v2 源包提供图 5 的矢量原图、参数和论文源码；包内没有模拟器程序。按公开参数独立重建 128 个 FIFO plane、2 µs 读和 100 µs 编程，两档使用相同的 80 GB/s 开放 Poisson 读到达。加入 0.25 GB/s 顺序写后，论文图上的 p99 从 5.98 升至 89.78 µs，独立重建的八个种子、共 312.4 万次读从 6.00 升至 88.39 µs。约 4.75% 的读在其 plane 正编程时到达。将相同写流移至独立 plane，所有种子的读分位数恢复到只读值。此对照验证平面冲突的量级，未复现作者的主机队列、链路、擦除或挂起模型。[原论文 §IV-B](https://arxiv.org/html/2612.04793v2#S4.SS2) · [逐种子结果和复算](../calibration/sk-hynix-write-interference/README.md)

另在本服务运行同介质时延的定向实验。一个两页源块因读扰触发迁移，在目标块编程中途同时提交两个 4 KiB 读。同 die 另一 bank 的主机响应从 2.666 升至 159.012 µs，其中 156.447 µs 等待映射发布；同通道另一 die 的读立即发令，2.565 µs 返回。两次完整核对请求字节。这里观测的是主机按 die 限制前台读的策略；某次 IVF 或图查询遇到多少此类等待，还取决于其地址、到达时刻和维护排程。候选布局与生产栈映射的证据可分别核查。[实际发令和映射时刻](../calibration/sk-hynix-write-interference/local-result.json) · [IVF 列表与向量放置](../calibration/sift-hbf-ivf-lists/comparison.json) · [生产栈布局对照](../calibration/hbf-cohort-reuse/production-stacks.json)


## 整块刷新、检索和独立时序验收

OCP v0.7.0 §5.7（第 62–63 页）规定先由出错命令的 64 B 通道局部地址算出原块 page 0，再依次写入 L2+jR5，j 从 0 到 R3−1。§11.5 给出主机按期限或按物理块读数发起刷新，以及同 die 的读写发令限制。§9 表 33 给出 85°C 上电 24 h，§9.1 给出工作结温范围；产品的物理读扰阈值、具体掉电保持期和 NAND 服务时间需要单独取得。同地址是主机看到的地址；设备在编程失败后使用内部备用块时，后端物理块可以变化。[OCP §5.7](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=63) · [表 33](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=106) · [§11.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118)

### 选用哪条主机 FTL 路径

- `--ocp-512gib` 选容量和组织配置。`--ocp-block-replay FULL` 另选整块刷新策略，要求显式给出每个已列块 R3 个 4 KiB 页的主机镜像，包括未由检索工作负载触及的行。每页经共用 HBM 读出，以正常协议写入。几何 R1 到 R5 由固定设备描述提供；初始化时对真实硬件 MMIO 的事务时延尚未模拟。此配置的 R5 为每通道的 die 数乘每 die 的 bank 数。[输入格式与支持的错误状态](../calibration/hbf-ocp-block-replay/README.md)
- 省略整块镜像时保留读源 NAND、暂存、写主机备用槽、发布新映射的策略，适合比较软件管理政策。旧的 SIFT、LAION 图表只要使用了这条路径，其刷新页数、读数预留和尾延迟都从属于该模型。不能混用一种策略的触发次数和另一种的单次写回代价。[原策略的规范差分](../calibration/hbf-ocp-rewrite-oracle/README.md)

### 哪些工作量和时延已经实测

| 验证对象 | 覆盖与发现 | 证据 |
|---|---|---|
| 整块的寻址、提交和数据 | 1/2/4 MiB 块分别重放 256/512/1,024 个 DLU，回读与完整镜像逐字节一致。程序失败可在原槽重试、切换设备内部备用块，或者退役导出块。0x4/2 无数据与 0x6 的阶段重试分开检验 | [故障、阴性输入和原始事件](../calibration/hbf-ocp-block-replay/README.md) |
| 固定一次真实 CECC，保持两策略触发次数相同 | SIFT1M q0 IVF/Graph 分别返回 256/832 页。前缀策略编程 183/61 页，整块各 256 页；此处整块得到 21.316/21.673 ms 服务时间。1 次 2 ms 擦除与 256 次 75.256 µs 程序介质区间已用原生日志逐次配对 | [四组对照、HBM 与独立计算](../calibration/sift-hbf-ocp-block-replay/README.md) |
| 由实际感测触发，保留跨查询状态 | SIFT1M 单栈，每组 128 查询，粗路由与邻接常驻。X336 时 IVF/Graph 有 0/3 次整块刷新，服务 P99 为 0.058791/21.504507 ms。X80 的 IVF 有 15 次，P99 为 21.356181 ms。三组有序结果和前沿均与参考一致 | [全组分布、阈值历元与到达时钟](../calibration/sift-hbf-ocp-distribution/README.md) |
| 另一份可执行的闪存模型 | 同样的 SIFT IVF、图页序列送入固定 SlugLab HBFSim/MQSim。8 查询、窗口 1/8/64、两档 tR 共 12 个配对。窗口 1 的本地 2,032/5,985 次感测被独立两槽 FIFO 逐前沿复现；外部模型的冷读斜率由每个窗口最繁忙的 bank 决定。窗口 64 本地总时间分别为 0.535/1.695 ms，外部 0.299/1.044 ms。两套结束点、缓冲和数据传输口径均已拆开 | [原生对照与总线参数限制](../calibration/slug-hbf-anns/README.md) |
| 对照维护的原生 Slug EQ3 | 单次程序时延从 20 改为 80 µs，两边成功发布各增加 60 µs。若先失败再成功，增量各为 120 µs。EQ3 提交后回收源块，前缀模型先准备目的块；两者的完成时刻必须分别对齐。EQ3 对照读取的是元数据，另在本地验证完整字节 | [原生维护差分](../calibration/slug-hbf-maintenance/README.md) |
| 封装热与 NAND 字线 | 用外部原生 3D-ICE 检查 4/16 层有限热容与热导；0.5 µs 步长下最大温差为 0.00157/0.00163 K。芯片内部的字线、串及邻行扰动另通过显式配置验证，器件老化和温度敏感性另对照 HeatWatch 公开实验 | [3D-ICE 与解析解](../calibration/hbf-thermal-diffusion/README.md) · [字线映射](../calibration/hbf-wordline-resolution/README.md) · [器件依据](../calibration/3d-nand-retention-device/README.md) |

上述 P99 是给定媒体时序、地址布局、并发与调度下的模拟结果。2.72 µs 的读取时间来自相关 ANNS 论文的吞吐拟合，有限服务窗口和 GPU/HBM 暂存具有各自的时间终点。SK hynix 的 SimGrid 模拟提供另一套读写干扰参照，Sandisk / SK hynix 的 OCP 公告与规格不提供这两条 ANNS 工作负载的产品尾延迟曲线。[参数依据](MECHANISM_ACCEPTANCE_ZH.md) · [SimGrid 混合负载](../calibration/sk-hynix-write-interference/README.md) · [SK hynix 官方公告](https://news.skhynix.com/en/hbf-at-fms-2026/)
