
## 1. 目标

一个**面向分层存储图搜索的研究平台**：用真实 CUDA 搜索验证算法与数据正确性，用离散事件模型表示 HBF 协议和有限资源，用独立参考与实机探针检查实现及模型假设。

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

底座出处由 `pins.json` 锁定：EventLab 是 HBF 协议/事件底座，HBXim/HBFSim 的 HBM 代码实际参与构建。FlashLab、SlugLab 也有固定源码版本，但“下载并审计过”不等于“整套实现都在主路径运行”。页面生命周期设计借鉴 SlugLab 思路，当前实现与验证责任属于本仓库。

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
- 全库当前 CI 没有在本次整理中重新运行。不能把历史定向 CTest、一次 GPU memcheck 或当前代码可编译写成全库通过。

最近软件对比的正确表述：同图、同 96 查询、同 beam256、三次交错重复，k0/k1 Recall 为 99.583%/99.688%，平均 E2E 为 25.80/22.67 ms。剪枝的软件延迟降低约 12.1%，但 rounds 从 260.16 增至 440.13；依赖批次从 260.16 降至 220.06，页面从 249.05 降至 218.09。**这是原型实现内的收益，不是 HBF 实机加速。**

## 7. OCP、HAVEN 和真实硬件各自扮演什么角色

以下是仓库已有规范审查的状态汇总，本次没有重新逐条解读外部规范。

- **OCP**：用于约束命令、访问粒度、状态与资源行为，检验声明的 normal-read 子集；不能用来自动得到媒体延迟、Core 仲裁或 GPU cache 参数。
- **已有协议功能**：命令准入/响应、写入组装、cache、有限 Core、地址映射、多通道完成聚合，以及 reset/错误恢复的特定功能测试已存在。完整 DeviceDriver reset 验证比独立端点更进一步，但仍只覆盖已测交错。
- **尚未闭合的产品符合性**：完整 AXI 字段到内部 ID/order group 的映射、Regular/Batch 歧义处理、完整 UCIe flit/CRC/握手/retry、真实电气/PHY 等。内部页面 generation/token 是生命周期信息，不能被当成真实链路自带的旧包身份标签。
- **HAVEN**：可作为外部研究设计与曲线对齐目标；它的近存 MAC/sorter 路径不同于把页面搬到 GPU 上计算的路径。媒体模型输入、轨迹和原始数据不足，尚未完成同口径外部曲线复现。不能把两种部署的带宽和时间拼接成一个验证结论。
- **A6000**：提供实际 CUDA 执行、数值与软件开销证据，显存是 GDDR6；将来更换 HBM 设备需要重新校准，HBF 媒体与链路仍需独立依据。

详细条款以 [OCP normal-read 审查](OCP_NORMAL_READ_AUDIT_ZH.md) 和 [UCIe 生命周期审查](UCIE_LIFETIME_REVIEW.md) 为准。恢复机制不是本阶段继续扩展的重点。
