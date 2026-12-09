# CAGRA 驻留、HBF 依赖与模拟器可测试性

2026-12-02。本次补充核对；原有 REPORT.md、MANIFEST.json 不覆盖。

## 结论

原论文 CAGRA 与 cuVS 可选 VPQ 路径必须区分。历史 10M 压缩导航全驻留配置没有跨 HBF 的图遍历链；这不能外推至 1B。有限额外存储能否在强基线之后显著缩短 HBF 关键路径仍未验证。本次没有运行新 GPU 性能或 HBF 性能实验，没有修改模拟器门禁。

## 原论文和固定版本代码

- [原论文](https://arxiv.org/pdf/2308.15136)：Table I 列出 float 数据；§IV-C1 讨论低精度表示；§V 的容量讨论把 PQ 列为需进一步研究的方向。不能把后来的 VPQ 压缩路径描述为原论文默认设计。原论文也已有多 parent 扩展、single/multi-CTA，不能把每轮最多 64 个请求当普遍上限。
- [cuVS v26.02.00 cagra.hpp](https://github.com/NVIDIA/cuvs/blob/v26.02.00/cpp/include/cuvs/neighbors/cagra.hpp)：index_params.compression 默认 nullopt；常规 index 的 graph() 是 device matrix view；update_graph(host) 分配 device matrix 并复制。向量数据和邻接表是分开的组成部分。文件描述符等构建/存储接口的存在不等于已提供 HBF 搜索接口。
- [同版本 cagra_build.cuh](https://raw.githubusercontent.com/rapidsai/cuvs/v26.02.00/cpp/src/neighbors/detail/cagra/cagra_build.cuh)，1842–1852：compression 分支先 update_graph，再 vpq_build/update_dataset。压缩的是 dataset，邻接表并未因此变成 PQ 编码。构建初始图使用 IVF-PQ 与搜索时使用 VPQ 是两个独立选择。
- 本地其他项目里的 cuVS checkout HEAD 为 aed082ee972d096335160fa61f3e54e2873d72f5，其 API 已有差异，不能用它代替历史安装版本。本次以历史 build.json 的 26.02.00 匹配公开 tag；未独立验证远端已安装二进制与公开 tag 逐字节相同。

## 历史配置与复核

`hbf-architecture-minimal-2026-11-24/shared/cagra_resident.py` 显式设置 PQ256、8 bits、degree64、NN-descent，删除原始 GPU 数组后保存索引。对应 build.json：N=10,004,480、D=512、cuVS=26.02.00；删除 raw 后服务分配 5,166,507,008 B，序列化索引 5,166,509,376 B。构建峰值约 46.1 GB，不能冒称构建也符合 8 GiB 服务预算。

冻结的 native-formal-v1/P3-quality4096/source.py 先执行完整 cagra.search，然后从候选 IDs 生成 pages，最后 model.read_ranges 和 refine。HBF 不参与这段图导航。外部 raw rerank 是应用封装，不能当作所有 CAGRA 的固有阶段。

`verify_residency.py` 本次复核 14 份已有源文件/二进制 SHA256 与原 MANIFEST 一致，并重新检查 128 个窗口的时钟、查询覆盖和字节恒等式。输出 `verified.json`：GPU 阶段总计 479.511839 ms；条件读路径 3.088290 ms；总计 482.600128 ms。固定其他成本、消除整个读取路径的加速上界为 1.00644049×。这是历史串行条件模型的代数结论，不是实际 HBF 测量，也不是优化后系统的通用上界。

## 容量边界

以常规 uint32 邻接、每向量 c 字节代码计，导航数据逻辑下界为 N*(4G+c)，另外还需要码本、coarse ID、对齐、工作区与缓存。图压缩、分片和其他索引不在此公式内。

| N | degree | code bytes/vector | graph GB | code GB | 合计 GB 下界 |
|---:|---:|---:|---:|---:|---:|
| 1B | 32 | 32 | 128 | 32 | 160 |
| 1B | 64 | 32 | 256 | 32 | 288 |
| 1B | 64 | 64 | 256 | 64 | 320 |
| 1B | 64 | 256 | 256 | 256 | 512 |

GB 为十进制。这些码长不是已验证同 recall 的可行配置。是否驻留应以指定 GPU 数量、可用总 HBM 和其他服务占用判断。完整 raw 放不下不代表导航放不下；某个 CAGRA 配置放不下也不代表 IVF 或更低度数的图放不下。

## 模拟器能做什么

聊天“分析 HBF - ANNS 文档”的本地 anns-hbf-sim HEAD 仍为 adfda06b5078a4c9ae853ff1527d54315ac707f7。源码未修改。已有 EventLab 完成回调和反馈提交可以承载闭环，但 src/anns_loop.cpp 的 produce() 根据四个固定中心一次生成选中 lists 的全部页；consume() 不产生下一轮图 frontier。它是 256×32、两条查询的小型 IVF 功能用例。

verify.py 独立重建向量与候选集，核对 payload/结果、可见性、缓冲所有权、HBM 字节与资源区间，并包含错误地址、损坏数据、提前消费等反例。producer_done 先于 submit 只证明已有生产者约束，不证明 CAGRA 的逐轮地址依赖。

本次复用哈希一致的 Debug/CHECK 构建，重新运行 7 项正常读取相关测试；最终结果见 regression.log。未运行全套、GPU 回归和硬件校准。旧 MANIFEST 的 8 项记录不是本次新跑的 8 项。

HAVEN 正常读取目标是近存评分并仅返回结果，与 GPU 消费原始 HBF 数据不同。不得直接复用其计时作为 GPU–HBM–HBF 图搜索计时。ACCEPTANCE.md 明确 performance_ready=false；外部校准和生产级 ANN 接入尚缺失。

## 真正判别命题需要补的最小接口

1. 将原生搜索/等价状态机接入完成事件：每轮 frontier 只能使用已返回并已评分的数据。记录地址来源事件、known/submit/visible/consume 和资源前驱，禁止将未来完整 trace 预先交给调度器。
2. 区分同样搜索顺序的物理预取与改变候选集合的搜索策略。前者以确定性 tie-break、相同数值路径对照结果和展开序列；后者重新测试 held-out recall，不能声称等价。
3. 驻留分三类：graph+codes 全驻留；graph 驻留但评分表示在 HBF；graph 也部分在 HBF。第二类有评分→选择→下一次 gather 依赖，第三类还可能有邻接取回依赖。已经发出的请求排队不等同未知地址依赖。
4. 首先在强基线 DAG 上估算可移除 HBF 等待的上界，再测试有限复制。强基线包括可行的全驻留压缩导航、宽展开/普通异步/缓存、IVF 规则块扫描，并对同质量、总容量、并发与到达负载调优。若没有冻结这条前沿，不能说“强基线已经充分利用”。
5. 额外存储 0/5/10/20% 作为预先声明的探索轴，统一计入向量/邻接复制、目录、padding、缓存和 staging；基线也能使用同预算。训练选择与留出评估分开，未使用预取与额外评分也收费。

结构性功能实验可以先补，但它只能检验依赖与数据可见性。当前缺少匹配生产图搜索的闭环和校准时序，不能由现有测试给出显著收益结论。不存在要求用户再授权的必要；缺的是实现和有效性能证据。
