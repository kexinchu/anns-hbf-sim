# SIFT1M CAGRA 性能试跑与合理性检查

## 结论

已在 cloudsys02 的空闲 RTX A6000 GPU 1 跑通 **1,000,000 个向量、单张 CAGRA 图**。
原生 CAGRA 的速度和召回率有实测证据；分页 CUDA + EventLab + OnlineHbm 闭环也完成了计时及正确性检查。
后者是验证工具的执行时间，不是硬件 HBF 的性能。HBM/HBF 校准尚未通过。

设备 UUID：`GPU-474505f8-4b3d-0ba7-65de-8014425baee0`，cuVS 26.02.00。
GPU 0 有其他任务，未占用或停止。共享机器的 CPU、内存带宽和功耗不是隔离条件。

## 数据与冻结口径

- 现有公开 SIFT1M 文件位于 `/home/kec23008/quake/data/sift`；1M × 128 维 FP32，10,000 个官方查询，官方 ivecs GT。
  [Quake 数据集实现](https://marius-project.org/quake/_modules/quake/datasets/ann_datasets.html)记录其 TexMex 来源。
  本次检查每行维度、文件形状并记录 SHA256，没有重新下载并核对原始发布归档的校验和。
- 单图：cuVS NN-descent 构图，degree=32，intermediate degree=64，squared L2，k=10。
- 原生性能：itopk=128/512，batch=1/32/256；每个配置预热3次，计时重复3轮。
  batch=1 每轮使用前128个查询，其他 batch 每轮使用前1024个查询。
  计时样本分别为384、96、12个批次；不是10,000个查询全部重复计时。
- 全部10,000个官方查询用于原生 Recall@10，独立于计时区间，以 batch=256 执行。
  不把该召回率冒充为逐个计时 batch 的单独召回验收。
- 输入预先在 GPU；墙钟从 search 调用前到设备同步完成，包含 Python/API、临时输出分配与同步，排除输入上传、构图和输出下载。
  默认每次资源创建与复用 Resources 是两种分别报告的配置。
  [安装版对应的 NVIDIA API 文档](https://docs.nvidia.com/cuvs/api-reference/python-api-neighbors-cagra)说明不传 resources 时会分配并同步资源。
- 查询到达是闭环顺序批次；QPS=计时查询总数/计时总秒数。无外部到达率、排队负载或 P99 SLA；不声称峰值吞吐。

## 原生 CAGRA 实测

以下采用第二轮**同图**资源复用对照，两个调用模式共享同一索引。单位为每批平均调用延迟。

| itopk | batch | 默认资源 ms/batch | 复用资源 ms/batch | 复用资源 queries/s | 全官方查询 Recall@10 |
|---:|---:|---:|---:|---:|---:|
|128|1|1.668|0.408|2,448|0.99490|
|128|32|1.966|0.767|41,705|0.99490|
|128|256|2.175|0.922|277,561|0.99490|
|512|1|1.700|0.438|2,285|0.99933|
|512|32|2.137|0.894|35,779|0.99933|
|512|256|5.405|4.130|61,978|0.99933|

第一轮分页试验所用图不同：构图及输入上传耗时8.420秒，原生 itopk=128 的 Recall@10=0.99473。
第二次构图的图哈希不同，因此不将两轮数值变化解释为资源复用影响召回率。
复用实验内部的默认/复用模式才是同图计时对照。

## 分页闭环实测

固定查询 ID：0、1250、2500、3750、5000、6250、7500、8750。
全部官方 GT 距离边界由独立 CPU 整数全库计算复核，允许边界距离并列。
自定义 beam=64、每轮扩4点、最多64轮，运行在官方 CAGRA 图上；不是原生 CAGRA kernel。

- 向量512 MB + 邻接表128 MB = **640 MB / 610.35 MiB**；实际 GPU 页面 frame 为8 × 4KiB。
  frame 上限只约束页面缓存，不是所有临时 GPU 分配和搜索状态的总预算。
- 8/8 查询逐步 frontier、新 ID、beam、距离与 CPU 参考一致；CPU 参考共享遍历策略，因此不构成独立遍历算法实现。
- Recall@10 **0.9875（79/80）**。它通过本次小样本0.95门槛，不证明全查询集分页召回率。
- 共15,395次4KiB页面读取、2,074个批次；均值1,924.375页/查询，约7.517 MiB逻辑页面传输/查询。
- 页面服务初始化17.866秒，另计；查询总墙钟118.574秒，均值**14.822秒/查询**，范围12.461–18.314秒；工具执行速率0.06747查询/秒。
- 等待服务进程返回104.182秒（87.86%）；拷贝及 ready event 同步1.115秒；其余13.278秒含 CPU 搜索控制、CUDA距离/邻接访问、结果下载、消费同步和日志。
  等待区间包含 IPC、模拟器执行及 OS 调度；没有 profiler 证据将它进一步归因为某个内部模块。
- 内存模型总时间12.067 ms，均值1.508 ms/查询、范围1.251–1.856 ms。**不是端到端延迟，不换算成 HBF ANNS QPS。**

正常读取走 EventLab HostDriver → DeviceDriver → 链路/队列/组装 → OnlineHbm 写入和读取 → CUDA事件消费。
实际字节仍在 sidecar，EventLab 验证符号内容。读请求 AllRegular，payload-v3；Core 16 B/ns、sense 2.72us是模型参数。
HBM refresh关闭，GPU计算时间没有进入模型时钟。缓存状态是初始化及顺序查询留下的状态，未声称严格冷/热对照。

## 为什么这些数值暂时合理，以及尚不能证明什么

1. 同图复用 Resources 显著降低单查询调用成本，符合 API 的资源生命周期；默认调用延迟不是纯 kernel 延迟。
2. 增加 batch 可摊薄调用成本并增加 GPU 并行度。增加 itopk 提升全查询召回率，但大 batch 吞吐降低，符合更多图搜索工作的代价。
3. 分页闭环的秒级墙钟主要来自等待模拟服务进程，并不意味着 flash 访问需几秒；毫秒级模型时间也不意味着实际系统能达到该性能。
4. 这两条路径的算法、资源预算、查询数量、驻留方式和计时口径不同，**不能以两者 QPS 相除宣称设计加速或退化倍数**。
5. 只有8个分页查询、预热的原生输入、共享主机，且无重复独立设备试验；不能报告可靠 P99、置信区间、冷启动性能、功耗或峰值带宽。

此前合成1M×32试跑也逐步一致，但分页 Recall@10仅0.75，明确为质量不合格点。SIFT成功不能覆盖该失败。
初始化曾触发 EventLab 的累计 fragment 上限；已保留失败日志。此次将保护上限显式设为32M、增加地址容量到1GiB并检查边界，
没有改变每通道带宽、媒体时序或8-page窗口。这是试验配置，不是 OCP 设备参数认证。

## 产物、复现与后续

- `gpu/cagra_sift1m_pilot.py`：官方数据、GT核对、原生计时、分页闭环。
- `gpu/cagra_native_timing.py`：同图默认/复用 Resources 对照。
- `gpu/cagra_performance_pilot.py`：合成1M流程诊断。
- `gpu/evidence/cagra-sift1m-20261202/evidence.tgz`：原始样本、查询输出、逐步轨迹、报告、退出码、源码和输入哈希，含失败记录。
- 两个可直接读取的摘要：同目录 `native-report.json`、`paged-report.json`。
- 分页图原件保存在 cloudsys02 `/tmp/anns-cagra-closure-20261202/sift-pilot/results/graph.npy`；本地归档仅保留它的哈希，未复制123MiB图文件。
  原生资源对照的第二张图只记录图哈希和输出，未持久化图原件；不能承诺重新构图得到逐边相同结果。

```sh
cmake --build build --target graph_page_server -j4
CUDA_VISIBLE_DEVICES=<free-uuid> python gpu/cagra_sift1m_pilot.py --server build/graph_page_server --dataset /path/to/sift --out results/sift --queries 8
CUDA_VISIBLE_DEVICES=<free-uuid> python gpu/cagra_native_timing.py --server build/graph_page_server --dataset /path/to/sift --out results/native --queries 8
```

本轮未用测得吞吐拟合 HBF 参数。下一步应先测清模拟器运行开销、扩展分页查询覆盖，并建立包含 GPU 计算的统一时钟口径；
硬件 HBM/HBF 校准前，仅开放这种明确标注边界的实测/诊断试验，不发布硬件预测结论。
