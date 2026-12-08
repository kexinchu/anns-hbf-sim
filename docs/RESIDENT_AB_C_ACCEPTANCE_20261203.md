# SIFT1M 驻留 A/B 对照与 C 验收（2026-12-03 UTC）

## 结论

全驻留自定义搜索 B 已跑通，和官方 CAGRA A 共用同一张冻结图、同一64个查询。Recall@10同为0.99375时，A端到端0.318ms，B为8.593ms，约27.0倍实现差距；两边都是实机测量，没有使用模拟器墙钟作为硬件延迟。

驻留 C **不通过验收**。除两档留出误差超标外，当前GPU区间与HBM取max的方法把全部HBM延迟遮住；该组合不能验证内存模型，更不能预测实机端到端性能。

## 冻结条件与计时

- cloudsys02、A6000 GPU1，UUID `GPU-474505f8-4b3d-0ba7-65de-8014425baee0`。实际设备为GDDR6，不是HBM。
- SIFT1M：1M×128 FP32、平方L2、k=10；官方查询ID为`floor(i*10000/64)`。
- 冻结图32邻居，数据SHA256 `5d002351ca0a847036319cafa4c150a827f79e16c1b957528b71d9fbba906fd1`，官方`from_graph`导入，前后回读哈希一致。未重新构图。
- A扫描itopk=32/64/128/256/512，其余官方默认值；B扫描beam=16/32/64/128/256，width=4，最多64轮，固定4入口。
- 所有向量、图和查询预先驻留GPU；CPU保留B的候选、visited、排序与停止控制。B不再有页面服务、frame替换或模拟器等待。A/B也不是同一个搜索算法。
- batch=1、顺序闭环，3次预热，64查询计时3遍，每档192个延迟样本。Recall取这些相同查询的3遍结果平均；重复查询不算192个独立质量样本。低于0.95的点保留，不计作达标配置。
- **端到端**：已驻留查询输入→CPU可用的top-10 ID；包括Python/API、B的CPU图控制、元数据上传、同步和结果下载；不含构图/初始化/预热。复用资源和输出buffer。计时区间不生成逐步轨迹。
- **GPU区间**：另跑一次诊断，CUDA Graph中捕获external event节点及计算；A为整次search，B为各次距离/邻接消费区间之和。包括GDDR6访问和设备事件开销；B的CPU控制不在GPU区间内。两条指标不能直接相减当作精确的CPU耗时分解。
- 独立CPU整数距离核对B全部320个配置-查询逐步轨迹；B beam64的64条完整轨迹与此前分页搜索逐步一致。CPU参考共享遍历策略，因此是数值/执行差分，不是独立搜索算法证明。
- 本轮不是冷/热控制实验；A/B顺序执行，未锁定GPU频率，未反向平衡运行顺序，也没有报告P99 SLA、峰值吞吐或置信区间。64查询不是完整10,000查询验收。

## Recall–延迟曲线

|路径|参数：A itopk / B beam|Recall@10|实机端到端均值 ms/query|独立捕获GPU区间均值 ms/query|
|---|---:|---:|---:|---:|
|A|32|0.925000|0.301|0.203|
|A|64|0.978125|0.309|0.215|
|A|128|0.993750|0.318|0.218|
|A|256|0.997917|0.346|0.227|
|A|512|1.000000|0.339|0.246|
|B|16|0.892188|3.539|0.221|
|B|32|0.940625|4.480|0.292|
|B|64|0.985938|5.628|0.375|
|B|128|0.993750|8.593|0.634|
|B|256|0.998437|17.358|1.097|

![Recall latency](../gpu/evidence/resident-ab-c-20261203/recall-latency.png)

匹配0.99375召回率的A128/B128是本轮直接可比较的点，不需要用不同质量的最小延迟点拼接优势。B提高beam后质量提高，但CPU候选维护和细粒度调用成本也增长。

## Nsight 实现差距证据

单独运行A128/B128，各64查询，用NVTX范围切出查询。该运行有profiler开销，不能替换上表主结果。

|每查询均值|A128|B128|
|---|---:|---:|
|kernel数量|3|73.594|
|拷贝次数|1|147.188|
|拷贝字节|40|42,007|
|CUDA同步API次数|1|294.375|
|kernel执行时间|0.220ms|0.425ms|
|剖析运行查询区间|0.425ms|14.968ms|

B的kernel执行仅占该剖析区间约2.84%。GPU工作本身也有差距，但不足以解释端到端约27倍差距；大量小粒度提交、元数据往返、等待及Python/CPU控制是主要实现残余。GPU时间与CPU runtime API时间会重叠，不作简单加总。尚未用CPU采样进一步分离Python排序、封装、驱动及profiler自身开销。

因此下一步实现优化应针对GPU驻留的候选/visited/frontier维护和减少同步边界，而不是把B的全部差距归因于存储硬件。任何融合实现仍须与本次B逐步差分。

## 驻留 C：拟合与验收严格分开

`resident_memory_probe`复用现有OnlineHbm：1GiB、refresh关闭、每pseudo-channel有限串行burst通道。去掉HBF与frame写入；重放B实际访问的向量512B范围、邻接128B范围，地址分别为`id*512`和`512000000+id*128`。没有把整页过读当作实际GPU逻辑需求。

GPU消费区间仅使用前16个查询拟合：按操作类型及候选数量取中位值，未见数量线性插值、端点截断。参数表落盘并计算哈希之后，后48个查询只做验证；五档共240个配置-查询，但只有48个唯一留出查询。没有调整HBM参数来改善曲线。

预先冻结每档中位相对误差≤10%、P95相对误差≤20%；这里P95是**预测误差分位数**，不是服务延迟SLA。

|B beam|留出中位相对误差|留出P95相对误差|设备区间数值门槛|
|---:|---:|---:|---|
|16|11.33%|13.13%|不通过|
|32|12.50%|14.50%|不通过|
|64|1.11%|2.85%|通过数值门槛|
|128|0.65%|2.01%|通过数值门槛|
|256|0.70%|3.25%|通过数值门槛|

全部操作的因果边界、完成数量和逻辑/物理字节核对通过，但C总体验收不通过：

1. beam16/32数值误差超标，保留失败，不重新拟合留出数据。
2. **所有留出操作的HBM延迟都被GPU区间遮住**：有HBM和把HBM成本设为零的设备时间预测相同。低误差点不能验证HBM模块；这暴露了max组合的可辨识性问题。
3. 拟合GPU区间已经包含GDDR6访问和事件开销；当前HBM参数也不是A6000 GDDR6，不能用A6000验收HBM硬件时序。
4. C仍未表示CPU图控制、元数据传输和结果返回，因此本轮不做C与B的端到端比值，不输出模拟硬件QPS。
5. 逻辑行地址还不等于warp访存发射、cache命中和指令依赖；不能把行级重放称为完整GPU微架构模拟。

C模拟器自身运行耗时只保存在验收日志中，用于工具效率诊断，没有用它评价实机性能。后续必须先补对应A6000的存储/控制边界，或将搜索控制移入GPU并重新冻结B/C共同执行路径；当前C不得作为design性能预测依据。

## 故障、负向测试与复现

安装版Python `Resources(stream=非零指针)`在最小构图和from_graph中段错误；默认流正常。现使用官方C ABI `cuvsStreamSet/Get`，设置并回读指针核验，最小构图、from_graph以及实际搜索均通过。不是修改索引或搜索算法；三次失败日志保留。接口依据为安装版`cuvs/core/c_api.h`和[NVIDIA资源API](https://docs.nvidia.com/cuvs/user-guide/api-guides/core-types/resources)，图导入依据为[官方CAGRA API](https://docs.nvidia.com/cuvs/api-reference/python-api-neighbors-cagra)。

真实GPU向量第一维加32后，B query0触发`B reference mismatch`且退出1，负向测试通过。驻留C另有6个非法输入负例及独立因果/字节检查；相关5项CTest通过。

入口：`gpu/resident_ab.py`、`gpu/cuvs_stream.py`、`src/resident_memory_probe.cpp`、`tests/resident_c_acceptance.py`、`scripts/resident_nsys_summary.py`。正式A/B与C原始结果、Nsight报告、失败尝试、源码和哈希归档在 `gpu/evidence/resident-ab-c-20261203/`。

```sh
CUDA_VISIBLE_DEVICES=<free-uuid> python gpu/resident_ab.py --dataset /path/to/sift --graph /path/to/frozen/graph.npy --out new-ab-dir --repeats 3
cmake --build build --target resident_memory_probe
python tests/resident_c_acceptance.py --input new-ab-dir --server build/resident_memory_probe --out new-c-dir
```

上述C脚本成功退出表示验收过程完成；是否合格必须读取`verdict.json`的`overall_accepted`，本次为false。
