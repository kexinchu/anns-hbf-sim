# A/B/C latency 接入审查与运行合同

2026-12-03。结论：已有组件可复用，但目前不能直接运行本次10M的可信A/B/C latency比较。没有生成新的latency数字。本轮只做源码、现有证据及局部功能检查，不修改正在其他会话中开发的模拟器。

## 1. 固定本次 A/B/C 含义

| 方案 | 布局 | 页内附带精确评分 |
|---|---|---|
| A | graph_bnp | 关闭 |
| B | graph_bnp | 开启 |
| C | train_paths | 开启 |

比较 A→B 是页扩展；B→C 是训练布局；A→C 是组合效果。三者均为10M、200D FP32内积、degree64、每页3个记录、4KiB页。固定原图、原始ID、查询、已训练布局和停止规则。不能把模拟器中另一个实验的 A/B/C 直接映射过来：page-candidate-small 的 A 已有页扩展，B/C 比较的是关联页预取与激活策略；resident A/B/C 则是原生GPU、自定义GPU与模型的比较。

## 2. 已核对的能力与缺口

| 项目 | 已有实现 | 本次适用性 |
|---|---|---|
| HBF 命令、媒体完成、有限 Core、响应/队列 | EventLab Host/Device、SimulationSession | 可复用事件底座；数值参数未校准为目标HBF |
| HBM frame 写入与读取 | graph_page_server + OnlineHbm | 有完成依赖；不是完整HBM bank级性能模型，不能直接等同GPU显存系统 |
| 页面读取与真实CUDA消费桥接 | FETCH / CONSUME | 批次必须先全部读完再消费，消费完才允许下一批 FETCH；不能评价跨批HBF/GPU流水 |
| 页到达与合成评分并行 | page-candidate-small | 支持逐完成反馈和有限frame/cache；最多64页，固定评分时间，没有实际GPU成本与HBM时序，且算法不同 |
| GPU地址发射、缓存、CTA与依赖 | LiveEngine | 实际实现了共享状态，但未接上此次外部HBF读取；共享L2吞吐、物理在途容量未知 |
| GPU计算成本 | anns_costs 非payload表 + 真实CUDA原型 | 已有表来自另一搜索kernel；不能用于200D IP、degree64和页内附带评分 |
| 大数据路径 | 旧 graph_page_server | 页面参数硬上限262144，本次3333334页；frame最多8；当前每页初始化方式也不宜直接扩大 |
| 真实数据地址生成 | payload_model.instructions | 限制ID<1M、vector dim128、adjacency32、单批最多128个ID；种子也按1M固定 |
| 本次输入轨迹 | 10M engine.cpp | 仅answers、六项统计和可选扁平展开ID序列；没有逐波需求页/评分节点/显式依赖，不足以做事件回放 |
| 外部时序校准 | live-v1状态与盲测档案 | 仍未通过：reload12组仅2组通过，争用反例低估约29.1%；不能发布真实HBM/HBF latency预测 |

对应源码：`anns-hbf-sim/src/graph_page_server.cpp` 第23行容量限制，55–76行 FETCH/CONSUME；`gpu/payload_model.py::instructions`；`gpu/anns_costs.py::addressed_job`；`gpu/anns_live.py::LiveEngine`；`page-candidate-small/eventlab_bridge.cpp` 与 `runner.py`。现有page bridge采用 `max(HBM_read_end, CUDA_end)`，是显式完全重叠假设，不能把这个max当成已经建模了跨批HBF读算重叠。

本地与cloudsys02 `/tmp/anns-cagra-closure-20261202` 的 `gpu/anns_live.py`、`src/graph_page_server.cpp` SHA256一致。GPU1检查时为空闲，GPU0有其他任务；本轮没有启动GPU任务。设备空闲不能替代模型接入与校准。

## 3. 本轮新运行的检查

- `tests/anns_live_contract.py`：200个发射独立参考、200个缓存独立参考、跨CTA缓存干扰、共享L2合并、7个非法输入检查通过。
- `tests/unified_trace_contract.py`：既有max-plus时钟语义及5个字段破坏负例通过。
- 以上仅是局部功能测试，不是新HBF闭环或GPU校准；没有重新运行全库CI。命令、输出和源码哈希见 readiness.json 与两个log。

当前判定：`ready_for_10M_ABC_latency=false`、`conditional_model_ready=false`、`hardware_accepted=false`。这不是否定事件模拟方案，而是避免直接把不兼容入口包装成实验结果。

## 4. 选定接入路线

复用 EventLab 的逐完成反馈接口；增加本次10M工作负载适配器和统一资源调度，不另写一个 round×延迟 模型。LiveEngine可作为后续GPU地址资源组件，不能直接用现有SIFT成本表为本次计时。

第一步，重跑算法生成每种布局自己的依赖轨迹：query ID、epoch、所选parents、required IDs、缺失页及物理地址、页内额外评分IDs、候选更新和停止依赖、最终结果。至少保存各评分任务所需页，不能只按“本轮页数”定时。默认保持现有每轮候选提交语义；若改为部分页完成即展开下一轮，会改变搜索算法，必须作为单独变体重新测召回。

第二步，以大地址空间、按需内容初始化适配EventLab。初始化不计入查询latency，但不能通过压缩/重编号被访问页面来改变原地址的channel/bank映射。保留原始页地址和明确的布局到设备映射；扩大容量必须同时校验geometry与地址范围，而不是只去掉一个上限。

第三步，逐完成读取驱动评分和控制任务。事件依赖应为：

```
父节点可展开
 → 邻接/visited处理完成
 → 需求页已知且获得request credit与frame
 → HBF排队/媒体/传输/响应完成
 → HBM frame写入完成
 → 评分任务可发射
 → 评分/候选合并完成
 → 当前epoch决策条件满足
 → 下一批需求可产生
```

已经知道的独立页可以在GPU处理先到页时继续读取；未来未知邻居不能提前请求。score任务与read任务在同一时钟内竞争固定资源，通过实际事件时间产生重叠，不人为乘“重叠比例”。如果并行评分改变到达顺序，候选提交应保留原控制器的确定性顺序/等价归约，验证top10、展开和停止语义；缓冲空间也要收费。

第四步，用本次实际200D FP32内积、64邻居数据采集GPU任务成本，至少分距离、filter/visited、top-L/merge、launch/同步；用A/B/C的真实批量分布覆盖小批、页内额外候选及width4/16。训练成本系数使用独立calibration输入，另留盲测。不能靠修改HBM/HBF带宽去拟合搜索总时长。

GPU计费必须二选一并明确口径：

1. 地址级GPU模型：HBM/cache访问和compute分别进入同一资源时钟。需补共享服务与非payload流量，并验证该工作负载的成本。
2. 暂用真实CUDA整个消费区间：它包含A6000 GDDR6访问，只能做标注清楚的混合条件模型，不能再叠加同一GPU读取的HBM模型费用。该区间不能称为纯计算，更不能称为目标HBM上的已校准耗时。

HBF→frame的写入和GPU随后读取是不同操作，可以分别计费；“测得CUDA读+算”与“再模拟同一次GPU读取”才是重复计费。最终主表只有一套计费合同，另一套若运行只作敏感性场景。

## 5. 同召回与同资源预算

质量：保留既有训练布局，先在4096 calibration查询上确定L，目标95% recall@10，建议实现可测参数点之间不超过0.1个百分点的质量差。再冻结参数/调度，运行独立测试。实际召回仍须列出；若不匹配就报告曲线，不把不同质量点称为等质胜负。不能按测试latency选L。

之前同95%工作量表是线性插值；新实验不能直接插值P95/P99，也不能把两个独立并发运行的平均latency线性混合，因混合请求会改变队列争用。若采用与query无关的L随机混合，权重须先在calibration冻结，并真正让混合请求一起进入同一模拟队列，再测延迟分布。

资源合同必须显式包含：

- 同一HBF geometry/地址映射、媒体参数、Core/返回链路速率、request credits与队列长度；不能给C更高的带宽或QD。
- 相同GPU型号/时钟假设、SM/CTA/warp调度上限，score和merge任务不能各自独占一套免费GPU。
- 相同总HBM预算：映射metadata、visited/score/候选状态、staging、缓存、未完成请求及评分结果缓冲全部计入；计算不同L的实际状态差异。
- 相同cache初始状态和到达序列。首组采用每查询冷页缓存、无跨查询数据复用，保持之前工作量口径；warm/shared-cache另列。
- 并发查询数与总预算一起约束。前轮“256MiB/查询足够”不意味着任意并发下总预算足够；不能给每个query免费复制一份该容量。

建议初始机制profile采用显式8GiB总HBM研究预算，使13.65GB分页索引不能全部驻留；这是假设预算，不是A6000物理容量。先做单query与8并发。更高并发只有在完整状态预算校验通过后启用，不擅自放宽HBM。具体HBF参数必须来自冻结的已有profile并逐项列出假设；当前硬编码16B/ns Core、2.72us sense并不自动等于此前设想的3TB/s HBF。

## 6. 最小验收与运行顺序

1. 小型有真实页面内容的A/B/C差分：与原功能搜索的结果、展开/评分集合和停止条件一致；验证早到页可计算、未到页不可用。
2. 负例：提前读取未到达向量、漏计额外评分、credit超额、提前复用frame、丢失等待边、重复计费、未drain、缓存预算超额必须被拒绝。
3. 因果时序：有独立页时允许HBF读/GPU算重叠；单链无并行机会时不能凭调度凭空加速；compute=0、慢compute、慢媒体和小frame压力应符合独立小例解析结果。慢计算须通过frame占用对读取产生背压。
4. 通过后再做10M数据上的8–32条查询接入检查，不用其统计P99；检查实际物理地址、sidecar字节、event ledger和GT。
5. 再扩展到同一calibration/test集合，width4与16分别比较A/B/C，使用相同到达轨迹和资源预算。先声明假设下的模拟结果；硬件性能结论保持关闭，直到独立时序验证通过。

## 7. latency 与重叠如何报告

query latency = 最后一个产生结果的必要任务完成时间 − query arrival。必须包含排队、未隐藏的HBF等待、GPU任务、候选控制和同步；不能使用模拟器运行墙钟。主机IPC、Python等实验脚手架开销另列；如目标部署需要CPU控制，应另计真实控制通信成本，不能默默删去。

输出：每query的latency、吞吐、P50/P95/P99（样本足够时）、recall、物理读页/字节、精确评分、占用峰值。另列HBF请求排队/服务/链路、GPU评分与控制服务、frame/CTA等待，以及两类busy区间交集。busy时间总和不是query latency；并发时它还可能超过总wall time。通过完成依赖图回溯暴露的等待，避免把被隐藏的HBF服务再加一次。

每方案需要“允许重叠/禁止重叠”配对，禁止重叠版本保持相同资源和算法语义；该差值用于解释调度收益，不能替代A/B/C主比较。报告 A→B、B→C、A→C，避免再次混淆页扩展与训练布局的收益。

## 8. 本轮决定

当前不启动大规模latency比较，也不输出根据round或理论FLOPS换算的百分比。下一项具体实现工作是目标工作负载的逐页依赖导出和异步EventLab适配，再补GPU成本与同一时钟的资源约束。已有模拟器值得复用，但此次尚未具备直接输入A/B/C统计表就得到可信latency的能力。
