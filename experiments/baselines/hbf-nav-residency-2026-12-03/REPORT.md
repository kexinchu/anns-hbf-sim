# 压缩导航工作集：独立实验与审计报告

状态：官方CAGRA和native四臂的独立测试、time/trace/events身份审核、输出质量审核与物理页/波形守恒对账全部完成。所有数值实验和分析仅在远程cloudsys02执行。

## 主结论

目前10M/4GiB实验**没有支持新的HBF特有机制的证据**。关键反证是训练目标没有兑现到未见查询：同容量、同record cache的critical-wave训练将含外部miss的wave从104202降至95320，但独立测试仅把hot的104787降至104772，只有15个；导航外读反而增加10668次，端到端没有改善。训练统计见[冻结条件化缓存manifest](pivot/conditioned_unique001_K65536_M342486_manifest.json)。这些wave都是累积控制轮次数，不能解释成每query依赖深度。

这并不否定HBF延迟与内存分配问题本身，只是否定当前训练目标/缓存方案已解决独有问题的主张。后续需要先给出全驻留官方控制不适用的受限场景和可证伪残余，再决定是否值得继续设计。

## 目前可以确认什么

LAION10004480条512维向量上，官方cuVS26.02 PQ128 degree64图的完整压缩导航可在4GiB算法显存预算内驻留，并通过独立4096查询、三次重复的strict recall@10≥0.96门槛。这是必须保留的强反例：**该配置的导航不需要外部HBF图读取，外部导航依赖轮数为0**；其外部数据需求来自最终512候选的原向量精排。因此，“HBM缓存部分邻接可以减少导航等待”尚不足以成为独有问题，需要说明为何压缩全驻留控制在同预算/召回下不适用，或者对比它之后仍有端到端残余。

CAGRA与native四臂共享数据、距离语义、查询划分、显存上限和召回门槛，但使用不同构建的图及不同压缩码；它是允许更换导航实现的系统级强控制，不是同一图上的纯缓存分配消融。native四臂之间才是共同原图基础上的分配比较。

该控制尚无原向量页缓存、页合并和优化的精确top-k，采用正确但保守的输入完成及搜索完成同步。它证明容量/召回可行，不代表供数路径已经达到全局最优。详细限制与原始证据见[官方控制报告](native-control/FINAL_TEST_REPORT.md)。

| 已完成控制 | 独立strict recall，3次 | 4096查询服务时间，3次 | 算法RMM峰值 | 外部导航 |
|---|---|---|---:|---|
|官方CAGRA PQ128，全导航驻留，R512|0.97104492 /0.97121582 /0.97124023|1523.246 /1522.962 /1524.618ms|4031687168B|0次图读取依赖|

实测端到端是CPU-RAM/PCIe供数，不是HBF端到端。搜索dispatch→resource.sync约280.34ms，CPU gather约930.60ms；精确距离CUDA-event诊断合计6.45ms。独立event pass不能与主时序嵌套阶段直接拼接，搜索未用不匹配stream事件伪造GPU时间。

## 已完成的native同预算比较

四臂为codes+static record-page cache、residual-hot adjacency、训练得到的critical adjacency、作者entry-only pivot导航。每臂必须用自己的真实路径、4GiB硬预算和独立校准合格配置。hot与critical使用相同邻接容量和共同record-cache集合，训练目标限定在record-cache剩余miss上。代码共享的终局结果去重属于共同正确性修复，不是某一臂专享优化。

独立CPU审计确认time/trace/events配置、driver、缓存集合、pivot身份完全一致；输出质量与完整性通过。time pass如下。三次重复的strict recall均超过0.96，major faults均为0；各臂算法device peak为4196401152B。time-pass原始路径为remote `native/final-unique-001/`。

| Native臂 | 冻结L/R | 记录页缓存数 / 邻接节点数 | Test strict recall | 4096查询median wall | 导航外部请求 | 含外部miss的控制wave |
|---|---|---|---:|---:|---:|---:|
|codes+page|768/64|357334 /0|0.97011719|7584.30ms|2817059|104831|
|residual-hot adjacency+page|768/64|342486 /65536|0.97011719|7676.17ms|2784514|104787|
|critical-wave adjacency+page|768/64|342486 /65536|0.97011719|7692.34ms|2795182|104772|
|entry-only pivot+page|1024/64|303574 /0|0.96901855|10178.90ms|3778242|139873|

目前time结果不支持critical优于普通hot：critical只减少15个含外部miss的wave，却增加10668次导航外部读取，中位wall也略慢。三种非pivot路径的host控制wave均为105483，因此命中并未去掉host交接。这里的wave是所有context/query-group累计数量，不是单查询critical path或HBF依赖延迟。pivot在各自达到召回门槛的冻结点需要更大L并增加工作，不能宣称该entry-only控制减少依赖。

CAGRA与native的供数/控制实现不同，CAGRA约1.55s完整loop对native最优约7.58s的差距是实测系统实现差距；它不能直接证明GPU算子单独加速倍数，更不能套为HBF收益。

独立FP64诊断：三非pivot臂tie-aware有效距离比例为0.97128906，pivot为0.97009277；返回FP32距离最大绝对误差2.635e-7。三非pivot臂在所有重复与三个pass的答案SHA完全相同，pivot也在其重复/pass间一致。这排除了使用不同输出换取缓存性能的解释。

CUDA-event诊断不是互斥活动时间：例如codes的navigation-ready计算跨度跨context累计11198ms，大于该events-pass的6801ms wall；这些span可重叠且含发射间隙，不能相加给出HBF关键路径。报告性能始终使用无trace、无events的time rep0/1/2；rep=-1为warmup，不纳入median。

## 已通过的审计门槛

1. 比较final freeze中的driver、索引、查询区间、PQ、缓存ID集合、pivot文件、L/R、batch/context数；除trace/event开关与reps外，time/trace/events必须使用同一冻结配置。
2. 每个time重复strict recall≥0.96，唯一且合法的top10、输出完整、无foreign GPU干扰、算法显存≤4GiB；额外给出FP64阈值tie-aware诊断，不替代strict门槛。
3. trace的physical-copy数量与gate字节完全对账；navigation请求满足external+adjacencyhit+recordhit+residenthit守恒；wave miss请求与nav统计完全一致；query-local offset明确映射到source查询。
4. native canonical物理页为node+1，同页承载邻接和raw，不能把二者当两个namespace重复计费。CAGRA主比较使用同一record页映射，packed raw作为单列敏感性；实测4GiB向量H2D不等于4GiB HBF页读取。
5. 只有真实trace可用于条件sense重放。该重放不是GPU/HBF流水线仿真，不发布HBF E2E/QPS/p99。

## 真实物理供数与依赖计数

四臂trace均通过phase分类、所有重复physical-copy数量/字节对账，以及rep0导航和wave守恒。下表只取独立测试trace rep0，不混warmup。导航与终局raw共享canonical4KiB record页namespace；同页多次外读仍计为多次delivery。

| Native臂 | 导航页deliveries | 终局raw页deliveries | 总deliveries | 整轮unique外部页 | max单query导航miss链 | max query-group外部wave |
|---|---:|---:|---:|---:|---:|---:|
|codes+page|2817059|228271|3045330|2236714|1177|1240|
|residual-hot+page|2784514|229131|3013645|2218365|1156|1230|
|critical-wave+page|2795182|229131|3024313|2223328|1142|1224|
|entry-only pivot+page|3778242|230569|4008811|2826014|1244|1429|

critical相比hot的max单query miss链减少14、max group外部wave减少6，但平均每query导航miss增加（679.813→682.417），总页交付增加10668，实测端到端没有下降。该结果说明“照顾尾部依赖”与“减少总体外读”存在权衡，却没有证明本次缓存目标能在HBF上产生净收益。max链与maxgroup也不是同一个对象，不能与累计waves互换。

官方CAGRA的导航外部页与导航miss链均为0。它的R512终局raw候选按相同canonical布局产生约206万每窗口unique页需求；native的R64终局约23万外读，但还承担约278万以上的导航外读。不同R来自各自独立校准达到召回门槛，不是用相同R伪装公平。CAGRA页需求尚不是实测HBF delivery，不能与native真实host-copy事件不加说明地混为同一种计数。

## HBF模型能说到哪里

[模型协议](model/PROTOCOL.md)和[trace_bounds.py](model/trace_bounds.py)仅产生冻结请求集合下的工作量界限与缓存诊断：delivered bytes/3TB/s、cold unique页按bank的sense工作界限，以及保持host-enqueue顺序的bank LRU sense次数。bank数、sense延迟和每bank槽数是敏感性参数，非测得硬件规格。每请求新sense的chain界限另带“无重用、无预取”条件，不是无条件下界。

CAGRA实际候选在canonical映射下每轮产生约206万按B128窗口去重的冷页需求；其bytes/3TB/s仅约2.813ms纯传输下界，不能替换实测PCIe时间后宣称HBF端到端延迟。CAGRA导航外部依赖0也不等于整个查询外部依赖0：终局raw供数仍需完成。

### 条件sense诊断示例

预先规定的一个敏感性点为512banks、page modulo bank映射、每bank两个LRU槽、4KiB sense单元、12µs sense，保持实际host-enqueue顺序。它不是实测硬件规格，也不是oracle调度。

| Native臂 | 固定顺序LRU sense次数（模型） | 固定deliveries/3TB/s下界 | cold unique页的最大bank sense工作下界 |
|---|---:|---:|---:|
|codes+page|3044748|4.15789ms|54.936ms|
|residual-hot+page|3013118|4.11463ms|54.576ms|
|critical-wave+page|3023796|4.12920ms|54.528ms|
|entry-only pivot+page|4007895|5.47336ms|68.796ms|

critical比hot多10678次该条件下的sense；cold最大bank工作下界微降0.048ms是另一个指标，不能据此推定总延迟减少。完整128/512/4096bank、0/3/12/30µs场景见下方原始模型文件。没有任何一列是HBF端到端时间；这些界限也不能与跨context GPU-event总和直接相加。

## 已完成原始证据

- [CAGRA独立测试summary](native-control/results/sync-endpoint-test-002/summary.json)、[config](native-control/results/sync-endpoint-test-002/config.json)、[events](native-control/results/sync-endpoint-test-002/events.json)。
- [canonical与packed物理页需求](native-control/results/sync-endpoint-test-002/physical_page_demand.json)。
- [remote原始数组/时间线的路径与SHA256索引](native-control/results/sync-endpoint-test-002/artifact_manifest.json)。
- [Native time summary](evidence/native/final-unique-001/summary.json)、[冻结配置](evidence/native/final-unique-001/freeze.json)、[独立质量/身份/FP64审计](evidence/model/independent-final-audit-001.json)。
- [Native原始输出与时间线SHA256索引](evidence/model/native-final-artifact-manifest.json)。
- 通过完整守恒对账的[code+page bounds](evidence/model/bounds-unique-001/codes_page.json)、[hot bounds](evidence/model/bounds-unique-001/hotadj_page.json)、[critical bounds](evidence/model/bounds-unique-001/criticaladj_page.json)、[pivot bounds](evidence/model/bounds-unique-001/pivot_page.json)，包含trace/phase/wave SHA。
- 当前证据不支持critical邻接或entry-only pivot相对强控制的新HBF收益主张。后续不能用该模型下界填补缺失的端到端正结果。
