# 单 query 三评分路径：最终验证与性能结果

**最终结果来自 final_v3。Tensor Core 的中间矩阵 packing 已消除，原生 HFMA2 与 HMMA 均经动态计数确认；在本次同召回、同预算比较中，MMA 仍慢 10.10%–14.71%，half2 未取得明确的整体收益。**

**实现与质量合同**

三条导航评分路径共用同一个 resident kernel：ffma 为 FP16 输入、FP32 FMA/归约；mma 为直接从页缓存加载寄存器 fragment 的 m16n8k16、FP32 accumulator；half2 为原生 FP16 FMA 短链、FP32 最终归约。路径分别在 score.cuh:37、23、36。没有跨 query 合批。

MMA 不再建立 shared A[16×208]、B[208×16]、C[16×16]。query 只存一份连续的 208 个 half，输出直接从 accumulator 寄存器提取。仍有指令形状导致的 8 列重复算术和无效行/维度 padding，不能声称零冗余。resident.cu:95 的原始页 FP32→FP16 转换仍在且计时；F2FP.PACK_AB 的存在不代表旧矩阵 packing 仍在。

原固定参数以及公共 L=256 检查中，裸 half2 为98.75% recall，ffma/mma 为97.5%；原始版本与验证结果保留。为比较相同最终评分精度，三条路径共同加入 resident.cu:53 开始的最终缓存候选重评分和排序，使用相同 FP16 输入、FP32 累加。它不新增源页读取，全部成本计入 query latency。导航仍使用各自算术，最终重评分不能补回导航漏掉的候选。

最终96组（4模式×8query×3路径）均通过逐轮 CPU 重建验证，最终逐query答案和recall相同，平均97.5%。这里是已查看过的8个query上的探索性结果，不是新保留集上的总体精度保证。公共最终评分每query约31–48 us，不能从主表扣除。

数值探针覆盖1252个有效分数、非连续页位置、mask、零、抵消及大值；FFMA和half2逐值等于各自CPU算术模拟，MMA通过误差门槛。36组边界用例通过memcheck、synccheck（0错误）。真实搜索每轮父节点、需求页、fresh页、候选准入、排序、评分数、完成顺序均由CPU核验；原始scores、CPU参考、trace、page_times保存在results/*.npz。

**资源与测量口径**

GPU0 RTX A6000；9 CTAs×256线程、8 workers×4页信用、64 MiB活跃页缓存；同一个binary每线程91寄存器、44,256字节shared/CTA，无spill loads/stores，未超过旧92寄存器和49,504字节shared预算。完整10M原始页后端为13,653,336,064字节GDDR6数据；不是物理HBF测量。GPU1未被本实验使用，启动与每轮运行检查GPU0其他计算进程，不修改时钟、驱动或其他任务。

先完成全部质量门槛，再作计时；每配置9次单query CUDA Graph运行，有warm-up，按query/mode轮换三路径顺序。下表是8个query各自中位数的平均，包含GPU reset、搜索和公共最终评分；不含离线后端构建、网络、输入上传或结果下载。host_response_us历史字段实际上是host提交到同步完成，不能当作完整请求响应延迟。

|模式|FFMA ms|MMA ms|half2 ms|MMA相对FFMA|half2相对FFMA|
|---|---:|---:|---:|---:|---:|
|A|4.123|4.730|4.122|+14.71%|-0.03%|
|Ac|4.149|4.606|4.144|+11.02%|-0.11%|
|B|2.875|3.165|2.882|+10.10%|+0.25%|
|C|2.703|2.981|2.715|+10.29%|+0.46%|

![latency](final_v3/latency.png)

**下一轮请求与工作量**

publish_us 是控制器 EPOCH release 前的设备打点，不是HBF物理事务发出时间。first_read_us 是worker分配页槽后的服务起点标记，不是DRAM事务探针。request_times.csv保留每query、repeat、round的全部标记；analysis.json另含发布至首个服务标记的间隔。以下是每query平均相邻发布间隔，再在query间汇总。

|模式|FFMA us|MMA us|half2 us|FFMA轮数|half2轮数|
|---|---:|---:|---:|---:|---:|
|A|226.87|261.97|226.77|18.000|18.000|
|Ac|228.28|254.87|228.00|18.000|18.000|
|B|240.01|266.00|238.46|11.875|12.000|
|C|253.17|281.15|251.55|10.625|10.750|

FFMA与MMA读页数、评分数、轮数一致；MMA没有提前下一轮请求。half2改变部分导航路径：B平均页数5394.75→5401.625、轮数11.875→12；C平均页数5173.5→5194.5、轮数10.625→10.75。轮间间隔略短与总query更快不是同一件事。逐query配对bootstrap区间在analysis.json，重复次数不能当成独立query数；微小half2差异不能外推为稳定吞吐收益。

**真实指令与原始计数器**

Nsight Compute 2024.1.1，SourceCounters / WarpStateStats / MemoryWorkloadAnalysis等，每调用13 passes，6条调用；采样间隔1024 cycles，dropped bytes均为0。顺序是Ac/query0的ffma、mma、half2，再B/query0的三条路径。动态指令不是仅凭二进制中存在opcode。

|配置|动态HMMA|动态HFMA2|全部动态warp指令|PC样本|
|---|---:|---:|---:|---:|
|Ac_ffma|0|0|15683259|59799|
|Ac_mma|25155|0|14505475|66907|
|Ac_half2|0|141645|15020544|60464|
|B_ffma|0|0|9875771|39340|
|B_mma|14911|0|9000559|43147|
|B_half2|0|96180|9427897|39171|

MMA与half2路径仍有少量FFMA，来自共同最终重评分，不是导航分支回退。B的MMA为14911条，先前16列WMMA代表报告为29822条，符合计算宽度减半；该跨版本计数对照不等于跨版本端到端速度对照。

B/query0的MMA在score.cuh:31关联PC出现4881个样本，其中4872个barrier样本。该PC为BSSY，处于编译后的控制流会合/等待位置；不能因源码行号落在SIMT分支就认定MMA执行了SIMT计算。结合只有warp0执行MMA、其余warp等待，以及CUPTI实际kernel时间，证据支持评分完成依赖集中在单warp。它仍不能将每一微秒拆成纯MMA、纯加载和纯同步。

三条路径共同的热点仍包括resident.cu:92页搬运（STG消费先前LDG结果的long scoreboard）、85行worker等待新epoch、43行controller等待workers。采样比例不是query耗时占比，也不是全部可以消除的延迟。

|B/query0|DRAM GB/s|L1命中率 %|L2命中率 %|Tensor elapsed利用率 %|
|---|---:|---:|---:|---:|
|ffma|17.153|29.40|66.76|0.000000|
|mma|15.692|32.89|66.51|0.014484|
|half2|17.263|29.34|66.74|0.000000|

MMA的L1命中率更高，不能把它的劣势笼统归因于更差的cache hit rate。其动态指令总数甚至少于FFMA，但请求推进更慢；并行度和依赖结构比指令条数更关键。Tensor elapsed利用率极低，不支持“Tensor算力饱和”解释。没有专门MMU/TLB计数，不能下翻译瓶颈结论。

**原始时间线与查看方法**

![CUPTI](final_v3/timeline.png)

上述图从Nsight Systems SQLite的原始CUPTI kernel起止时间转绘，每个条带起点对齐以比较duration；不是一次normal timing run，也不是火焰图。完整原始起止时间、NVTX范围、实际寄存器和shared分配见timeline_audit.json。NCU replay时长不用于主表。

- final_v3/scorepaths_source.ncu-rep：Nsight Compute GUI打开，选择调用，Source页CUDA/SASS并排；source已嵌入。
- final_v3/scorepaths_timeline.nsys-rep：Nsight Systems GUI打开，搜索Ac_0_*、B_0_* NVTX范围。
- final_v3/source_metrics.csv、source_pc.json、hotspots.csv：完整硬件统计、按PC去重的原始计数、热点表。
- final_v3/source_cuda_sass.txt、resident.sass：官方源码关联导出和静态反汇编。
- final_v3/timing_full.json、request_times.csv、results/*.npz：正常计时、逐轮时间、正确性原始数据。
- final_v3/score.cuh、resident.cu、run.py、profile.sh：实现和复现实验脚本。
- PROTOCOL.md、PROFILE_WRAPPER_NOTE.md：资源/精度合同、修正前结果和wrapper尾行错误说明。

最终版还统一跳过any_score==0的任务。final_common是修正前版本，原始报告与计时保留但不用于最终性能表；L256与根目录的裸评分版本保留了不等召回的结果。没有丢弃不利结果或把它们混进最终平均。

**当前结论**

在此单query、小批候选、轮次同步结构下，取消中间packing和使用真正低精度单元并没有自动转化为整体收益。优化后的FFMA是当前更合适的默认性能参照；half2可以保留为精度/路径敏感性对照。MMA的下一步若继续研究，应针对单warp评分完成依赖和访问组织，而不能只追求更高Tensor算力指标。本轮不再追加参数扫描或新映射实验。
