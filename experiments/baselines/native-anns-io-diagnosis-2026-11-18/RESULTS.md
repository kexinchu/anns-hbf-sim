# 实际 GPU ANNS I/O 分解与兼容优化复测

状态：原路径对照、开放到达、两轮特权复现、36配置预算重分配筛选、4×1024查询确认及最终深度128开放到达确认均已完成。本报告保留正常状态与慢状态，不把设备状态变化计为优化收益。最终设备私有根因仍未确定。

## 已完成实验给出的判断

1. **长降速已定位到nvme1驱动下发后的完成路径。**同一20QPS真实运行中，正常/慢态的issue→complete均值从0.694ms升到29.001ms；另一块盘约1ms。该慢态不能仅由GPU、入口排队或用户提交前处理解释，但尚不能进一步命名为NAND sense、GC、APST故障或某个固件bug。
2. 原实现有普通软件优化空间。同预算上限内组合调参后正常状态吞吐从约24–25提高到约28 QPS；其中实际深度和缓存用量也改变，不能当作等深度异步后端的净收益。相同深度的按盘pread与io_uring短对照中，CPU减少约43–45%，吞吐基本相同。再把缓存预算换成深度128，1024-query确认只有约2%的局部收益。
3. 完整组合没有消除设备慢态。35QPS会因输入超过正常完成能力而排队；但20QPS也发生持续数分钟的慢态，9,590条查询全部返回后p99达到361.199秒。这证明此前的长尾不只是35QPS过载造成。
4. 同慢窗口未见暴露的热限速/错误计数增长或同量级外部I/O洪峰。旧固件是待检验线索；监测的影响、驱动/IRQ/控制器/介质私有原因仍未彻底区分，不能宣称已经查明最终设备根因。

## 真实路径、语义和资源

BIGANN-1B完整8-byte PQ索引驻留RTX4060 Laptop GPU；真实GPU候选计算/top-R20k，CPU MIQ317路由及地址生成，两个NVMe文件的O_DIRECT读取，原生gather、pinned H2D、GPU整数精排/top10。它是GPU计算原生路径，但由CPU组织I/O；没有运行HBF，也不是GPU直接发起存储命令。

所有确认实验逐qid核对候选位置hash、所需页hash、最终ID和距离。1,024条quality查询的recall@10均为0.960546875。两组开放到达实验各自在相同seed下输入完全相同、全部请求返回；跨seed的加权recall略有差异。细节见[独立测量审核](DIAGNOSIS_MEASUREMENT_REVIEW.md)。

固定8个预分配host slot，通常4条active query。第一轮预算上限为32个I/O线程、32个在途读、32MiB对齐buffer、1GiB LRU；实际pread线程数等于inflight，io_uring为2。后续另用相同cache+read-buffer总预算验证深度64/128，见预算重分配一节。按盘设计为每盘预留一半slot，shared设计可动态分配全部slot，因此两者不只是锁实现不同。b4 depth32每个ring注册1个文件及16个1MiB既有buffer，两ring额外映射合计约16KiB；b3只注册文件，b4 depth16每ring注册8个buffer。未知内核注册元数据不写成零。初始化、注册与预热成本保存但不计入warm serving窗口。

“兼容优化”限于这里实际测试的组合：共享/按盘pread、批量io_uring、固定文件/固定buffer、深度16/32/64/128、缓存与读buffer重分配、gap2/8/32、active4/8。没有声称穷尽所有ANNS算法、布局、内核旁路或HBF前端。

## CPU、I/O等待与队列的边界

|量|实际测量|不能解释成|
|---|---|---|
|进程user/system CPU|完整cohort及drain的getrusage，另有命名worker线程tick|整个内核/IRQ CPU，或延迟的可加分量|
|调用线程与worker CPU|有界细采样：build、submit、credit wait、read、copy、cache、reap|未采样query的精确均值；嵌套字段不能相加|
|native queue|请求admitted到worker开始|内核块层排队|
|pread或异步完成包络|读调用/提交到观察完成|纯设备服务、NAND sense；wall减CPU也不是设备时间|
|入口队列|预定arrival到admission，全部请求保留|设备队列；其p99受输入过载和慢态共同影响|
|块层issue→complete|成功root复现已实际测量，见下文|纯NAND时间；仍包含驱动/控制器排队和完成路径|

1024-query正常确认点如下。表中CPU是每query累计CPU，不能与并发执行的wall time相减。

|配置|QPS|user CPU ms/q|system CPU ms/q|query I/O包络均值ms|p99响应ms|
|---|---:|---:|---:|---:|---:|
|shared pread，depth16，cache0|24.303|26.667|41.278|156.696|523.779|
|按盘pread，depth32，cache0|27.017|24.585|35.450|139.882|573.393|
|注册文件+buffer io_uring，depth32，cache0|27.572|17.197|15.882|138.540|902.954|
|注册文件io_uring，depth32，1GiB cache|27.786|20.365|14.120|138.263|997.259|

另一个未注册io_uring确认点为13.668 QPS / p99 4.726s，发生真实慢态，完整保留。不能拿它作“注册buffer带来2倍收益”的分母。同深度、同cache的两轮64-query控制中，按盘pread为29.843/29.818 QPS、56.430/57.327 CPU ms/q；io_uring为29.782/29.724 QPS、32.242/31.435 CPU ms/q。这才支持CPU节省而吞吐接近的判断。

## 四轮开放到达与完整排空

A为原shared depth16/cache0；B为按盘io_uring+固定文件/固定buffer+depth32+1GiB缓存。均使用同一GPU候选、合页与异步流水线。运行顺序A1→B1→B2→A2；每组Poisson nominal35 QPS、120秒，随后排空所有已到达请求。

|运行|请求数|120s内QPS|包含排空的QPS|全部请求p99(s)|120s后额外排空(s)|120s末未完成数|
|---|---:|---:|---:|---:|---:|---:|
|A1|4243|24.383|24.526|52.939|52.997|1317|
|B1|4243|27.917|15.780|147.743|148.878|893|
|B2|4280|27.942|27.980|32.583|32.965|927|
|A2|4280|24.692|24.721|52.593|53.129|1317|

![Actual unfinished query counts](abba_backlog.png)

B1慢态位于运行后约132.985–245.985s，完全落在120秒到达窗之后。仅报window QPS会隐去最严重的问题。细extent采样上限96query、最后采样完成在91.919s，因此B1慢态的证据来自全量query包络与全程diskstats，不冒充有同窗口逐extent trace。root采集是在此之后才开始，旧SMART窗口也不能回溯解释B1。

**条件差异：**A2在50.484s之后与用户启动的root SMART/procIO采集重叠，另外三轮没有该监测；当时BPF编译失败，并无块层probe。故第二对不是完全一致观测条件的因果对照。所有运行都有有界原生细采样和基础设备监测，不能称为零监测开销的服务容量。

## 慢态的既有直接证据与未定原因

`quality_uring_v1`在22:55:51 UTC开始，前30秒每10秒只完成8–11条query。同期nvme1读带宽约35–37MiB/s，块层read await约30–37ms，有界原生extent完成包络约30–36ms；全机CPU busy约0.6–1.8%。40秒后同一次运行恢复到每10秒272–286条query、nvme1约987–1073MiB/s及约0.70ms read await。

![Actual slow-state timeline](slow_state_timeline.png)

这定位到nvme1请求完成路径，但当时没有root trace，不能继续拆成内核排队、驱动或设备内部。Composite温度约42–46°C、alarm0，没有同期可见PCIe/AER变化；这不支持“明显高温触发”这一简单解释，但不能排除未暴露热机制。hwmon读取本身偶有接近1秒耗时，监测不是零扰动。

本机Ti600固件为ZTA23001。[厂商官方支持页](https://www.ymtc.com/cn/techsupport.html)对应的软件包readme写明后续ZTA23003改善低功耗状态切换与后台刷新；原始readme、HTTP range提取记录及hash保存于[官方固件证据](firmware_support/OFFICIAL_FIRMWARE_EVIDENCE.md)。这是明确的待检验线索，不是本次故障的确定原因。没有刷固件、重启、改变APST或修改设备设置。

两个数据文件最后写入时间均为11月13日，本次诊断为11月18日；不能把本次运行描述为紧接着大批数据写入后的SLC排空。22:50–23:25的可读kernel journal无新条目；这也不排除设备私有维护。

## 成功特权采集后的单独复现

首次collector只成功采到SMART，BPF因指针类型错误未挂载；修复并重新启动后，`privileged_20261118T231642Z`成功挂载8个probe。失败输出、修复前后脚本及哈希均保留。

`nsecs`实际使用CLOCK_BOOTTIME，原始打印标签MONOTONIC_NS命名有误。20组夹逼读确定boot−monotonic偏移约79,319.422266秒，解析明确扣除此偏移，而不是直接拼接时间戳。结束后已重复20组校准，没有发现偏移变化。累计BPF maps为异步打印，差分不是原子的五秒分区；完整语义见[特权采集审核](PRIVILEGED_SEMANTICS_REVIEW.md)。

第一轮为相同优化配置、nominal35 QPS、240秒到达+全排空。8,516条请求全部正确返回，window QPS为28.020833、drained QPS为28.060262，全部请求p99为63.335s，停止到达后再排空63.490s。**没有重现百秒慢态。**因此不能用该正常窗口的SMART或BPF解释早先异常窗口。

校时后，BPF完全包含于该cohort的约300秒内部区间给出：nvme0 issue→complete均值约1.0335ms，nvme1约0.7014ms。nvme1约534万次complete中仅27条可配对insert事件，因此无法给出代表性的内核insert→issue排队分布；缺少insert不是零排队。nvme0有1次overlap计数，不能称为完全无缺失的请求配对。30个cohort内SMART样本未见暴露的thermal/error计数增加；此结论仅覆盖正常窗口。root进程I/O中benchmark是主要连续可见读者，但PID1收割子进程的累计计数跳变不能算作新的竞争流量，也不能排除所有短命进程。

后续480秒20QPS、关闭原生细采样的真实运行已完成：**9,590条全部返回，window QPS 17.8083、drained QPS 11.5140、额外排空352.896秒、p99 361.199秒。**该运行仍有全量query时间戳、BPF与设备监控，并非无监测开销基线。

只在同一运行内部选择正常+360–410s、慢态+430–790s进行比较，不拼接其他工件：

|实测量|正常窗口|慢态窗口|
|---|---:|---:|
|nvme1 issue→complete均值|0.69445ms|29.00135ms|
|nvme1读吞吐|746.514MiB/s|39.854MiB/s|
|nvme1 read-weighted await|0.70136ms|28.99642ms|
|nvme0 issue→complete均值|1.02795ms|1.13526ms|
|全机CPU busy|4.824%|2.067%|
|完成查询/窗口长度|1032/50s|392/360s|

![Same-run root and end-to-end evidence](privileged_lowload_timeline.png)

慢态窗口的36个SMART样本中，nvme1 Composite为319–321K（约46–48°C），Sensor2为320–327K；critical warning为0，thermal transition/time、温度告警计时、media error、error log计数均无增长。未见同量级外部读写或discard洪峰：benchmark连续进程读约30.88GB，其他可见存活PID最多数MB；nvme1 host写约165KiB/s、discard为0。短命进程、内部NAND维护和未暴露的纠错重试仍不能由此排除。

**这一证据定位的是驱动下发后的完成延迟，仍包含driver/IRQ/controller/media，而非纯NAND服务。**两窗口几乎所有请求都无insert配对，不能推断内核排队为零；它只否定“异常完全发生在驱动下发前”的解释。nvme0的完成时间基本不变而吞吐一同下降，与有限query并发等待nvme1后压一致，不能把两个盘的带宽下降当作两个设备都发生同一服务故障。

BPF只覆盖该cohort内部795秒，首2.905秒和尾34.992秒无相应完整区间。恢复发生在root监测结束附近；**不能证明恢复独立于observer，也不能排除监测延长本次慢态。**此前无BPF的慢态说明BPF不是发生降速的必要条件，但不能证明当前六分钟慢段无扰动。所有root监测已自动退出，没有修改固件或设备设置。

## 缓存与普通异步深度的预算重分配

32个inflight是原实验分项上限，不是设备上限。故另设固定1056MiB cache+aligned-buffer预算：depth32/cache1024MiB、depth64/cache992MiB、depth128/cache928MiB，始终2个native ring线程、8个预分配host slot。内核注册/队列元数据及ring映射另计，不能称总内存精确相等。协议见[REALLOCATION_PROTOCOL.md](REALLOCATION_PROTOCOL.md)。

完整筛选depth32/64/128 × active4/8 × gap2/8/32正反两轮，共36×64query；再将d128/a4/g8与d32/a4/g8按正反顺序各跑1024条：

|同active4/gap8配置|1024-query QPS，第一轮/反序轮|recall@10|
|---|---:|---:|
|depth32，cache1024MiB|27.745905 / 27.999579|0.960546875|
|depth128，cache928MiB|28.524804 / 28.472774|0.960546875|

额外收益约2%，没有出现通过增加普通队列深度获得的大幅吞吐跃升；这仍是有限配置下的局部结果，不是物理上限。深度64/gap8短测几乎持平；gap2降低读字节却增加请求/CPU成本，gap32增加读字节，active8未超过active4。深度128+大extent导致的高await伴随1–2GiB/s吞吐及大队列，不能套用单个5ms阈值，把正常高并发误判成此前约40MiB/s的慢态。完整36项均保留于[筛选汇总](reallocate_screen_v1_comparison.md)。

最终depth128组合再运行nominal35QPS/120秒，同原A1/B1的seed与4,243条到达序列：window QPS **28.300**、drained QPS **28.467879**、全部请求p99 **29.145871秒**、额外排空 **29.045223秒**。全部请求返回，候选/输出与原参考一致，recall@10为0.9605232147。该窗口没有重现原长慢态；35QPS仍超过该窗口完成速率并积累847条未完成请求。不能将这个正常窗口与异常B1直接相除并宣称尾延迟改善数倍，也不能声称深度128已经消除慢态。

## HBF适用边界

真实1024-query需求每query为2.640MB候选records、3.718MB唯一64B地址覆盖、42.215MB所需4KiB页、80.027MB含gap的实际NVMe读取。1GiB cache确认点命中率0.931%，读字节减少0.739%；冻结实测query重叠区间的宽松跨query页重复机会为0.1368%，乐观算入已有query计划读取的全部gap页为0.2829%，包括尚未提交/完成的页。这些不是bank-buffer命中率、sense次数或新调度的性能上界。

OCP HBF v0.7.0同时规定64B命令和完整4KiB读取流程；任意稀疏partial-page事务的合法性还需要验证。因此3.718MB只是地址覆盖下界，不能直接宣称HBF带宽节省。规范已有regular累积调度及batch hint，必须纳入下一步基线。完整论证见[HBF迁移边界](HBF_TRANSFER.md)和[独立解释审核](FINAL_INTERPRETATION_REVIEW.md)。

当前可保留的是访问粒度、实际需求暴露、有限credit及计算/I/O权衡问题。pthread/Linux/NVMe提交路径成本、本机SSD完成慢态与最佳gap值不能直接迁移成HBF瓶颈。尚未证明需要改controller，也尚未证明最强合法HBF基线之后有足以支撑新机制的残余。

## 可复核工件

- [协议及测量范围](PROTOCOL.md)、[原生后端与资源](IO_BACKENDS.md)、[源代码审核](IO_DIAGNOSIS_REVIEW.md)。
- [实际结果汇总](FINAL_SUMMARY.json)，生成脚本`summarize_diagnosis.py`只在服务器运行。
- 各套件完整results/manifest/source snapshots、arrival schedule、native_detail.npz、日志、退出码和device/GPU监测位于远端`/home/kexin/native-anns-io-diagnosis-20261118`；原实验目录未覆盖。
- [完整证据包](native-anns-io-diagnosis-20261118-evidence.tar.gz)与[逐文件SHA256清单](ARTIFACT_MANIFEST.json)保存全部源代码、原始测量、失败尝试及审核；外部BIGANN数据/索引文件不重复打包。
- 所有细采样和设备观察均保留覆盖范围及开销限制，异常点和初次BPF编译失败均保留。
