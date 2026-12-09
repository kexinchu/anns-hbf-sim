# 独立审核：2026-11-24 最小架构实验

状态：**有条件完成独立审核**。A/B/C已完成测量的质量/预算/时间与gate、9bit原生RaBitQ、父isolated CAGRA 12pass、两份隔离profile、固定full-drain字节下界均已核实。B最后合法coupled L512 baseline已完成并独立审核；全部4096 expanded-path原始二进制仍未同步供独立复算。这些缺口不允许宣称全局最优、穷尽最强基线或HBF性能结论。本文下面保留逐轮检查与修正记录，旧pending以末尾最终状态为准。本审核只读源码、运行本地CPU检查，没有启动GPU或远端负载。

## 最有实质的修正

1. **C 的整个 512:4608 不能称未观察的 holdout。** `c/evidence/direct128-native-v2/config.json` 与 `direct128-sgemm-v3/config.json` 都是 start=512、count=128；其性能被用于选 SGEMM，最终 4096-query 测试包含这 128 条。没有发现 cache rank 使用测试查询：源码的排名构建只读 0:512。这是实现性能选择与最终样本重用，不能偷换成缓存训练泄漏或宣告整个实验无效。报告已追加 512:640 的 pilot 重用披露；需要未用于这次选择的数字时，可以用既有 640:4608 的答案和逐窗口时间线另算，无需新增 GPU 实验。路由质量参数是否保持 tune-only，应与实现选择分开叙述。
2. **RaBitQ 的两遍计时不等于两遍完整答案存档。** `a/rabitq-evidence/rabitq_laion.cu` 在循环中反复写同一 host IDs 数组，循环后才保存 `.i64`。本地可独立检查最终一遍的 4096×10 IDs、已有 per-query recall 向量以及两遍计时；不能声称两遍全部返回值都经过独立逐 query 审核。它仍然提供 resident-only 可行点，不能因此升级为全局最快系统。
3. **C 报告将 A6000 显存写成 HBM。** 原“C-direct在HBM仅保留…”已修正为 GPU 显存。协议对物理设备的限定是正确的，不能在结果段恢复错误称谓。
4. **正式端到端比较必须等 prefault 后的 CAGRA 结果，不能复用早期未 prefault 的性能。** 当前 `shared/cagra_endpoint.py` 已在同一 raw memmap 上逐逻辑页只读 prefault、分开记录启动成本，下一 128-query 窗口在上一结果后进入；但最终运行、输出、profile 和 gate 工件尚不齐全。本次只审核了实现约束，没有认证未来结果。

## 已直接核实的证据

可运行 `review/local_cpu_audit.py` 重现，输出为 `review/local_cpu_audit.json`。

- RaBitQ：存档 ID 共 4096×10，全部在 [0,10004480) 内、每 query 十个 ID 唯一，文件 SHA 与其 audit 一致；驱动 SHA 与 frozen.json 一致。两个 timed pass 都恰好覆盖 32 个 B128 batch，分别复算得到 2597.7177、2596.2496 QPS。已有 per-query recall 向量均值 .96767578125 与报告一致，随后同步完整 GT SHA `1fef74b6b6ceea71c2961652f568799bb4f8ebf1c3b46aa069e867c0e4d96668`；从存档 IDs 独立重算 recall=.96767578125，完成这一质量核查。
- C-direct：3×4096×10 返回 ID 合法且三遍逐 ID 一致；analysis 中 `answers_sha256` 对应数组 payload bytes，不是带 NPY header 的文件 SHA，已明确口径。96 个 window 时间线覆盖完整 3 遍，各窗口 128 query，窗口顺序不重叠。逐 window wall 与实际 transferred_bytes 复算吻合报告的 QPS 和每 query 95,707,254 B。
- C 的 P1/P2：各三遍 128 query，存档共 384×10；两个实现的有序 IDs 完全一致，各自三遍也一致。它只是有限窄控制，不是 4096-query 外推。
- B：三个 formal summary 的 median、QPS、8 GiB algorithm budget、1 GiB pinned budget、prefault 后 major faults/inblocks 为零，内部数值一致。`full_path_equivalence.json` 声明全部 expanded sequence 和最终 IDs/FP32 距离相同，但本地当前没有全部 compact expanded 二进制及返回数组，不能将作者的摘要提升为独立逐项复算认证。
- 8 条完整 corpus CPU FP64 GT spot-check 的证据已保存；这支持 raw squared L2 的正确来源，不等于独立重算了所有 4096 query 的 ground truth。

## 源码语义与资源检查

**质量与冻结。** A 的 endpoint driver 对两个 precision 使用同一 nprobe1408，R 与内部 batch/refine 独立选择，cache train0:256、endpoint tune256:512、最终cache train0:512，测试512:4608。此分割在实现上清楚；本地缺 `a/endpoints-v2` 正式数据，因此尚不能确认每条选中配置/质量/资源。A 的 README 仍有已过时 pending，应以独立结果工件为准。RaBitQ build/search 的查询无旧 IP lift 或归一化；driver 没有显式 metric 参数；随后归档并核对 header SHA，`ivf_rabitq.hpp:50` 继承 `common.hpp:112` 的 `L2Expanded` 默认值，raw squared L2 语义已确认。

**预算。** RaBitQ 将 RMM 和 RAFT workspace 都指向 8 GiB−64 MiB limiter；C/CAGRA 的 CuPy reuse pool 上游为相同 RMM limiter，reserved 块计入；device cache map、staging 和必要 query/candidate state 都有计费路径。C 的 8,445,736,199 B 是 allocator peak，不能叫整卡连续测得的 physical peak。CUDA context、库内非 RMM 分配和采样物理用量须分别列出；本审核没有证明所有 native 库都不存在未跟踪的 transient allocation。当前实际是 48 GiB A6000 上强制算法预算，不是实体 8 GiB 卡上的 out-of-core 验证。

**输入窗口与供给。** C/CAGRA 正式 loop 在每个 128-query window 内形成实际请求、CPU gather、H2D、GPU 消费并回传结果；没有在服务时借用未来 window 路由。PageStore 三槽在消费 event 完成前不复用，同一 full-page C++ memcpy 供给有六 workers，加 producer/main 符合声明的最多八活动供给线程。父线程 BLAS、库 helper threads 与供给 workers 是不同口径，不能只列一个总“CPU线程数”省略解释。

**cache。** C 的 rank 构建用训练 query 的 page frequency 加固定 seed 未见页顺序；CAGRA 由训练 candidate pages 建 rank；B 使用训练 query 和固定一跳图信息扩充，均未从本地源码看到 evaluation popularity。已有 rank 文件在运行时被直接读取，因此最终证明应保留 rank 生成脚本、训练区间、rank SHA 和实际加载 SHA；声明“train only”不是独立重算排名。

**visibility gate。** 当前 wrapper 按 `max(previous_virtual_end, actual_copy_submit)` 累计虚拟串行服务，真实 H2D completion 仍被消费端等待，槽释放依赖实际 GPU 消费。它施加人工可见性延迟，不能让真实 host/PCIe 变快，也没有建模 NAND sense/bank。计时应同时列实际 copy、injected wait、wall 和资源保留；不能称指定 GB/s 为已实现的 HBF 带宽。当前只完成源码审核，没有为最终 gate 运行作通过声明。

## 对最终结论的约束

可以说：在 **LAION10M/8 GiB 算法容量、B128 window、raw L2、recall≥.96** 这个点，作者原生 resident IVF-RaBitQ 已提供不读外部 raw 的可行配置；若进一步完成 CAGRA 实测，它可能是更强竞争者。B 的外部逐扩展读取可由 resident navigation + terminal refine 在这个容量点大幅减少；C 强制完整 route-page drain 比候选筛选读取更多数据；这些收益无需先改 controller。

不能说：

- 最强兼容基线已经穷尽，或 `.96` 以上不同 recall 是严格相同质量/相同候选语义；B capped64 尤其改变了候选集合，必须和 earlier exact all-expanded control 分开。
- B 的 12.06× raw-read reduction 全部由一个“去除过早固定决策”的新机制造成；其比较同时包含 resident adjacency、候选 cap、packed raw layout、coalescing 和不同剩余 cache 容量。
- C 的 P2 反例推翻了取消无关预取、块到达局部 PQ、适应性提前停止或另一种存储布局；P2 明确强制 drain，C-direct 又是不同完整扫描语义。
- GPU event elapsed/阶段和等于 active GPU busy、SM 利用率或硬件下界；重叠阶段不能求和当 wall。C 当前 nsys 未产出 trace，只有 event envelope。只有最终真实 profiler 工件才能支持 busy union。
- 人工 visibility-rate endpoint 预测 HBF QPS；4 KiB payload pages 等于物理 SSD/HBF page/bank mapping；host prefault 等于 GPU cache 命中。
- 10M/8 GiB（约859 B/vector）的 resident 可行性证明 1B/80 GiB（约86 B/vector）也成立，或本点否定整个 HBF 研究空间/证明必须做新 controller。

## 待补后才能关闭的项目

- 最终 CAGRA cache/no-cache prefault 后配置、输出、资源/故障统计及实际 profiler/gate 工件；保留失败和早期版本。
- A/endpoints-v2 frozen/tuning/formal IDs/summary；当前本地缺失，不能签 A precision 比较。
- 完整GT已同步并独立重算RaBitQ/C质量；B 全路径/答案仍可在 GPU 计时完成后读取 compact 原始证据复核。
- R32 最后有限 L1536/R128 调参结果。若仍不满足 tune floor，只能拒绝这两个 subset 配置，不代表完整 R32 重建或 macro/local graph 不可行。

这些等待项不阻止先报告已有 resident-only 可行点，但阻止宣称“所有设计都经过独立实测审核”“全局最强基线之后已无空间”。

## GT到位后的CPU复核

`review/quality_recomputed.json` 保存从原GT和答案直接计算的结果。C全4096 recall=.97138671875；排除参与性能pilot的前128条后，640:4608共3968条recall=.971522177419，单侧95%正态近似下界=.969355739495；三遍service QPS=115.840481/115.885012/117.012994，每遍实际bytes=379,742,257,152。该子集结论没有因披露pilot重用而改变。所有这些计算只读本地工件，不产生新GPU计时。

## A/B 正式工件到位后的追加审核

`review/a_b_gate_audit.py/json` 已完成本地 CPU 重算：A 33 个成功 case、90,112 query 输出（含 tuning/正式两遍）全部 ID 范围/唯一性、原 GT recall、B128 覆盖、时间汇总和算法/pinned 预算一致；失败 case 没有伪造成功 summary。原 endpoints-v2 冻结的 PQ128 inner32/stream、PQ256 inner128/stream 确实是其有效 tune 行的最大 QPS 选择。

A 的实际正式质量为 PQ128/R2048 .972216796875、PQ256/R64 .9787109375、PQ256/R32 .9728515625；所有实际 test 重复均通过共同 .96 下限。有限 gate 和无 gate 的实际 bytes 有几页差别，不能说请求 trace 逐位一致；对应返回质量保持一致。用返 ID/质量和实际 bytes 对照即可，不需伪造恒定请求集合。

640 个 gate chunks 动态检查了：虚拟起点=max(previous_end, copy_submit)、deadline 时长符合真实源码的舍入方式、grant≥deadline、grant≤消费提交、累积 bytes 与实际 miss/H2D bytes 一致；没有 missing pages 的窗口也没有虚拟 gate chunk。槽安全仍是源码中的 producer `done.synchronize()` 依赖证明，chunk 日志没有 slot ID 和消费完成 timestamp，不能声称逐槽生命周期由 trace 完整复现。

**Gate 有两版真实运行源。** PQ128/1GBps 记录 SHA `116f967f71dddd67af20f8e1c4c7cce481c2eba0c3964b4919927cc15298aaff`，高精度两 case 为当前 `e1f6578533295841e299e94e6d408c1545048ebda781646125bcc9d985c7a044`。仅将当前 `import time,math`/`math.ceil` 还原为 `import time`/`int`，即可精准重建旧 SHA，存于 `review/rate_limited_store_116f_reconstructed.py`。旧版 512 chunks 中部分虚拟时长比理想 bytes/rate 短 1ns，另外128 chunks新ceil版无短缺。因此不能写“同一冻结 gate 源、所有 duration 严格≥理想值”；这是明确的纳秒舍入差别，不足以解释所观察的数百 QPS 排序反转。

B 归档中 53,280 query 输出（含 warmup/tune）已逐条对原 GT 重算。三个正式配置四份输出（warmup + 3 timed）分别稳定为 .9693115234375、.9667724609375、.9667724609375；两个 capped C1/C4 所有正式输出逐 ID 相同。最终 R32 tune geometry=.942578125、locality=.950390625，均低于 .96；不进入匹配质量的性能胜负表。**B 全4096 expanded sequence 的 compact 二进制仍未在该归档中，现有 JSON 是作者自审结果；本审核不冒称已独立比较那些路径。**

## 同卡干扰检查与待隔离复测

A 已同步36个 config 的初始整卡已用显存统一为 400,359,424 B；成功 pass 结束的 physical_used−RMM_current−initial 仅约8.09–12.23 MB。C 正式及主要配对 config 初始同为400,359,424 B；B三正式配置所有记录的 context_bytes同值，pass后整卡用量稳定。这些边界样本没有出现父CAGRA verified套件的异常，但**不能替代持续NVML证明全程无外部GPU工作**。

父 `verified_trained/no_device_cache/rate500MBps/qualityR128` 初始已用显存分别约15.487/21.827/15.151/8.703 GB。它们不能被解释为正常自身400 MB CUDA context；这些吞吐和profile均应作为疑似受同卡干扰的诊断工件保留，暂不能加入稳定正式性能主表。配置质量/返回 ID 并不因此自动无效。待空卡监控下隔离复测后再审核对应吞吐/profile，不用异常测量推导 GPU intrinsic busy/bandwidth 上限。

## 根 RESULTS.md 草稿审核

当前根报告已正确区分：不同recall但共同下限；C pilot重用；B复合组织改动；P2强制drain的有限结论；额外dense配对不是padding；人工gate不是HBF预测；10M/8GiB不能外推1B/80GiB。当前数字和已审核A/B/C工件吻合。排序反转应始终限于**这两个/几个PQ精化配置**，resident-only RaBitQ仍为必须保留的更强竞争者；没有建立“控制器修改后才可解决”的残余。

新9bit RaBitQ与父最终隔离复测尚未进入本次完成范围；旧verified套件不得以“verified”目录名替代干扰核查。

### Gate 实际可见性按精确整数再核

进一步使用1GB/s=1 byte/ns的**整数**递推 `ideal_end=max(previous_ideal_end,copy_submit)+bytes`，不复用原实现的浮点舍入。640个chunk实际grant全部不早于理想deadline；最小slack为PQ128 71,789ns、PQ256/R32 63,846ns、PQ256/R64 70,040ns。因此可以说观测的实际可见性满足同一1GB/s约束；不能说旧版内部服务duration每个都严格不少于理想值。旧版有3个chunk内部duration短1ns，但实际host grant的余量覆盖该误差。两份作者归档的源也已独立验证文件SHA。见 `review/gate_exact_integer_grant.json`。

A cap0/cap1直接ID比较：低PQ128的8192行完全相同；高PQ256/R32有2行不同，分别是qid1217的两次重复，逐query recall相同。作者另核这四个替换ID对应原始向量逐位相同；原始向量没有纳入本次本地审核，因此本审核只独立认证ID差异及质量一致，不借作者的JSON伪装自行核对raw内容。


## 最终有条件结论

新增 `review/resident_isolated_audit.py/json` 已独立核实：9bit原生RaBitQ的四点tuning、冻结赢家、最后4096query输出对GT recall=.9744384765625、两遍计时2792.857/2806.690QPS、RMM峰值6,121,777,411B；199次monitor只观察到本驱动GPU1子进程。它仍只有最后一遍IDs存档，不升级为两遍答案一致性验证。

父isolated CAGRA四case×3pass全部49,152个query输出对GT通过，返回ID都来自各自实际候选；每个B128窗口的候选page union与request SHA、实际bytes、阶段顺序、完整drain、预算和prefault故障统计一致。96个500MBps gate chunks按2ns/byte整数deadline复核全部实际grant合法，最小slack84,129ns。188次GPU监控的主四case进程均为记录的orchestrator直接子进程；GPU1未观察到外部进程。R128同段其他GPU短任务可能造成共享host干扰，完整6233/8558/8538QPS范围应保留且只作辅助质量控制。无cache约11.3k、trained约11.9k取代早期异常verified的巨大差异，不能保留旧cache收益解释。

`review/profile_bound_audit.py/json` 用独立NumPy整数段积分，直接读取两份isolated SQLite并按目标进程/NVTX窗口裁剪，复算所有profile并集和重叠均与主报告吻合。raw profile返回128query答案与正式C首128query逐ID相同。profile只代表有profiler的单128窗口，不代表4096平均利用率；目标活动coverage也不是SM利用率或整卡busy。

固定full-drain字节下界直接按96条window记录重算，每遍367,297,126,400B，实际392,016,912,384B，固定策略字节最多再减6.3057958%。给每个window免费理想raw缓存直至全部8GiB、忽略metadata/workspace是**合法而宽松**的oracle下界；它没有承诺真实缓存能达到，更不限制别的ANNS策略、外层压缩/计算、sense次数或端到端加速。所需11.9kQPS对应至少1.067098585TB/s delivery只是假设该固定策略和目标速率的必要条件，不是HBF预测。

**通过范围：** 所有上述已完成工件的局部事实、质量下限、资源口径、实际返回、人工干预语义及主报告数值解释。本轮不再以不同agent的摘要替代这些直接核对。

**仍缺：** coupled L512在训练中已合法，最后正式baseline受外部GPU任务影响尚未完成；因此B的1.33×只能称两个已测合格配置之比，不能称相对最强coupled。全expanded-path equivalence目前仍是作者自审加源码审查，非本地逐路径独立重算。全局最优/所有兼容实现穷尽、物理HBF吞吐/bank/sense、1B/80GiB迁移能力均未建立。无需为完成本次有条件审核无限等待新GPU实验。


## 最后 L512 baseline 关闭

`review/b_l512_audit.py/json` 从原 GT 和全部 warmup+3 timed 返回值直接复算，16,384条输出逐ID一致、recall=.960791015625；三个wall=2968.77/2843.65/2850.79ms，median QPS=1436.794713044。algorithm peak8,426,356,736B、pinned16,777,216B满足预算；prefault后majorfault/inblocks全0；410.470947page/query是warm+timed统计口径。GPU日志36条记录实为34周期sample+pre/post两条，未观察到外部同GPU PID，pre/post均空卡。

L512的经验均值符合预先约定的.96门槛，因此撤销“resident split胜过最强已测coupled”的速度结论；resident L768/cap64少读约8.1倍但1150.66QPS低于1436.79QPS。L512 query级单侧95%正态近似lower=.958405172106，不能将点估计合格宣称为未知query分布的质量保证；也不能在结果出来后临时使用置信下界规则排除合法基线。

**最终状态：已完成本轮所有要求的测量工件审核，无剩余待运行baseline。** 全expanded路径作者自审的独立证据限制、有限NVML采样、非全局最优和非HBF物理证据这些适用边界继续保留。主报告撤销速度优势、保留读取/依赖减少的修正符合证据。固定full-drain缓存结论应限制为传输字节的量级，不能从6.31%bytes界推出全部缓存/调度时间收益上界。

最终根报告回读与关闭：`RESULTS.md` SHA256 `869ab49519fc4b8824788cc3dd083d3b84e617e723015bcf620091a29d59004e`。最后L512、更窄的缓存字节结论及host backing不等量的说明均已到位。
