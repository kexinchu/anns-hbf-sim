# B/C 原生闭环验证结果

2026-11-23。**停止用旧 top-8 未覆盖或弱默认实现作为新 FTL/controller 的动机。本轮没有得到一个经过这些强基线后仍成立的 HBF 特有反例。** 已测到明显的读取量、搜索推进与吞吐取舍，但它们发生在现有 CPU/NVMe 软件方法之间，不能直接计为新机制的优化空间。这也不是“所有 B/C 问题已经没有空间”的证明；GPU 规则扫描/筛选与物理 HBF bank/sense 仍未由本轮测量。

实际执行的是四个原生家族，而非重排旧 trace：[AiSAQ](https://github.com/kioxia-jp/aisaq-diskann)、[Starling](https://github.com/zilliztech/starling)、[Octopus C5 的论文与组合实现](https://arxiv.org/html/2602.21514v2)、[当前 PipeANN](https://github.com/thustorage/PipeANN)。使用各自兼容的编码、导航、布局、宽度和缓存控制。Starling/Octopus 的普通静态整页缓存是本地兼容扩展；正确性修复、缓存上限修正、完成长度检查及当前 Pipe 版本均明确记录，不把本轮配置冒充各论文的默认实现。

同一 SIFT1M、FP32/128维、squared L2/top10，256 条调参查询，1,024 条确认查询。确认 cohort 是此前已暴露的研究查询，不称为全新 holdout。32 个档位覆盖四家族 × 并发1/8 × 内存256/512 MiB × recall下限0.95/0.99。预算为**实测全进程峰值 RSS 上限**，并未实施 cgroup；查询吞吐包含加载后从查询到 top10 的实际搜索，排除索引加载、缓存构建、512-query warmup 和结果文件导出。所有 native workers 限于 CPU32–39；内核服务及其他用户负载不是硬隔离的。

573 条历史调参记录用于筛选分支，其中旧实现的失败与无效记录保留且不参选。随后146个候选按三轮重新交错复测，444/444项有效，只用这批新测量选参数。测试前冻结配置、输入、索引、缓存训练输入/排名、二进制及运行库指纹；五轮确认180/180项有效，14/14完整查询计数、34/34详细profile有效。全部32档位在五次运行中均达到其目标和内存上限。五轮参照 post/pre 为0.9912、1.0060、1.0148、0.9786、1.0514，未触发预设15%标记；这不证明设备绝对平稳，也未用参照归一化QPS。

**主要结果：512 MiB、8并发。** QPS为五轮中位数；读取量为每轮1024查询的平均实际提交host bytes，再取五轮中位数，1KiB=1024B。所有读取成功完成。Recall显示五轮最小值，不是声称跨方法实际召回完全相等。

| 方法与本轮选中配置 | Recall门槛 | 实际Recall≥ | QPS | 读取KiB/query | 峰值RSS MiB |
|---|---:|---:|---:|---:|---:|
| AiSAQ full-resident，hybrid125k | .95 | .96885 | 3,309 | 139.3 | 432.4 |
| Starling＋60k页缓存，W32 | .95 | .95684 | 4,684 | 63.3 | 453.7 |
| Octopus＋60k页缓存，动态宽度 | .95 | .97148 | 3,649 | 59.7 | 452.6 |
| PipeANN RaBitQ8，50%导航，W8 | .95 | .95850 | 7,202 | 88.9 | 433.6 |
| AiSAQ full-resident，hybrid125k | .99 | .99404 | 2,249 | 254.3 | 434.0 |
| Starling＋60k页缓存，W16 | .99 | .99502 | 2,661 | 117.0 | 454.1 |
| Octopus＋60k页缓存，动态宽度 | .99 | .99482 | 2,290 | 113.4 | 454.2 |
| PipeANN RaBitQ8，10%导航，W8 | .99 | .99521 | 2,758 | 245.8 | 290.5 |

完整1/8并发、256/512MiB结果、五轮原值、QPS范围和per-query wrapper延迟见 [all_cells.csv](final-analysis-v1/all_cells.csv)。Wrapper延迟不含排队等待分配worker，不能解释为在线到达的p99 SLO。这里的内存是相同上限，不要求各实现消耗同样字节。磁盘空间没有等额化：上述AiSAQ原生索引约4.128GB，两个page家族约0.928GB；Pipe的两种导航配置分别约1.115/0.997GB。逐文件账本见 [index_storage.json](final-analysis-v1/index_storage.json)。

在.95门槛，Pipe/Starling吞吐比为**1.538×，配对bootstrap95%区间[1.492,1.684]**，通过预定至少10%的门槛；Pipe同时多读约40.5%。在.99门槛，Pipe读取约2.10倍字节，而吞吐比只有**1.037×，[0.978,1.069]**，不支持至少10%的优势。更少读取并不保证更高吞吐；现有缓存、压缩、导航和流水线已经产生不同的工作点。跨家族改变了图、表示、执行与资源分配，不能把这个差值单独归因为流水线的因果收益。

**普通缓存消融已经解释了大量“残余”。** 下表仅关闭同配置的静态整页缓存；保留布局、搜索参数、相同预算上限和全部返回结果。每个缓存设置内部，五轮逐query读取计数一致；开关缓存改变物理miss计数。4组×5轮×1024查询的ID与距离逐字节相同；profile的搜索波次和每波逻辑请求地址也一致。

| 方法 / 预算，T8，Recall≥.99 | 无缓存→有缓存 B/query | 读取减少 | 吞吐倍率 | 配对95%区间 |
|---|---:|---:|---:|---:|
| Starling / 256MiB | 276,856→180,952 | 34.6% | 1.445× | [1.435,1.485] |
| Starling / 512MiB | 230,844→119,836 | 48.1% | 1.700× | [1.650,1.762] |
| Octopus / 256MiB | 215,276→173,252 | 19.5% | 1.184× | [1.159,1.243] |
| Octopus / 512MiB | 209,716→116,160 | 44.6% | 1.716× | [1.531,1.755] |

四组都通过10%门槛。这是已有算法加普通host页缓存的实际收益，不需要HBF bank-buffer租约、FTL或controller修改。它不等于证明所有剩余miss都不可消除，也不把无缓存、闲置内存的对照称为最强基线。

**依赖已测，但没有伪造统一“轮数”。** 对512MiB/T8的两个召回档位：

| 指标及其语义 | .95配置 | .99配置 | 覆盖 |
|---|---:|---:|---|
| AiSAQ graph阻塞批次/query；外部PQ批次均为0 | 6.358 | 10.433 | 独立counter1024 |
| Starling logical waves / 实际含miss的waves | 3.295 / 3.011 | 4.387 / 4.160 | timing1024，五轮一致 |
| Octopus logical waves / 实际含miss的waves | 9.428 / 7.648 | 11.402 / 9.647 | timing1024，五轮一致 |
| Pipe每query最深first-discovery链的均值 | 2.688 | 4.188 | profile32 |
| Pipe按native时长加权的host-observed inflight | 4.115 | 5.823 | profile32 |

在.99配置中，Octopus比Starling少读约3.1%，却有约2.32倍实际miss waves；观测中位吞吐较低。Starling/Octopus倍率1.162的区间为[1.089,1.318]，**仍没有通过“至少10%”的预定门槛**，不能把中位差16.2%写成已确认的至少10%收益。不同波次/发现链都不是统一语义DAG的深度，也不能相互相减当成新机制可消除的依赖。

32-query时间线中，.99 Starling的实际host等待调用占wrapper总时间49.0%，Octopus为46.3%；AiSAQ六配置的graph调用占比69.6%–83.3%。这些时间包含软件、syscall、排队、调度和完成处理，不是纯NVMe服务时间。Page原生`io_us=0`仅是未维护的字段；未导出query-begin的部分保留为unclassified，未冒称导航或CPU时间。Pipe的completion是host观察时刻；.99配置未展开请求占profile字节0.663%、重复页占0.051%，这些也不是全cohort的可实现延迟收益上界。

**三份独立审计均通过。** [FP64审计](final-analysis-v1/fp64/REPORT.zh.md)核验218个selected/辅助case的1,895,040个距离项，逐值与原始向量重算完全相等，最大误差0，ID唯一性、范围、排序、严格recall均通过；另10个参照也通过。[AiSAQ审计](final-analysis-v1/aisaq/REPORT.zh.md)的42份字节证书、6组stage对账通过，所选full-inline布局无外部PQ请求；其cache列表在重复、counter、profile中一致。这里AiSAQ冻结的是policy/训练输入，列表逐进程重建，其训练峰值仍计入RSS。

[Page审计](final-analysis-v1/pagesearch/REPORT.md)核对640条profile查询、4,875个waves，以及100次timing的计数；每个wave的重复时间戳仅计一次。[Pipe与统计审计](final-analysis-v1/PIPE_AND_FINAL_AUDIT.md)核对40次timing本臂字节和256条完整profile事件。Pipe counter与timing确有少量答案和较多读取量差异，双方均独立正确；本报告的字节使用各自正式timing计数，没有拿counter的读取量替换，也没有从一次后续counter或不同batch的profile宣称隔离出的插桩开销。

统计采用相同block索引配对重采样，穷举5^5=3125个样本，报告ratio-of-medians及五个配对比值。只有全部质量/内存合格、无预设漂移标记、95%区间下界>1.10才称通过10%门槛。五轮和单台共享SSD限制了推断；跨方法多重比较区间没有family-wise校正。所有原值、失败历史和分析来源均保留，不删慢轮，也不对设备阶段漂移作事后修正。

**停止范围与未覆盖边界。** 本轮结束后，不再推进“旧top-8覆盖不足⇒必须改controller”或“默认page search/默认轮询慢⇒HBF特有瓶颈”的方案。要声称整个B/C设计空间耗尽，现有证据还不够：

- 当前Pipe read-only路径尚未实现persistent read-cache组合；page家族尚未穷尽node＋page联合缓存与动态准入；有限调参网格不是全局最优证明。这些是仍可能由普通软件解决的空间，不能先归给新硬件。
- B原先的GPU规则扫描对更强筛选，需要同GPU、同精度/预算的完整pipeline对照；本轮CPU图搜索不完成该门槛。SIFT1M也不是超出GPU显存容量的HBF部署案例。
- 旧HNSW M16、resident adjacency、8向量/页的trace与当前含图R64索引不同；不能直接减去旧trace读数宣称逐事件消除了同一witness。当前是在相同语料/查询/质量约束下重新闭环产生请求。
- NVMe逻辑页不是物理NAND页或HBF bank。本轮没有sense计数、物理bank映射、GPU执行或新的内核/设备分离测量。前期SSD长时间降速的根因仍未确定，不能据此预测HBF上哪部分会消失。未使用尚未校准的HBF性能模拟器。

因此，**没有合格的新controller/FTL反例，就停止该具体方案；保留可复核的已有方法取舍，不把它包装成HBF独有矛盾。** 这项结论既不是新机制胜出的证明，也不是对整个HBF＋ANNS论文方向的全局否定。

复现入口：[REPRODUCE.md](REPRODUCE.md)、[冻结选择](final-v1-selection.json)、[全部32档位](final-analysis-v1/all_cells.csv)、[独立统计](final-analysis-v1/final-comparison.json)、[原始证据包](evidence/final-native-results-v1.tar.gz)。证据包123,534,217B，SHA256=`a5e69b8541907c28a26d038c1d738434caa376baae04044304d5c3f0b6e23d36`。原始索引、二进制、源代码和部署依赖仍保留在两台服务器的独立实验目录。
