# 缓存补强源码交叉审查

2026-11-23。先验条件见CACHE_BASELINE_ADJUDICATION.md。只读审查，未运行测量或修改作者代码。审查对象分版本，不将编译中working tree和冻结binary混为一谈。

## AiSAQ：冻结cacheplus-v2

审阅实际`cacheplus-v2-control.patch`及本地cache_plus.py、cache_plus_init_fix.py、trained_cache.py、trained_cache_metadata.py、run_case_cacheplus_v2.py。当前source已继续加入v3 completion guards，因此本审查的缓存/训练结论只绑定v2冻结patch；未来v3需核对其增量确只涉及I/O成功完成守卫。

- Uncap由BC_CACHE_UNCAP_BFS=1显式启用；未设置保留上游10%cap。新cap最多到_num_points，属于允许使用更多既定内存预算的本地可选扩展，不是官方默认或新算法。
- Hybrid在原native sample-query selector输出上只保留正访问计数节点，然后从native BFS候选补齐，以seen集合去重；目标min(requested,N)，不足目标显式失败。请求BFS的goal+positive候选数提供重叠余量，前提是native BFS能到达足够唯一节点；不能默默把不足容量标满。
- V2仅在AiSAQ/sample-training路径提前初始化原生PQ cache、medoid/PQ reader contexts，且通过bc_init_before_training保证只初始化一次；默认BFS保持旧次序。此项是本地入口正确性修复，不是训练策略收益。
- Adapter明确记录requested/actual nodes、positive数、BFS补齐、节点IDs hash；query prewarm仍公共512。sample/hybrid的公共512训练以及page family的native base-sample训练都是合法的不同策略，不能混称等训练量。
- 已有01配对32query证据：full hybrid125000（39901positive）及auto sample1000的两臂缓存IDs和query IDs/distances一致；full两臂RSS410480/412608KiB，auto72628/73056KiB。它支持路径正确与配对一致性，不是全配置性能结论；auto样例recall .909375不满足正式目标，不能作为.95点。
- sample训练、BFS fill与cache装填都发生在native进程生命周期中，整体高水位RSS计入serving可行性；单独training_seconds只覆盖selector，不能冒充完整cache构建成本。启动到退出包含额外步骤。

**裁决：缓存策略/预算扩展在语义上可接受；最终名称必须包含本地扩展/修复。冻结v2的完成字节未因本审核而获准称为逐CQE验证；v3完成守卫仍由作者交付核验。**

## Page reader：static4KiB cache + distinct修复

审阅实际02的starling/src/linux_aligned_file_reader.cpp、include/linux_aligned_file_reader.h、src/page_search.cpp及本地patch_static_page_cache.py、patch_distinct_topk.py、run_case_pagecache.py、make_static_page_cache.py。Octopus使用同一补丁结构；最终需逐binary hash绑定回归结果。

### 源码已满足的条件

- page payload与offset→slot映射属于单个reader对象，装填后不再写入；query使用find与memcpy，只读共享。每请求miss vector、AIO cb和buffer由原query线程持有；计数为thread_local，未引入共享热点counter。适用范围是当前单graph、只读、一次open生命周期，不自动承诺同reader重开不同文件或在线更新。
- 命中完整复制4096B到调用者原buffer，而非把shared cache内存直接交给可修改邻居内容的search。混合批次仅向AIO提交miss，返回miss数量。all-hit返回0，get_events(0)直接返回；调用方保留原frontier集合、原buffer对应关系和前后轮mate计算，不跳过已缓存页的伴随节点。
- io_submit必须返回exact n_ops；io_getevents必须返回exact n_ops，且每个完成res==4096、res2==0，否则进程失败。计数在submit/完成校验前递增，但失败运行不会产生可接纳结果；对于完整成功运行，其miss/completed计数有真实完成守卫支持。固定4096长度使计数×4096有效；不能推广到任意长请求。
- 这些cache只挂在submit_reqs/get_events路径；普通FP32 page_search正式query走此路径。blocking read仍为原native，作者确认用于setup（load/medoid/cache-list），不属于本cache的查询计数覆盖。Adapter禁止与native nodecache同时使用，因此不能把此结果称为nodecache+pagecache联合测试。
- n_4k/n_ios仍在search层按原frontier递增，含RAM hits；driver每query用TLS差值分别导出physical_pages、completed_pages、page_cache_hits、physical_io_batches。预加载不走这些counter，warmup被query前后差值排除；没有依赖全局counter reset或线程进入顺序。成功case可核对logical=physical+hits、physical=completed。
- 新distinct逻辑位于full_retset按distance完整排序之后、截断K之前，用set选择首次出现的ID。保留原distance comparator及原生`t<K`退出守卫（第一处普通page_search已核对）；不是对已返回的10条做posthoc dedup。set仅作membership，不按hash遍历顺序输出。每queryset的CPU/内存开销处于timed search且计入RSS。
- 静态page ranking由冻结训练访问计数按同一C5 partition映射聚合；没有使用test/profile挑热页。排名包含未访问页的deterministic tail，需报告positive_pages及实际缓存页数，不能把zero-count尾部说成学到的热页。训练memL16与服务memL变化可以作为固定缓存配置，但必须披露，不能写成各配置同参数重新训练。

### 当前证据与待关闭项

- 旧reader-cache binary报告：Starling logical2747；mixed1373miss+1374hit；all0miss；Octopus logical2586；mixed1292miss+1294hit；all0miss。三种模式均逐字节匹配旧cache0输出。该fixture用profile offsets刻意造hit，只用于代码覆盖，绝不可作为正式cache训练或性能数据。
- 作者确认这些fixture实际-T4，不能写成已验证T8。新distinct binaries仍需绑定最终hash重跑zero/mixed/all-hit，并补T1/T8及曾重复ID的真实query回归。旧native-node-cache的invalid结果继续作废，不能用新输出补算其旧时间。
- Adapter已有logical/physical字段和等式检查，但初稿scope中的“4KiB requested pages are host traffic”不准确：logical含RAM hits，只有actual submitted miss是host storage traffic。已要求作者纠正；n4k不能作为cache版物理读取量。
- 全部cache payload、hash表、预加载临时buffer、线程scratch以及原native状态纳入peak RSS；不能以page_count×4096代替总内存。setup预加载时间/读量单列，查询时间包含lookup/copy/miss-vector管理。最终测量需按新binary重新做预算可行性与recall，不复用旧binary速度。

**当前裁决：核心源码没有发现阻止这一静态只读普通兼容组合的语义问题；最终实验接纳仍等待新distinct binary的上述完整回归及元数据修正。不能把它描述为已覆盖所有cache组合，不能把logical波次改名为物理依赖轮次。**

## 预算比较的额外边界

AiSAQ目前在同一进程内执行sample/hybrid训练，peak包括训练临时状态；page冻结cache artifact则把训练作为离线construction。对已满足cap的AiSAQ点，这只是保守计费；但若仅训练瞬时高水位导致不满足cap，不能据此排除合法的离线冻结IDs再load配置。按contract，construction与serving应分列；只有该差异实际改变可行前沿时才需要实现额外冻结加载，否则保留显式gap，不无界扩展基线集合。

## Final page-cache evidence received

Final distinct binaries passed T1/T8 × Starling/Octopus × none/mixed/all hit (12 cases,384 profile queries), with exact output-byte parity, offset-derived hit/miss matching and submission/completion equality. Separate native tune256 per method checks passed top10-distinct and5120 direct-FP64 distances, including previously failing query123/235. Reader-cache benchmark admission conditions are now satisfied for this static read-only scope; each tuned configuration still needs its own recall/RSS eligibility. This is not an endorsement of performance or all possible cache combinations.

Evidence SHA256: PAGECACHE_FINAL_CORRECTNESS.json 8da00b88b0b6ea425852e1b6842ed1e3c03f206abb991d5f7500ab64eaba06e2; NVME_DISTINCT_CORRECTNESS.json 671bff7465099ce05476b7f8a4482081c7228570ebcca62c686e40d9efd77fec. Final binary hashes are recorded in the former.
