# 驻留ANNS研究版 v1：本轮交付结果

统一入口、成本账本、多CTA显式共享情景和首轮缓存探针已经落地。**可用于声明假设下的轨迹回放比较；不是经过硬件校准的多CTA/HBM/HBF性能模型。** 验收范围、操作命令及限制见 [验收契约](RESEARCH_V1_ACCEPTANCE.md)。

## 代码变化

- `anns_costs.py`统一从原ANNS逐步轨迹提取三类互斥成本。
- `anns_timeline.py`加入CTA到达/准入、阶段依赖、同SM共享和独立SM并行；保留service work与makespan区别。launch残差只作为外部前缀，不占SM服务或CTA准入槽。
- `research_anns_acceptance.py`成为研究版唯一性能入口，旧路径保留历史回归。所有输出都保留物理在途容量null和硬件未验收标记。
- `first_reload.cu/.py`将prime、noise、首轮重读、热读分开；目标在每个pass只访问一次。
- `research_release_gate.py`从冻结源码和完整证据包自动核验发布条件，避免只靠文档宣称通过。

## 验收

| 检查 | 结果 |
|---|---|
| 同图同查询单CTA | 320条记录与冻结C4预测相同（相对容差1e-9） |
| 多CTA情景 | 5beam × 2共享规则 × 3准入数 × 2种SM映射，共60组 |
| 独立调度差分 | 200组精确Fraction参考；另有到达、准入、多SM、launch分离及极短service检查 |
| 负向计费测试 | 拒绝whole-GPU/HBM重复/墙钟计费、重复stage及非法情景，共6项 |
| 相关CTest | 11/11通过 |
| GPU首轮缓存探针 | 72配置×7重复，64,512项标量比较通过 |
| 首轮探针独立审计 | matrix-column checksum oracle通过，5项归档mutation拒绝 |
| GPU损坏负例 | 退出1，target checksum失败 |
| GPU memcheck | 退出0，0 errors |

测试在确认空闲的cloudsys02 GPU1 A6000运行，GPU0 TierAgentMem未干预。首轮探针72配置未用于修改模型时延或容量。原16 fit/48 validation查询与旧参数不变；多CTA输出是情景结果，未被拿去拟合C5实测曲线。

## 首轮干扰已可观察

ca路径跨3seed和7重复的中位数：

| 目标 | noise | 首轮重读 | 紧随热读 |
|---|---|---:|---:|
| 2 KiB | 0 | 约179 ns | 约177 ns |
| 2 KiB | 8 MiB | 约760 ns | 约177 ns |
| 16 KiB | 0 | 约1.10 µs | 约1.08 µs |
| 16 KiB | 8 MiB | 约6.71 µs | 约1.08 µs |
| 64 KiB | 8 MiB | 约26.39 µs | 约12.86 µs |

与旧256轮平均相比，新探针不再把首轮成本稀释掉。它证明该效应可测，**并不证明当前LRU、容量或C4有效service参数能准确预测它**。16KiB目标/16KiB noise组合还出现较高热读时间，不能只按容量阈值解释，全部原始结果保留。

短区间globaltimer差值可以量化为0，独立审计最初误判此情况；已修正为要求clock64及长转换尾部为正，短globaltimer允许0。测量数据和参数没有修改。

## 仍保留的边界

研究版多CTA共享规则是processor-sharing或ideal-overlap两种明确假设，不是实测GPU共享规律，也不保证给出上下界。cache历史按每查询独立冻结，尚未预测跨CTA逐出和请求合并。物理在途sector容量仍未知；软件CTA准入数不替代它。

因此本轮关闭的是**研究情景入口、计费实现和测试可运行性**，不是所有硬件校准阻断项。对于绝对延迟/吞吐或HBM/HBF加速比，仍然没有验收通过的依据。原C4精度回归使用已有B2实测归档，不是重新测量官方CAGRA。

证据：`gpu/evidence/research-v1-20261203/research-v1-evidence.tgz` 保存初版与r2回放、完整jobs/每stage事件、GPU原始数据、负例、memcheck及CTest日志；最终机器判据为同目录 `release-gate.json`。
