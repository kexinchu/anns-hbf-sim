# 32M：显存分配实测与 HBF 条件回放的共同结论

本轮最明确的结果是：在固定 cuVS 图、PQ 表示与召回条件下，显存保存什么会明显改变 CPU-backed 服务时间。在 1536 MiB placement 下，“条件 sense 最少”的分配并非服务最快；1792 MiB placement 下普通 joint 又略快于 code-heavy。因此，读取次数不足以决定显存配置，也不能把单容量的排名泛化，尚不能据此宣称 dependency-aware residency 已经成立或具有新颖性。

## 当前验收状态

| 要求 | 状态 | 可验收范围与剩余缺口 |
|---|---|---|
| 真实更大数据，完整导航不能驻留 | 已完成，限定表示 | 真实 32M，主图 degree32 的邻接行 128 B、PQ128 含 VQ 标识 132 B，合计 8.32 GB，尚未计 codebooks/工作区，明显超过 2 GiB。新版受测 PQ64 的 68 B/行单独也需 2.176 GB。它们证明这些具体表示超容量，不证明所有压缩图/量化方案都无法驻留。 |
| 2 GiB 算法 device 内存合同 | 主六臂已完成 | Code、graph、raw payload、maps/codebooks、查询/frontier、临时工作区和供数 staging 共用 1984 MiB allocator，另留 64 MiB physical headroom，并检查实际 allocation/physical 样本。CUDA context 单列；物理采样不是所有瞬时隐藏分配的完整证明。主 1536 MiB payload 比较是同预算分配消融，并非已穷尽 2 GiB 最佳利用。 |
| 固定索引、质量、训练与测试分离 | 已完成，披露重复 | 只用 train 训练缓存、cal 选参数；主六臂 test 三次均过 0.96。source row 不重叠但 4 条 test 与 train/cal 字节相同。预声明去重后 N=4092，全部仍过门槛；尚未重新补足严格无重复的 4096 条完整测量。 |
| 更充分使用预算及官方算法族强控制 | 正式测试及独立审计完成 | 1792 四臂全候选 FP64、身份、质量与预算审计通过；IP48 的全部候选合法性/GT 覆盖、最终答案 FP64 顺序及冻结身份/预算审计通过，其 test 未全 R 重算 FP64。不能只用旧 1536 MiB 排名总结整个实验。 |
| 邻接缓存与真正小导航图对照 | 前者完成，后者未测 | 本轮只测同一图的静态邻接 residency。真正精简导航图以及“小图 + PQ + 普通页缓存”的兼容组合不在 32M 已完成结果中；这属于实验覆盖缺口，不是当前工具在原理上不能测。 |
| GPU 计算与供数等待分离 | 仅部分可辨识 | 完整服务、显式 raw H2D/gather、terminal 距离/选择及 profiler 阶段可分别观察；mapped graph/PQ 导航 kernel 内混合了计算、GPU memory 与 CPU/PCIe 等待，现有 CUDA kernel 时间无法分解成纯计算。不能据此计算纯计算 TFLOPS 或把整个导航时间加入 HBF 模型。 |
| HBF sense、bank 排队及重叠后的 E2E | 当前工具不能给有效测量 | 已完成带实际映射的逻辑访问、有限槽条件 sense 与工作下界。缺少 GPU L2/合并后的物理请求和可靠的多 CTA issue/ready 因果时钟；无 HBF 硬件实测，也无经校准的因果延迟模型。当前不能验收 HBF 延迟收益、依赖轮减少或瓶颈切换。 |

本状态表仅审核已冻结结果；没有新增实验，也没有为通过验收改变召回、索引或测试样本规则。

## 实测回答了什么

远程 A6000，真实 LAION 32M、512 维、原始 FP32 squared-L2；同一个官方 cuVS CAGRA degree32/PQ128 索引，B128、L4096、K1024，合法 up-to1024 候选后精确 rerank。共享 device allocator 上限 1984 MiB，另留 64 MiB physical reserve；六臂共同 placement 为 1536 MiB，其余为共同保守工作区。Host 16 GiB 是 pinned/VMM/staging 上限，原向量 pageable backing 另计。A6000 的显存是 GDDR6，不能称实测 HBM。

| 分配 | Code / adjacency / raw MiB | 32 个 B128 请求服务时间之和的三次中位数，ms |
|---|---:|---:|
| Code-heavy | 1408 / 128 / 0 | 18653.55 |
| Adjacency-heavy | 128 / 1408 / 0 | 23447.96 |
| Navigation balanced | 768 / 768 / 0 | 21305.33 |
| Three-way balanced | 512 / 512 / 512 | 21627.36 |
| Raw-heavy | 128 / 128 / 1280 | 21916.44 |
| Ordinary joint frequency/byte greedy | 1536 / 0 / 0 | 19492.56 |

该时间包含 query supply、官方导航、候选回传、必要有效性检查、CPU cache lookup/gather、raw H2D、距离计算、精确选择和答案回传；输出后的审计和工件写出不计入。它是 32 次分离请求的 service sum，**不是连续 4096 查询吞吐测试**。导航 kernel 含 mapped-host/PCIe 等待，不能将其持续时间标为纯 GPU 计算，更不能把该时间换名为 HBF 时间。

所有 18 次主测试 recall@10 在 0.972534–0.972974。独立 FP64 候选重排审计对 73,728 个 query-instance 的 top10 集合全部一致；极近距离导致的内部顺序差异不改变集合或召回。原 test 的 source rows 与 train/cal 不交叉，但有 4 条精确字节重复；按预声明字节规则去除后 N=4092，六臂各三次召回仍为 0.972654–0.973094。主计时保持原样，不能按 4/4096 比例扣除。

重要术语限制：这里的 adjacency-heavy 只是把**同一完整图的一部分邻接行放进显存**，未减少边、节点或改变导航算法。它不是“精简导航图”。本 32M 对照没有测一个真正的小型可导航图，更没有测其与 PQ、普通页缓存的最佳兼容组合；不能据此否定或声称胜过 Starling/GustANN 式小图导航。

## 1792 MiB placement 的正式容量敏感性

2026-12-04 完成同索引、同参数、相同 test 与服务边界的四臂冻结测试。仅按预声明规则扩大 placement，复用原训练计数；未根据 test 改缓存选择。表内单位为秒，均是 32 次 B128 service 的和。

| 分配 | Code / adjacency / raw MiB | Rep0 | Rep1 | Rep2 | 中位数 |
|---|---:|---:|---:|---:|---:|
| Code-heavy | 1664 / 128 / 0 | 21.1419 | 17.3011 | 17.3774 | 17.3774 |
| Adjacency-heavy | 128 / 1664 / 0 | 26.0548 | 22.3734 | 22.5621 | 22.5621 |
| Raw-heavy | 128 / 128 / 1536 | 23.9862 | 21.8688 | 21.5271 | 21.8688 |
| Ordinary joint greedy | 1792 / 0 / 0 | 20.8966 | 17.0333 | 16.7809 | 17.0333 |

各臂 rep0 明显更慢，应保留启动/暖态差异，不能删除第一轮后再称预声明三次中位数。Joint 中位服务比 code-heavy、adjacency-heavy、raw-heavy 分别低 1.98%、24.50%、22.11%；尤其前一个约 2% 的差距，只凭三次顺序执行不能宣称稳健显著优势，更不能称新机制胜出。1536 MiB 与 1792 MiB 并非同一窗口内的成对容量消融，跨窗口差值不能全部归因于新增 256 MiB。

独立远程 CPU 对四臂 49,152 个 query-instance 的全部候选重算 FP64：最终 top10 集合零差异，24 例仅内部顺序不同，候选 GT 覆盖等于最终召回。12 次 recall 为 0.972485–0.972852，去除相同 4 条重复后的 N=4092 recall 为 0.972605–0.972972。逐臂与其冻结校准配置、source/lib/index/dataset manifest 和当前文件 stat 一致；共享 device peak 为 2,059,274,752 B，小于 1984 MiB，最大采样 physical delta 为 2,074,083,328 B，小于 2 GiB；pinned peak 不超过 8,189,640,704 B。该审计继承冻结 gate 中全数据哈希并核当前 stat，没有重新扫描 65.5 GB 原向量；物理峰值仍有采样边界。

新结果不支持“必须给邻接保留 128 MiB”或“code-heavy 永远最好”。较可靠的共同方向是压缩评分码驻留在当前 CPU/PCIe 端点总体有益；这仍不是已发现 HBF 独有的新颖性。512-bank 回放只对应原 1536 MiB 四臂，不能套到 1792 MiB 上。

## 官方 IVF-PQ/IP48 算法族控制

官方 IP48 候选生成 + 原始 FP32 L2 精排也完成 4096 条 test 的三次冻结测试。它使用与图实验相同的原始 L2 GT、2 GiB serving 合同和完整服务边界，但有自己的索引与候选生成过程；不是同图 residency 消融。为达到质量门槛，本控制使用 R32768，而图为 up-to1024；这个候选量差是当前已测配置的质量代价，应计入供数、距离和选择，而不能只比较导航 kernel。

| 控制 | Rep0 service sum，s | Rep1，s | Rep2，s | Recall@10（三次相同） |
|---|---:|---:|---:|---:|
| Official IVF-PQ/IP48 + L2 rerank | 247.2647 | 246.8857 | 244.9223 | 0.97141113 |

中位 service sum 为 246.8857 s；同样不是包含批间审计/写盘间隔的连续 wall。相同去重规则得到 N=4092、recall=0.97148094。独立审计确认全部候选合法唯一、最终答案来自候选、候选 GT 覆盖等于最终召回，最终答案 FP64 顺序最大反转仅约 1.09e-7；它没有在 test 上对所有 R32768 候选重新计算 FP64 距离，不能把最终答案检查写成全候选 FP64 证明。

该控制的共享 device peak 为 2,078,283,748 B，pinned current 为 33,816,576 B，physical delta 为 1,988,100,096 B，均在对应上限内；pinned 无独立历史峰值计数，应保留该限制。供数成本是重要组成，具体 phase/payload 以独立端点报告为准。这个控制不能证明全局最强 IVF 已达最优，不能将它的时间差全部归因于图结构或新的缓存机制；它仅排除了“完全省略一个当前质量合格的官方 IVF-PQ/IP 控制”这一对照缺口。

## 512-bank 回放给出的反例

使用各臂独立 held-out 插桩搜索产生的真实逻辑访问和同次 terminal candidates；每臂 trace 召回均超过 0.96。按固定 atomic 日志顺序重放，GPU resident 的 graph/code 按实际 2 MiB chunk 过滤，raw cache 按 4 KiB page 过滤。假设 512 banks、每 bank 一个 4 KiB LRU 槽、modulo 映射、初始冷且批间保留：

| 分配 | Graph 条件 senses | Code 条件 senses | Raw 条件 senses | 合计 | 无限保留的 distinct 外部页 |
|---|---:|---:|---:|---:|---:|
| Code-heavy | 18,885,736 | 365,903,667 | 4,171,959 | 388,961,362 | 4,666,885 |
| Adjacency-heavy | 12,334,665 | 549,963,617 | 4,171,951 | 566,470,233 | 4,666,803 |
| Raw-heavy | 18,884,863 | 549,938,790 | 3,574,160 | 572,397,813 | 4,780,041 |
| Ordinary joint greedy | 19,579,366 | 347,677,508 | 4,171,956 | 371,428,830 | 4,666,719 |

1/2/4 槽、modulo/xor-fold、批间保留/每批重置的 12 种条件中，sense 排序均为 joint < code < adjacency < raw。可是实测 CPU-backed endpoint 是 code 比 joint 更快。这是**计数目标与该端点服务目标不等价**的具体反例；不是 HBF 上已经测得的反转，也不是对依赖机制的因果证明。两个端点的缓存与传输语义不同，线程调度、GPU L2、CPU/PCIe 成本都可能参与。

各臂约 572.3M 导航逻辑事件，数量非常接近。当前证据主要说明 residency 改变了哪些逻辑访问需要外部供数，没有证明它减少算法导航轮数。仅看全局 distinct 页又会丢掉高频重复：前三个无 raw-cache 臂的 compulsory 页数几乎相同，有限槽条件计数却不同。

这些数字必须带有以下边界：

- 日志记录的是实际 graph/score 逻辑需求，未模拟 GPU L2、cache-line 请求合并或在途请求合并；每条外部逻辑访问不等于一次物理 HBF 请求。
- atomic append 顺序不是 issue/ready 时间。MULTI_CTA 的 visited-hash 竞争可能随真实延迟改变；固定轨迹不能重建 counterfactual 端到端调度。
- 512 banks 与 4 KiB 槽是敏感性参数，不是已确认硬件配置。5/12/20 μs 只能产生假设下的 bank sense 工作下界，不能与含访存 stall 的 GPU 时间相加。
- sense 粒度与 bus payload 分开：全页 4 KiB 传输是额外假设；实际 raw H2D payload 单独报告，graph/code 的物理总线流量未被该 trace 测量。

因此模型 manifest 明确 `latency_valid=false`。本轮没有验证 HBF 3 TB/s 下哪一个配置的端到端延迟最低。

## 强基线与新颖性边界

Ordinary joint greedy 只按训练访问频率/字节排序，不包含关键路径、实测 miss 服务成本、并行隐藏程度或队列权重；它是公平性必需的普通联合缓存基线，不是最强 cost-aware 策略。1536 MiB 下固定配比 code-heavy 比它快，1792 MiB 下排名反转且差距较小；不能把其中一个容量点的胜出当新颖性。

后续需要允许既有能力兼容：PQ 导航评分、邻接缓存、普通页缓存、prefetch、缓存命中优先推进和 terminal rerank；真正的小图导航也应能与这些缓存共存。BANG、GustANN、Starling 已提供其中多项能力，详见 [已有工作与证伪条件](PRIOR_ART_AND_FALSIFICATION.md)。每类表示的实际访问成本加权、BFS/neighborhood 热缓存、在校准集选择最佳固定配比，都必须先作为基线能力。官方 IVF-PQ/IP 候选生成加原始 L2 rerank 也是算法族强控制，不能因早先 L2 PQ norm-bias 低质量而省略；它与固定图缓存消融回答不同问题。

目前尚未找到足够证据声称“图邻接命中后，子节点 PQ 仍缺失”本身是 HBF 独有问题。它是分层图搜索的一般依赖；HBF 可能改变其成本区域，需要额外验证。

## 一个最小后续证伪实验（尚未执行）

只检验一个窄命题：**在最强普通 cost-aware 联合缓存和最佳固定配比之上，用相同字节预算共同保存“父邻接与下一步评分所需 code”能否进一步缩短实际暴露的等待？** 不同时引入新图或调度器。

1. 固定现有索引、搜索/召回合同、2 GiB 上限和 page/bank mapping。用训练集分别得到普通 frequency/byte、实测每类 miss 成本加权的 cache、neighborhood/BFS cache；在校准集选取最佳兼容组合及固定 quota。候选机制只允许等字节交换一小组 adjacency/code chunks，分数来自训练中共同完成才能推进的 frontier，不能用 test 路径选集合。所有 metadata 同账本。
2. 当前 atomic trace 不足以做这项因果检验。先在可控远程执行器中加入真实 request issue、completion、consumer-ready 记录，并明确多 CTA 的 join/visited 语义；使用在线服务延迟注入，让搜索本身受完成顺序影响，不能只改变旧日志事件的时间戳。HBF 的 3 TB/s 与 sense/bank 参数只用于这个标明“模型执行”的后端；GPU-ready 计算与 CPU-backed 端点仍分别实测。若不能实现或验证这些语义，实验止于工作量诊断，不能报延迟机制收益。
3. 仅选一个预声明容量点、训练/校准集确定的最佳普通基线、一个依赖候选，加一个近零 sense 延迟负控。先校准冻结，独立新测试集执行；成对记录召回、完整 service latency、暴露的等待时间、外部请求/合并量、依赖轮、GPU-ready 计算，以及额外 lookup/控制成本。禁止事后选择最有利 bank/sense 点。

**证伪规则：** 如果候选在普通 cost-aware/最佳固定组合之上没有稳定的端到端改善，或改善完全由普通 miss 数下降解释，或加入控制成本后消失，就不继续把 dependency-aware residency 当核心机制。如果只在不支持的缓存/排序假设下获益，也否定该机制证据。只有质量与预算通过、独立测试中实际暴露等待下降，并在预声明 sense 区域保留全端收益，才进入下一轮；即使通过，仍需与既有 cache-first/neighborhood 方法做机制级对照，不直接声称 novelty。

## 可追溯工件

- [主实测与边界](MEASURED_ENDPOINT_1536.md)，原始小结果位于 `evidence/trained-test-l4096/`。
- [512-bank 条件汇总](evidence/hbf-conditional-sense-512-summary.json)：含四臂 source hashes、质量门禁、全部条件与明确的无效 E2E 标记，已从远程 shm 复制到本地持久目录。
- [去重质量敏感性](evidence/query_deduplicated_quality_sensitivity.json)：精确被排除行、逐臂逐 rep 召回、确定性补齐 IDs；补齐行尚无新 GT/ANN 测量。
- [1792 MiB 独立最终审计](evidence/capacity1792-independent-final-audit.json)：四臂全候选 FP64、冻结身份、预算、逐 rep 服务时间与同规则去重敏感性。
- [因果边界](HBF_TRACE_CAUSALITY.md)与 [LFU 输入合同](LFU_INPUT_CONTRACT.md)。
