# 强基线缓存补强：先验实验裁决条件

2026-11-23。独立审核COMPARISON_CONTRACT与SELECTION_PROTOCOL；本文件先规定接纳条件，随后才审查冻结补丁。未运行测量。任何下面的“可接受”均不是对尚未核验代码的批准。

## 分类与命名

| 改动 | 可以是什么 | 不可声称什么 |
|---|---|---|
| AiSAQ BFS缓存解除任意10%截断，默认行为不变、增加显式uncap | 同算法下扩大合法缓存预算的本地可选扩展 | 发布论文/官方默认已经包含此配置；10%是算法固有上限 |
| AiSAQ按training的positive访问计数排序、去重、BFS补齐合法目标容量 | 普通训练式缓存策略组合；注明本地实现与具体训练工作量 | 原作者已评估的同一策略；test-informed oracle；所有缓存策略最优 |
| Page原生node-cache修复duplicate结果 | 经独立证明后可称“某commit + 本地正确性修复” | 修复前重复ID点仍是可用性能点；最终答案简单去重就是修复 |
| 原生node-cache仍不正确，改为普通reader的shared immutable4KiB page cache | “Starling/Octopus + locally implemented static4KiB page cache”，普通兼容组合 | 上游native node-cache已被修好/已测；原论文直接实现了此组合 |
| 只读cache提供完整页、原search继续读取该页的所有mate节点 | 地址缓存的透明实现，保留page-search流程 | 自动证明HBF sense/bank buffer语义或物理页利用率 |

补强可以关闭弱基线论证，不等于有新的论文机制。若透明cache未实现/未通过门槛，应明确留缺口；不能反过来称不存在合法优化。构建图、PQ编码和routing选择不同的跨框架前沿仍不能隔离cache单一收益。

## 进入调优前的硬门槛

1. **训练隔离与固定工件。** 合法训练包括disjoint512-query cachetrain，以及已冻结的native约99899条公开base samples（不是test查询）；二者必须分别记录来源/IDs或hash、数量和训练策略，不能混称同一种训练工作量。记录训练L/W/nav、原始计数、positive候选数、唯一ID/page数、tie-break规则、BFS补齐数和最终实际容量。不得从profile/test查询或test指标调选热页。native base-sample方法应保留为合法竞争配置；若比较训练策略本身的收益，应对齐训练信息/预算或明确差异。缓存builder可以离线，但装填产生的读量、时间和构建内存需单列。
2. **容量正确。** requested不是actual。重叠节点、同页mate、重复频次和BFS已访问节点均去重；不得因BFS10%截断/访问集合错误只装少量却标满容量。预算包括4KiB payload、key→slot/哈希表、page ID表、allocator开销、native PQ/nav/cache、线程scratch/visited、query/truth/输出和共享库。T8不能偷偷复制8份payload；若复制必须按8份计费。
3. **结果正确。** top10必须恰好10个不同且合法原始ID，距离直接对base/query的FP64重算正确；recall用共同GT独立计算。任何重复ID/无效距离运行作废，不能拿其高QPS选点。若原源码在完整排序候选集上只做相邻去重，等距其他ID可隔开同ID而导致遗漏；在完整排序候选集上用seen-ID选取前K distinct、然后才截断，是预期top-K-distinct语义的本地正确性修复，不是返回K条后的posthoc修补。需核验至少K个合法unique（不足必须显式失败）、距离和tie规则及完整候选排序；修复不能重新引入已丢失的候选，需重测质量。返回K条后再去重/补哨兵仍不合格。
4. **透明reader语义。** key至少准确区分同一进程内文件身份/offset；只服务完整覆盖的缓存范围，未命中/不对齐/跨页范围遵守原native读语义。复制完整4KiB到调用方原buffer，保持请求到buffer及node位置映射。混合hit/miss只提交miss，但原请求顺序、生命周期、batch完成条件和异常语义不变。不得把已缓存一页的第一个node当作所有mate请求的答案。缓存不能凭空跳过搜索展开、改变候选队列或改变page-search的mate循环。
5. **完成正确。** 每个miss实际CQE必须与原请求关联并验证成功长度；负值、短读、缺失提交、重复/失配完成必须使运行失败。hit必须提供真实复制完成的结果，不能留旧buffer或未初始化完成状态。全命中不能等待永远不会到达的kernel CQE；混合批次不能仍等待logical请求数。统计与每个调用者期待的completed数量必须一致。
6. **线程共享与生命周期。** 训练/装填在timed查询前结束；测量期cache映射/payload不可变，所有query只读共享。禁止会插入的operator[]查找、未同步lazy-load/LRU更新、共享临时miss-vector、跨线程复用completion对象。线程私有scratch必须计入RSS；无cache覆盖buffer别名、请求释放后使用或epoch未定义的热更新。
7. **配对验证。** cache0控制复现冻结reader；至少覆盖全命中、部分命中、多页/重复页、T1/T8路径及真实profile查询。透明blocking reader在同配置应保持ordered top10一致；若存在原生异步非确定性，需保存实际差异、recall和合法性而不能合并不一致的时间/bytes。修改原生nodecache而非透明reader则需额外说明搜索路径变化及其quality约束。对照和插桩两臂使用同语义补丁，检测逻辑不能只在非计时版本生效。

## 必须分开的计量

- `logical_requested_bytes/count`：search请求到reader的数量/长度，包含cache hits；原生n_ios一般仍属此层，不可改名为设备读取。
- `cache_hit_bytes/count`：实际由RAM复制返回的请求；区分唯一驻留page数、重复命中次数、copy字节。page预取/装填成本属于setup，不能悄悄从生命周期成本消失。
- `submitted_miss_bytes/count`：实际提交给kernel的miss；以实际提交的请求集合计数，不按logical batch大小估算。
- `successful_completed_miss_bytes/count`：实际匹配成功CQE的长度；与submitted逐请求对账，不能仅把req.len加一次就宣称已核验。
- 对固定4KiB、无拆分/合并的reader，在完整成功结束时应满足logical=hit+miss，submitted miss=successful completion；若允许跨页/合并/复用，必须另外给出定义和可核对等式，不能继续套简化计数。
- 采样/proc/diskstats只能辅助交叉核验，含其他进程及setup/warmup，不能代替query级实际miss计数。保留原始native逻辑counter供复核。
- timing包括热页查找、buffer copy、miss-list组织及所有同步；不能只对miss计时或只在instrumented支付这些开销。静态cache装填成本与steady-state成本分列；RSS还需满足加载/装填时高水位，不能仅测装填完成后余额。
- cache命中解除的是I/O等待，不等于删除候选发现/排序的语义依赖。batch/round指标保持原含义，不将全命中批次混称物理I/O轮次。计时和事件诊断分离，输出/recall一致性需核对。

## 选择和结论门槛

补丁冻结source/binary/config/artifact hash后，重新做相应质量/资源可行性检查，再进入tune256；未修复结果不能参与排名。按既定.955/.9925 tuning margin、256/512MiB、T1/T8选择，不依test反馈调参。改源码后竞争点须重新测，不能把修复前速度与修复后质量拼接。

鉴于已确认NVMe时段漂移，新补强与旧候选应在同时间块交错复测，不混用早期快结果；最终按照SELECTION_PROTOCOL的选择冻结与五块确认规则执行。若某组合仍缺失、重复ID根因未闭合、actualmiss/完成语义未核验或cache预算超限，则对应cell不能宣称“最强兼容基线已覆盖”。可以报告已完成的前沿与具体缺口，不作全局B/C耗尽判决。
