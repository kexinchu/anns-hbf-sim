# 最小实验合同：完整向量的页搜索、预取与区域候选扩展

2026-12-02。状态：仅源码/工件审查与实验设计；没有启动数据构建、GPU 任务、性能模拟或大规模实验。新实验 A/B/C 与旧六格实验的 A/B/C 不同，代码使用 demand_page / staged_prefetch / eager_region 标识。

## 1. 核心问题和解释边界

在同一图、完整 FP32 向量、布局、质量门槛和总预算下，允许预取页中的节点立即进入搜索，是否比仅预取并按原规则消费更好？

主比较 C vs B；A vs B 分离提前准备的收益。B 与 C 使用同一目录、预取规则及资源上限，但候选更新后请求流可以分叉，不能声称完整运行具有相同页流量。固定同一决策前缀的配对分叉可以检查首次变化，但不是整个查询的端到端比较。

不假定 C 必然减少依赖或提高召回。B 必须在相同参数/浮点路径下保持 A 的逻辑展开与结果；C 是新搜索语义，需要独立 recall。未访问的向量不能免费提供距离。只用图构造关联目录，不使用评估查询或未来 trace。

## 2. 本次检查的可复用资产

| 资产 | 已核实能力 | 复用方式与缺口 |
|---|---|---|
| hbf-abc-experiment-design-2026-11-24/execution/graph/revisions/formal-v5/graph/{engine,assets,run}.py | generator 交付后恢复搜索；真实缓存/预算账本；冻结版本 | 复用接口思想与日志；旧图是 Vamana R64，评分 PQ、末端 raw rerank，不能直接称 CAGRA/raw。run_window 是全窗口串行屏障，必须替换 |
| 同项目 graph/check_cpu.py、audit_final_distances.py | 独立标量路径、FP64 返回距离核对 | 改为新页语义、独立基准状态机；不能只调用被测排序/状态机 |
| hbf-architecture-minimal-2026-11-24/shared/cagra_resident.py、cagra_build.json | cuVS 26.02、VPQ256、degree64 原生构建，历史 10M 服务索引约5.17GB | 原生构建与系统对照骨架；新子集需新图、新 GT。历史峰值不代表当前 GPU 可用 |
| hbf-architecture-minimal-2026-11-24/c/{raw_scanner.py,raw_score.cu,page_store_v2.py} | 到达驱动 raw FP32 评分、cuVS/SGEMM、局部top10、缓存槽生命周期 | 不是图搜索；硬编码512D和每页两条 raw，不能直接处理完整节点记录；top10不能用于截断较大的 frontier，需参数化并保留候选 |
| anns-hbf-sim/vendor/EventLab/include/hbf_eventlab/runtime/simulation_session.hpp | completion/capacity callbacks、try_submit_feedback、advance_before、resume_feedback | 可承载有界闭环；补 search adapter、GPU任务事件、payload映射、因果日志 |
| anns-hbf-sim/src/anns_loop.cpp、verify.py | 小型 IVF、独立结果/可见性/资源检查、故障反例 | 参考验证方法；不是生产图搜索。合成 gpu_ps 不可充当 GPU 性能 |
| 旧 execution/model/hbf_model.py | Python range 模型与历史因果记录 | 可读作历史对照，不能继承 EventLab 测试结果；本实验不混用两个引擎拼总时间 |

本地模拟器 HEAD=adfda06b5078a4c9ae853ff1527d54315ac707f7；已有未跟踪 docs/OCP_NORMAL_READ_AUDIT_ZH.md 未改。pins.json 固定 EventLab be69dfa0d7e297e7081ad4d68b900bd9ca62dab5。ACCEPTANCE.md 的 Performance=CLOSED、硬件校准缺口保留。

远端路径来自冻结源码/清单：cloudsys02 上 /home/kec23008/ANNS-Data/LAION10M/{base.10M.fbin,query.10k.fbin}。本次未连接远端验证文件存在或 GPU 状态；尤其旧 /dev/shm 图文件可能已消失。执行前必须核对文件头、尺寸、hash、软件版本、GPU UUID与占用；不能直接运行旧 driver 自动启动25M工作。

补充发现：hbf-gemm-25m-2026-11-23/prepare.py 实际使用 inner_product，与旧报告某些 L2 描述不一致；本轮不复用其 GT/计时作为 LAION squared-L2 证据，指标需另行核对。

## 3. 数据与规模：先小后大，但不借用错误 GT

- 功能层：自生成 32–128 节点小图、2–8维，覆盖 ties、重复边、跨页、非连通、空邻接和多来源请求。纯 CPU；不声称性能。
- 接入层：LAION 连续前65,536条，512D FP32；32条查询。独立建图/GT或在功能测试中明确使用构造图。只验证读数/评分/回调/预算；不靠驻留压力得出收益。
- 最小真实筛选：同一 LAION 文件连续前1,000,000条，512D FP32，squared L2，k=10。不需要1B或全10M。
- 重新在1M上构建一个 cuVS CAGRA 图，degree64、intermediate_degree128，固定构建参数/随机性及源码hash，导出uint32邻接。不得截断10M图再删除越界边假装同一质量的新图。构建预算与服务预算分开。
- tune：query[0:512]；评估：query[4608:5632]，1024条；详细trace使用评估前64条。两组不重叠，但来自历史已使用查询池，不称全新盲留出集。
- 对1M全集重建精确GT；不能使用旧10M的gt-v3。分块穷举合并top10，独立FP64核验样本和top10边界/ties，保留距离并声明并列处理。旧gt-v3仅可用于原10M控制。
- 主质量门槛：平均recall@10≥0.95；0.99是次级高召回点，未达标不比性能。不要求结果集合相同；同时报告逐查询分布和实际recall。不得用“首次命中GT”作停止条件。

## 4. 物理页、逻辑块、布局

LAION完整记录为 ID4B + degree4B + FP32向量2048B + 64邻居ID256B =2312B；16B对齐为2320B。

- 4KiB物理页作为明确的模型情景，不宣称硬件实测规格；一页只能放一条不跨页完整记录。因此4KiB整页扩展不会带来额外完整节点，这是必须保留的负对照。
- 主组织采用16KiB逻辑块（4个物理页），可放7条2320B记录，剩144B padding。允许记录跨物理页；必须等涉及的字节完成才可消费。首版为简化验证，等逻辑块4页全部返回后评分，A/B/C一致；不跨块设全局完成屏障。
- 1M节点需要142,858块，HBF记录空间2,340,585,472B，约2.18GiB；raw本身2,048,000,000B。不是“多节点免费塞入4KiB”。
- 布局固定为一次确定性的邻居填充：按原ID遍历未分配节点，放seed及未分配邻居，满7结束；剩余顺序填充。这是BNP风格控制，不称完整Starling最优布局。保留原ID↔位置双向映射、完整出边和entry。
- 从图边统计逻辑块之间的连接数，按计数降序/块ID tie构建每块最多4个关联块。去掉自身、重复。目录驻留HBM并计费；每项含ID/计数，带长度/offset。无查询训练。目录允许提前知道关联块地址，但不提供目标距离或免费完整邻接。
- 所有A/B/C拥有相同记录布局、目录和缓存策略。关联页选择只来自已激活的搜索状态；未激活推测payload不能递归产生无限预取。

## 5. A/B/C 的精确定义

共有搜索：FP32 squared-L2评分、(distance,original_id)确定性排序；有界候选池L，选择w个已评分未展开节点；其邻接产生确定需求节点，映射去重为需求块；需求块完成后评分其中所有合法未评分节点并激活。将scored/eligible/expanded状态分开。入口相同。共同停止规则为确定性逻辑决策点上无未展开候选且无待激活需求；安全上限触发记截断，不冒充收敛。

为保证A/B逻辑可比，先固定每查询的需求epoch：按确定性顺序选w个节点，需求块可异步完成、逐块评分，但在该epoch需求完成后按ID确定性合并并作下一次决策。不同查询独立推进，无跨查询window barrier。A的完全到达驱动版本作为后续强基线审查，不能用epoch版本声称已穷尽异步性能。

| 项 | A demand_page | B staged_prefetch | C eager_region |
|---|---|---|---|
| 需求读取 | 相同公共规则 | 相同公共规则 | 相同规则，frontier可因额外候选改变 |
| 相关块 | 不发推测读取 | 当前需求块目录前r个，去重后有界发行 | 与B同一规则/参数 |
| 提前评分 | 无推测评分 | 评分存入per-query暂存区，不改eligible/frontier/expanded/停止 | 成功评分后在下一个合法决策点激活额外候选 |
| 邻接使用 | 仅合法展开节点 | 未激活推测块的邻接不得影响搜索或预取选择 | 节点激活并正式被选中展开后可使用 |
| 是否等待推测 | 不适用 | 不延后逻辑停止；未用请求统计残余资源成本 | 不为推测设置额外屏障；停止点尚未就绪的推测不再改变已返回答案 |
| 正确性要求 | 独立参考 | 与A同逻辑展开序列/最终输出 | 独立参考与recall，不要求等于A |

B物理cache中已有payload不等于查询逻辑已发现它。只有A在同逻辑状态也会请求该块时，才能释放暂存分数并按公共需求块规则激活全部同块节点。反之会把B偷偷变成C。

C对所有本epoch需求结果和决策点前已经评分完成的推测结果做确定性合并；不使用尚未返回/尚未评分信息。到达次序可能影响C路径，须固定同时间事件顺序并记录。这是有界同步的最小因果版本，不称最优无屏障实现。

初始小范围参数：L={128,512}、w={1,4,16}；关联r={0,1,3}。k小于等于L；按tune固定选择，不对评估调参。r=0时B/C应退化A。关联目录只放4项，不意味着总候选块可以无限增长。

## 6. 资源与系统对照

- 服务可归属GPU/HBM预算1GiB：共同payload cache上限512MiB，staging/receiver64MiB，其余448MiB用于目录、映射、per-query状态、暂存分数、workspace、allocator reserve。所有额度合计不得超过总预算；单项上限不等于免费预留。
- 每查询32个逻辑块总在途上限，其中推测最多8；全局1024块/16MiB在途payload上限，实际受64MiB接收区及HBM总账进一步限制。把逻辑块拆成4个物理请求，不能混淆两种QD。
- 已发行的推测请求即使查询完成也必须计入介质/链路/缓冲成本；记录查询完成与系统drain两个时间。候选表与暂存分数溢出必须显式策略，不能无界CPU容器。
- 独立运行从相同冷cache开始；另有相同训练查询预热的warm控制。测试query之间允许真实共享cache，不能用评估未来访问预热。
- 原生压缩CAGRA（合理度数/码长）、必要raw rerank和IVF路径是系统控制；1M/1GiB可能允许压缩导航全驻留，必须允许其正常获胜。不可把旧10M成绩缩放后代入。A/B/C是受控的raw图实验，不是强系统前沿的替代。
- 初筛ready={1,32}，相同1024查询，3次独立重复；64条trace单列。没有到达过程时只能报batch完成/吞吐，不能报在线p99。大规模在线SLO/第二数据集不属于第一阶段。
- 吞吐计时最终必须包含需求与推测资源干扰、选择与控制成本。A6000只有GDDR6，CUDA测量不是目标HBM实测。一次配置的时间不能外推所有候选形状。

## 7. 必须补的实现

建议新建独立目录，不改旧实验：manifest/layout.py（记录与映射）、reference.py（独立标量A/B/C）、search_state.{hpp,cu}（公共状态机与策略）、eventlab_adapter.cpp（真实完成反馈/准入）、score_select.cu（参数化距离/候选合并）、audit.py（因果与资源验证）。这些是计划文件名，本轮未创建实现。

- 现有Engine的PQ LUT/finish-rerank应移除，换完整向量直接评分；不能只是改一个organization名字。
- 导出CAGRA图的新reader、逻辑块打包/逆映射、关联目录构建必须补。现有Assets读的是Vamana旧4KiB/node，不是CAGRA图。
- 旧raw_scanner固定top10会错误丢弃搜索候选，须支持至少L及待展开状态；重复节点的去重必须按原ID，不能只按距离。
- 新adapter在completion时解锁真实请求地址对应payload，再安排评分事件，评分完成才更新搜索。遵守EventLab单线程callback/resume规则，不能在callback递归推进模拟器。GPU实测与虚拟时钟需要显式隔离；没有实现正确重叠前不把sum或max阶段时间当端到端。
- 原生CAGRA内部状态不能通过现有cagra.search Python调用逐轮暂停。复用构建图≠复现原生搜索性能。若不能提供成熟的CUDA状态机，第一阶段仅报告逻辑/正确性，不以CuPy阶段包络宣称加速。

## 8. 正确性验收

1. 数据/图：原ID不丢失/重复，记录全部字节round-trip一致；边和degree保留，邻居范围合法；图可达性检查。子集图/GT/布局/目录hash固定。
2. 数值：FP32全向量，无PQ/FP16；A/B使用相同规约和tie规则，TF32关闭。FP64独立核验距离误差与排序边界；数值容差不等于top-k等价。穷举GT独立于搜索。
3. A/B语义：相同逻辑epoch的选中节点、激活集合、frontier、停止点和最终有序结果逐项相等；改变读延迟、完成顺序、cache冷热后仍成立。推测eviction导致重算可以，逻辑改变不可以。
4. C参考：独立标量程序消费同一合法事件序列与payload，核对每次激活/展开/候选合并；不同完成序允许不同路径但均须评估recall。小图全可达、足够预算应与穷举一致；有限预算不要求精确全局答案。
5. 因果：记录query/node/block/request、address_known、directory来源或邻接前驱、submit/admit/media/link/visible/score/activate/expand时刻。地址未知提前发行、数据未到提前评分、B提前激活都必须被拒绝。
6. 资源：物理页sense与链路字节分别核对；跨页记录不可提前使用；同块共享、请求合并、frame租约、缓存eviction、缓冲回收与推测drain守恒。cache命中也计真实GPU读取/评分成本。
7. 反例注入：错误ID映射、丢失跨块边、未来分数泄漏、遗漏推测字节、重复返回、早释放buffer、只保留top10、提前停止，独立审计必须失败。重排邻居顺序/ties也覆盖。
8. 验收状态分开：functional_pass、causality_pass、resource_pass、gpu_cost_validated、hardware_calibrated、performance_ready，前3项不自动打开后3项。

## 9. 分阶段启动条件与停止

当前只完成计划。下一阶段最多实施小图CPU参考与adapter正确性；再做65K接入，均不报告架构收益。1M需要数据核实、新图/GT、正确性门全部通过后才启动。

模拟器ACCEPTANCE中的性能门仍关闭；本计划不通过另写简化时钟绕过门禁。结构性闭环可报告真实候选/地址与资源计数，GPU可做独立算子测量；HBF条件性能敏感性须明确可用profile与边界，物理端到端结论仍需要校准。

若B无法保持A语义，先修实现；若C少轮次但增量成本抵消，只否定该配置；若扩大A宽度或原生压缩系统覆盖收益，如实收缩主张。4KiB单记录与16KiB多记录对照用于判断收益是否只是更大读取单位。B/C分叉后的不同流量是结果，不能强行固定成同一trace。
