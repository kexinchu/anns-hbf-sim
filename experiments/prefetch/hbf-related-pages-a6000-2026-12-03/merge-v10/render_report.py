import json
from pathlib import Path
p=Path(__file__).resolve().parent
load=lambda f:json.loads((p/f).read_text())
s=load('summary.json');a=load('audit.json');g=load('gate.json');win=load('window_selection.json')['chosen']
policy=load('merge_policy_selection.json');nav=load('navigation_audit.json')
best=min(s,key=lambda r:r['latency_ms'])
lines=['# 候选合并实现审计与同语义完整搜索重跑','',
'本轮把“预取的算法成本”和“GPU合并实现成本”拆开。保留旧v9，新增隔离目录merge-v10；全部k均保留原图关联预取和精确评分语义。主结果来自相同HBF/HBM模型的动态完整搜索，实际A6000评分/合并结果在线决定下一轮访问，不是固定轨迹回放，也未把轮次乘固定延迟。','',
'## 实现问题与修改','',
'v9在每个1024页评分批次之后，用单个128线程块的Faiss BlockSelect扫描候选并更新top128；但只有整轮所有页面完成后才扩展下一轮。中间前沿更新并不被搜索读取，因而重复做了全局候选合并，并在每批次中增加GPU服务与帧占用。旧merge计时还包括advance bookkeeping，不能全部称为距离排序本身。','',
'现在分批计算精确距离，将本轮键写入已有缓冲区；整轮评分完成后只更新一次全局top128，再进入导航。按输入规模选择单块Faiss、并行radix局部top128后Faiss合并、或递归radix归约。逻辑merge_calls是全局前沿更新次数，内部局部选择和多个归约kernel仍存在，并全部计入merge服务。所有k使用同一策略，新增两个临时数组共256KiB。','',
'语义依据：同一确定性总序下，Top128(Top128(A)∪B)=Top128(A∪B)。每个分块丢弃的键在块内已有128个更优键，不可能进入全局top128。FP32累加顺序、ID平局规则、beam128、width64、停止条件、当前轮需求页和预取选择均未改变。中途不会用未完成的合并结果推进搜索。','',
f'独立开发查询48–51的59个真实波次中，逐波中位数合计：单块Faiss {g["development_sum_median_faiss_us"]:.1f}µs，最终规模策略 {g["development_sum_median_selected_us"]:.1f}µs。这只是内核诊断，不是系统加速比。初版纯radix在小集合上退化，已保存到initial-radix，未当作最终结果。','',
'| 输入容量上限（键） | 开发波次数 | 单块Faiss µs | 递归radix µs | radix后Faiss µs | 最终方法 |',
'|---:|---:|---:|---:|---:|---|']
names=['单块Faiss','递归radix','radix后Faiss']
for r in policy['policy']:
 if r['development_waves']:
  c=r['mean_median_us'];lines.append(f'| {r["cap"]} | {r["development_waves"]} | {c[0]:.2f} | {c[1]:.2f} | {c[2]:.2f} | {names[r["mode"]]} |')
lines+=['','## 基线与统一参数','',
f'先验收k=0：原生完整搜索平均 **{g["baseline_mean_ms"]:.3f}ms**，recall **{g["baseline_recall"]*100:.2f}%**。全部600条原生记录、200组逐轮页集合均与v9一致。原生计时含实际函数/launch控制开销；它是显存驻留版本，不含HBF等待。','',
f'主矩阵：10M T2I，200D FP32内积，64条邻接边，4KiB页/3节点，B=1，缓存512MiB；40个历史查询，k0–4。统一软件在途窗口 **{win["frames"]}页**，评分批次 **{win["batch"]}页**，在独立查询48–51上选定。设备内部队列仍固定2048页/stack，带宽、sense及其他HBF/HBM参数没有随窗口扩张。','',
'| 软件窗口/评分批次 | 开发查询整体延迟 ms |', '|---|---:|']
for r in load('window_selection.json')['candidates']:lines.append(f'| {r["frames"]}/{r["batch"]} | {r["latency_ms"]:.3f} |')
lines+=['','在用于选择参数的k=0开发查询上，窗口扩张收益小；预取组的收益另见固定窗口对照。这组单次开发测量用于选择共同参数，不作为稳定的显著收益证明。读、写、评分有有限资源和真实事件依赖；数据未在HBF和HBM完成前用于评分。','',
'## 完整搜索结果','',
'以下为40查询均值；所有配置的集合平均recall≥95%，并非每个查询≥95%，也没有把各方法调到精确95%的最优工作点。读取轮次包含种子页波次。','',
'| k | recall@10 | v9整体 ms | 本轮整体 ms | 读页数 | 读取轮次 | 距离服务 ms | 合并服务 ms |',
'|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in s:lines.append(f'| {r["k"]} | {r["recall"]*100:.2f}% | {r["old_latency_ms"]:.3f} | {r["latency_ms"]:.3f} | {r["pages"]:,.1f} | {r["rounds"]:.3f} | {r["score_ms"]:.3f} | {r["merge_ms"]:.3f} |')
lines+=['','| k | 旧全局合并次数 | 新全局合并次数 | 新评分批次数 | 旧merge区间 ms | 新merge+评分簿记 ms | 本轮原生搜索 ms | 比同k旧版更快的查询 /40 |',
'|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in s:lines.append(f'| {r["k"]} | {r["old_merge_calls"]:.2f} | {r["merge_calls"]:.2f} | {r["score_batches"]:.2f} | {r["old_merge_ms"]:.3f} | {r["merge_ms"]+r["score_batch_overhead_ms"]:.3f} | {r["native_ms"]:.3f} | {r["faster_than_same_k_v9"]} |')
lines+=['','旧调用次数依据保留的每轮页集合及原1024页满批/尾批策略统计；新调用次数由运行时显式计数。新旧merge计时边界不同，因此附上新merge+评分簿记来避免把移出的advance成本当作优化。所有这些服务时间存在重叠，不能相加得到总体延迟。','',
f'本次平均整体延迟最低的是 **k={best["k"]}**。读页数、轮次、答案及recall均与同k优化前相同；改动仅涉及实现和统一的软件并发参数，搜索工作量保持不变。','',
'## 拆分优化来源与重叠','',
'下面使用相同8查询112–119。中间两列固定旧2048/1024窗口，区分延后合并与规模策略；最后一列为主矩阵统一窗口。旧版数据来自v9已保存的同查询运行，新对照各完整执行一次。','',
'| k | 旧逐批合并 ms | 整轮单块合并 ms | 整轮规模策略、旧窗口 ms | 整轮规模策略、主窗口 ms |',
'|---:|---:|---:|---:|---:|']
ctrl={(r['mode'],r['k']):r for r in a['control_results']}
for k in [0,4]:
 c=ctrl['matched-window',k];d=ctrl['deferred-single',k]
 lines.append(f'| {k} | {c["old_subset_ms"]:.3f} | {d["latency_ms"]:.3f} | {c["latency_ms"]:.3f} | {c["primary_subset_ms"]:.3f} |')
lines+=['','| k | 开启重叠 ms | 关闭重叠 ms |','|---:|---:|---:|']
for k in [0,4]:
 c=ctrl['no-overlap',k];lines.append(f'| {k} | {c["primary_subset_ms"]:.3f} | {c["latency_ms"]:.3f} |')
lines+=['','整轮末尾才开始的合并不能与本轮已经完成的读取重叠；因此合并服务的大幅减少不会等量变成端到端收益。关闭重叠也改变了读/评分批次调度时机，不能用两次时延之差当作精确可加的资源分解。','',
'## 关于“大带宽，多读几页应该很便宜”','',
'实验始终有预取：每个需求页按图出边目标页频次独立选择前k个合格页，排除缓存和本轮需求集合，然后去重，评分结果进入候选前沿。k=4不是整次查询只多4页，而是每个需求页多至4页；累计读量从约1.2万页变为4.3万页。','',
'硬件模型仍采用3stack、每stack1024GB/s HBIO配置。但它同时保留20µs sense、batch_activation=true的同步sense调度、32subarrays/plane、有限内部队列和其他共享资源。源文件明确把这些视为探索性架构假设。接口峰值并不代表此随机页流在该模型中达到了3TB/s。','',
'| k | HBF有在途读取时间 ms | 读阶段payload吞吐 GB/s | HBIO数据忙时之和 µs | HBF与GPU重叠 ms |',
'|---:|---:|---:|---:|---:|']
for r in s:lines.append(f'| {r["k"]} | {r["HBF_outstanding_ms"]:.3f} | {r["measured_read_phase_payload_GBs"]:.1f} | {r["average_HBIO_busy_sum_us"]:.1f} | {r["overlap_ms"]:.3f} |')
lines+=['','吞吐列是实际模拟完成的payload字节数除以HBF在途时间并集，不是用峰值带宽估算的时延，也不是稳态多查询吞吐；HBIO忙时是资源工作量之和，不能直接当关键路径分解。结果表明必须把“模型给定的大带宽接口”与“该访问流实际获得的带宽”分开。不能把这次剩余延迟宣称为预取或ANNS不可消除的硬件下界，更不能据此否定另一种真正支持高并发随机读的HBF。','',
'## 正确性、来源及范围','',
f'- {a["main_cases"]}次主模拟、{a["controls"]}次对照全部匹配同k旧版的答案、recall、读页数和轮次；原生200组逐轮页集合完全一致。',
f'- {g["development_wave_cases"]}个真实开发波次逐项检查完整top128与CPU排序相等；27个随机、相同分数/不同ID、全零和边界长度用例通过。独立CPU重建{len(nav["cases"])}个完整搜索通过。',
'- 完整事件账本校验读取、HBM可见性、评分、最终合并和导航的顺序；重复读取、提前评分、提前合并负例被拒绝。GPU服务时间、各组成部分及字节/页守恒检查通过，监控未发现外来GPU计算进程。',
'- SAME_MODEL_AND_DATA.json验证模型源文件、链接库、有效物理设备配置、数据集/图、query及GT哈希与v9一致。GT沿用v9已做的40查询10M全库校验，不声称本轮又跑了GT穷举。',
'- A6000实际执行FP32距离及候选维护；整体列是HBXim设备模型/EventLab事件队列的动态完成时钟，并非物理HBF硬件测量。功能背板gather、适配器入参设置和模拟器自身执行耗时不冒充硬件服务；原生搜索墙钟保留实际实现开销。GPU评分来自A6000 GDDR6，不能称为已校准HBM整机。',
'- 使用40个历史查询、单次主模拟、固定搜索质量参数。结论针对当前布局、规则和设备模型，不是官方CAGRA性能或所有预取方案的结论。',
'','原始输出：primary.jsonl、native_all.jsonl、三组对照子目录；诊断与选择：merge_bench.jsonl、merge_policy_selection.json、window_selection.json；审计：audit.json、navigation_audit.json、gate.json；实现：backend.cu、wave_merge.cuh、cosim_hbxim.cpp。命令和假设见PROTOCOL.md及运行脚本。','']
(p/'REPORT.md').write_text('\n'.join(lines))
