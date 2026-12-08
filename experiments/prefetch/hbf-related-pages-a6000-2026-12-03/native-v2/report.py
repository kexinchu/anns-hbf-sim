import json,csv,statistics,random
from pathlib import Path
P=Path(__file__).resolve().parent
s=json.loads((P/'summary.json').read_text());raw=json.loads((P/'modeled_per_query.json').read_text());micro=list(csv.DictReader((P/'micro.csv').open()));legacy=json.loads((P/'legacy_control.json').read_text())
rules={0:'none',1:'count',2:'normalized',3:'centroid'}
def label(c):return f"L={c[1]}, width={c[2]}, extra={c[3]} {rules[c[4]]}, tile={c[0] or 'whole'}"
def val(c,sc='default'):return next(x for x in s if x['config']==c and x['scenario']==sc and x['split']=='validation')
def belongs(c,f):return bool(c[3])==f.endswith('related') and bool(c[0])==f.startswith('overlap')
# Exploratory common quality point. No claim of a pre-registered independent confirmation.
primary=[]
for family in ['wide','related','overlap_wide','overlap_related']:
 cand=[x for x in s if x['scenario']=='default' and x['split']=='tune' and belongs(x['config'],family) and abs(x['recall']-.95625)<1e-9 and abs(val(x['config'])['recall']-.990625)<1e-9]
 assert cand,family
 win=min(cand,key=lambda x:x['modeled_ms']);primary.append(dict(family=family,tune=win,validation=val(win['config']),high=val(win['config'],'high_parallel')))
(P/'matched_recall.json').write_text(json.dumps(primary,indent=2))
def paired(c1,c0,sc='default'):
 a={r['query']:r['modeled_ms'] for r in raw if r['config']==c1 and r['scenario']==sc and r['split']=='validation'}
 b={r['query']:r['modeled_ms'] for r in raw if r['config']==c0 and r['scenario']==sc and r['split']=='validation'}
 ds=[a[q]-b[q] for q in sorted(a)];rng=random.Random(20261203);boot=sorted(statistics.mean(rng.choices(ds,k=len(ds))) for _ in range(3000))
 return dict(mean_delta_ms=statistics.mean(ds),query_bootstrap_95=[boot[75],boot[2924]],note='Query variation only; does not include timing-order bias or HBF model uncertainty')
paired_results={r['family']:paired(r['validation']['config'],primary[0]['validation']['config']) for r in primary[1:]}
(P/'paired_comparisons.json').write_text(json.dumps(paired_results,indent=2))
text='''# 原生 GPU 重测：距离、frontier、launch 与 HBF 全查询延迟

2026-12-03。结论仅针对现有10M图和页布局、B=1、A6000以及下述模拟场景。旧followup目录保留，不使用其约70us作为GPU距离计算成本，也不沿用其“整轮一定最好”的推断。

## 开销归因与实现

同一数据前缀、同一query80、16页48个D200 FP32向量、已有frontier256。CUDA Graph计时摊销发射开销，warm microbenchmark；所有新路径输出经CPU精确排序验证。

| 阶段 | 旧通用排序路径 us | 新有界选择路径 us |
|---|---:|---:|
'''
new={r['stage']:float(r['graph_us']) for r in micro if r['pages']=='16'};old={r['stage']:r['graph_us'] for r in legacy['measurements']}
for title,a,b in [('距离计算',old['distance'],new['distance']),('frontier维护',old['legacy_frontier'],new['frontier']),('合计',old['legacy_combined'],new['combined'])]:text+=f'| {title} | {a:.2f} | {b:.2f} |\n'
empty=next(r for r in micro if r['stage']=='empty');sync=next(r for r in micro if r['stage']=='host_empty_sync')
text+=f'''
空kernel的Graph计时约{float(empty['graph_us']):.2f}us；普通C++连续发射的event envelope约{float(empty['native_us']):.2f}us/次；单次空kernel加host同步约{float(sync['native_us']):.2f}us。三者是不同口径，不能全部加到每个kernel上。完整搜索计时已包含实际C++发射、同步、termination与结果取回。

CAGRA论文和cuVS源码提供了有界top-M、GPU状态维护、并行距离计算的参考。实际选择原语使用官方Faiss BlockSelect，不是自称复刻了cuVS CAGRA全套实现。旧路径的concat/float64 stack/lexsort被移除；新路径只保留有界warp队列并归并。在线页去重、关联投票、页均值评分和frontier更新全部在GPU，Python仅准备数据、监控GPU、分析离线结果。

发现并修正了GPU控制中的单线程扫描：使用CUB前缀扫描选父节点、warp归约归一化投票、并行追加页。首版原生与修正后34,560次运行最终ID和11,520条完整轨迹的逐轮页面集合完全相同。共同配置L128/width64在同一64个验证查询上的驻留时间约1.04ms→0.75ms，属于实现收益，不属于关联页算法收益。

## 负载与公平性

10M Text2Image，D200 FP32 inner product，degree64，已有BFS页布局；每4KiB页3个完整向量及邻接记录，无量化。固定4个入口，frontier64/128/256/512，正常宽度8/16/32/64。关联页不仅测width16，也补测width32/64；extra16/64，count、fixed-point normalized和centroid共3规则。按本轮规则独立重跑自适应搜索。

前32个查询（test80:112）调参，后64个（112:176）验证。共228配置、21,888条查询轨迹、65,664次运行。每查询3次，首次收集逐阶段数据与页轨迹，后两次测无逐轮trace读回的整体驻留时间；payload计时事件仍存在于所有重复中。不是p99或生产serving测量。全局参数顺序未随机化，小幅差异不应宣称统计显著。

## 相同 recall 的比较

以下是探索扫描中找到的共同质量点：**调参mean recall@10=0.95625，验证mean recall@10=0.990625**。在这个共同点内按调参延迟选择各类配置，不用验证集延迟挑赢家。这个共同质量点本身来自探索，不能称为事前注册的确认性评估。相同均值不保证逐查询错误相同；同一策略切换tile则已验证最终ID完全相同。

| 路径 | 参数 | 驻留实测 ms | 默认HBF整体预测 ms | 高并行HBF整体预测 ms |
|---|---|---:|---:|---:|
'''
for r in primary:
 v=r['validation'];text+=f"| {r['family']} | {label(v['config'])} | {v['resident_ms']:.3f} | {v['modeled_ms']:.3f} | {r['high']['modeled_ms']:.3f} |\n"
base=primary[0]['validation']['modeled_ms'];ov=primary[2]['validation']['modeled_ms'];rel=primary[1]['validation']['modeled_ms']
text+=f'''
这个共同点的默认模型下，宽展开重叠相对宽展开的变化为{(ov/base-1)*100:+.2f}%；关联页相对宽展开为{(rel/base-1)*100:+.2f}%。这些是条件模拟的整体时间变化，不能称为真实HBF加速。`paired_comparisons.json`仅对验证查询重采样，未覆盖硬件模型误差、计时顺序偏差。

另有严格按调参recall门槛选出的全部结果在selected.json；必须检查validation_meets_target，不能把不同实际recall的方案标成严格等质量。调参集有难查询：已对最差4例做GPU全库穷举，其GT集合全部匹配；未剔除这些查询来抬高recall。这个小样本调参集的高目标并非所有策略都能达到。

## 读取与计算重叠的实际含义

GPU实测使用两个CUDA流，gather已知页与上一tile的评分/合并并行；内部事件明确依赖，最多两个未消费tile。数据读到显式query cache后才能用于评分或导航。下一轮仍等本轮候选维护结束，不提前知道未来地址。

HBF模型与实际gather不同：一个全局有限队列和bank/link状态跨tile持续存在，先允许两个tile的页请求在途，计算完成才释放buffer。每个实际页的媒体完成与payload交付分别建事件，compute等待所属tile全部返回。这个模型允许并发媒体服务，不把每个tile强行当成串行I/O批次。每个被推测读取的页都计费。

| 固定L128/width64，无额外页 | 驻留实测 ms | 默认HBF整体预测 ms | 高并行HBF整体预测 ms |
|---|---:|---:|---:|
'''
for tile in [0,512,1024]:
 c=[tile,128,64,0,0];v=val(c);h=val(c,'high_parallel');text+=f"| {tile or '整轮'} | {v['resident_ms']:.3f} | {v['modeled_ms']:.3f} | {h['modeled_ms']:.3f} |\n"
text+='''
同一配置上述三条路径的返回ID、逐轮页面集合与recall相同，区别是执行组织及其成本。重叠隐藏部分等待读取，但会增加frontier更新次数；不能只报告被隐藏的I/O，忽略多算和多次候选维护。

## 模型如何计入整体延迟

`T_HBF = T_resident_native - T_resident_gather_compute + T_HBF_gather_compute`。

T_resident_native使用完整C++查询时间（后两次均值）；被替换部分根据实际每tile的gather/compute事件与双缓冲依赖重建。CUDA Graph dispatch/event/advance间隙、GPU选页/去重、C++同步和最终termination都保留在剩余项里，未把它们设成0。负剩余项直接拒绝，不静默裁剪。首次profile与随后两次wall组合本身仍有采样误差。

默认场景：20us媒体服务，3TB/s有效payload，QD256，512 banks，page_id%banks映射。QD256在20us下限制窗口吞吐约52.4GB/s，不能宣称饱和3TB/s。高并行场景：QD16384、32768 banks，仍为20us/3TB/s。另有3us和50us敏感性。它们都不是经硬件校准的HBF规格；3TB/s也不是A6000实际外部写入带宽。A6000是GDDR6设备，无法把这些数字当作真实GPU–HBM–HBF端到端测量。

源数据驻留GPU仅充当HBF功能后端，约13.65GB backing未计为HBM服务状态；实际查询状态约4GB（含显式512MiB cache、640MB目录、centroid2.667GB及映射/visited），在假设8GiB预算内。没有实际容量受限设备或HBM硬件验收。本次固定布局，没有测试所有HBM缓存配置或graph常驻替代方案。

## 正确性与证据边界

- GPU距离对FP64参考检查；有界选择对CPU完整排序验证，含78种空输入、分数相同、容量16..512及长输入案例。
- 18个CPU参考闭环案例覆盖3种tile组织；ID和逐轮页面集合一致。并行控制改动前后全量34,560次运行一致。
- 最终全部配置验证重复运行一致、tile切换一致、页ID有效且每查询不重复读取；模型输出里保留每个查询的实际recall。
- 两个独立HBF事件实现的100个随机案例一致，另有3个独立手算双缓冲/QD时间线检查。它们证明实现与定义一致，不证明物理HBF模型已校准。
- GPU1实验受guard保护，检测到其它GPU1进程即拒绝/停止自身测量；GPU0和其它作业未中断。
- 这里是CAGRA思路指导的自定义paged-search实现，并未证明达到原生cuVS的最佳性能。微基准warm数据与整体查询的访存状态不同。该图/布局、样本量与硬件代理都限制外推。

## 主要文件

- main.cu、kernels.cuh：GPU闭环搜索与原生driver；SOURCES.md记录CAGRA和官方BlockSelect来源。
- micro.csv、micro_samples.jsonl、legacy_control.json：分解和同输入对照。
- summary.json、selected.json、matched_recall.json、modeled_per_query.json：完整曲线、选择和逐查询整体预测。
- audit.json、smoke_audit.json、control_optimization_audit.json、model_audit.json、gt_audit.json：正确性证据。
- hbf_model.cpp、analyze.py：透明有限资源模型；model_check.py为独立差分与手算检查。
- manifest.json：源文件和原始工件大小及SHA256。完整runs.jsonl、wide_related_runs.jsonl和首版完整trace保留在远端 `/home/kec23008/hbf-related-pages-native-v2-2026-12-03/`，未为缩小报告而丢弃。其余关键工件已取回本目录。

没有新增方法优越性或论文novelty结论。可以确定旧70us主要是实现开销；关联页是否值得，仍须由减少的关键依赖轮次偿还新增选页、读取和候选维护成本。
'''
(P/'RESULTS.md').write_text(text)
print(json.dumps(primary,indent=2));print('PAIRED',paired_results)
