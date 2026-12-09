import json,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
s=json.loads((p/'summary.json').read_text());b=json.loads((p/'compute.json').read_text())
text='''# A6000 B=1 关联页扩展：实测与条件模型

2026-12-03。完成 GPU1 实测、真实 10M 图上的 CPU 功能搜索和独立 HBF 参数模型。没有物理 HBF 测量，没有修改原模拟器或打开其性能门禁。

## 结论

本次计算测量显示合并页面能摊薄单次启动与选择成本，但未找到跨全部条件唯一最优的页数。1–8 页总评分时间基本平坦；4096 页是测试范围内每页成本最低点，不是查询最优点。当前 graph-edge-count 关联规则未在普通 width16 基线上取得额外收益。不能外推所有关联页算法都无效。

## GPU 实测

A6000 GPU1；GPU0 另有任务，未干预。13 个页数 × 2 个评分线程配置，FP32 完整向量；每形状比较 CPU FP64 分数与 top10 IDs，全部通过。128/256线程评分控制取较快者，选择采用 warp 层级 top10。v1 的同步密集选择实现保留单独工件，不用其慢速结果制造算法优势。

4KiB/page，3条记录/page；每条 D200 FP32 向量800B＋64个uint32邻居256B，页内剩余928B padding。B=1 means one query, not one page. 页数据已在GPU，H2D/CPU gather不计入计算。warm是CUDA Graph每次20轮、7次重复中位数；cold为先写64MiB驱逐缓冲后单次评分的15次中位数，可能含Python发射空隙。warm/cold不是严格硬件上下界。

| 页数 | 向量数 | warm评分+top10 μs | eviction评分+top10 μs | warm μs/page |
|---:|---:|---:|---:|---:|
'''
for x in b:text+=f"|{x['pages']}|{x['n_vectors']}|{x['warm_us']:.3f}|{x['cold_us']:.3f}|{x['warm_us']/x['pages']:.4f}|\n"
text+='''
## 关联规则与功能搜索

使用已有10M degree64图与BFS排列，重新按3条记录分组；保留所有边、完整FP32，不是完整Starling复现。对页内3个节点的出边统计目标页频次，保存top32关联页；对当前需求页用倒数排名投票合并，排除已读页，再取额外0/4/16/64页。另有random16对照。规则不用查询GT或未来访问轨迹；它是一个简单图结构启发式，不是已优化关联策略。

概念上的全量top32目录约427MB IDs，另计长度/元数据与40MB排列映射。CPU原型按需计算同样的目录内容，目录计算/访问成本没有计入下表，不能理解为免费控制已经实现。

固定32条查询，GT为既有全10M exhaustive FP32结果。候选池128/256，展开宽度1/4/16，四个固定入口；每个返回页所有记录参与精确IP评分与候选竞争。每种策略都重新运行闭环，不重放固定未来路径。后续宽度控制是本轮探索，不称独立确认集。没有配置触及512轮上限。

## 端到端筛查模型（不是完整搜索实测）

下表为20μs冷页bank服务、3TB/s链路、512 banks、QD32或256；页均衡分配bank，bank串行、不同bank并行、链路串行、完成后释放QD。每轮读取完成后加GPU形状插值成本。读时延不是每页串行累加，也不是无限并发下永远只付一次。

**重要限制：GPU只测了评分+top10，实际搜索的L128/256 frontier合并、去重、关联目录选择、邻接处理和原生调度尚未GPU计时。下列时间仅为条件筛查估计，不是完整GPU+HBF端到端时间，也非经过证明的性能下界。** 已有CPU参考不是native CAGRA，结果不用于声称击败成熟强基线。

| L | width | 关联策略 | 额外页/轮上限 | recall@10 | 平均轮次 | 平均页数 | QD256 ms | QD32 ms |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
'''
for r in s:
 def sc(qd):return next(x['screen_ms'] for x in r['scenarios'] if x['latency_us']==20 and x['bw_GBs']==3000 and x['qd']==qd)
 text+=f"|{r['L']}|{r['width']}|{r['mode']}|{r['extra']}|{r['recall']:.4f}|{r['rounds']:.2f}|{r['pages']:.2f}|{sc(256):.3f}|{sc(32):.3f}|\n"
text+='''
width16,L256：extra16/64两组各32条最终有序top10 IDs均与extra0相同。extra64页数增加10.40%，轮次仅减少0.57%。在latency={3,10,20,50}μs × BW={100,1000,3000}GB/s × QD={32,256}的24个模型条件中，extra16慢约0.99–2.51%，extra64慢约3.78–10.01%。这是该模型的确定性参数结果，不是统计显著性证据。

在20μs、3TB/s下，去掉bank/QD瓶颈、每轮全部页面同时启动的乐观模型，width16的extra0/16/64分别约0.889/0.892/0.899ms，仍无收益；使用eviction GPU测量的QD256模型约1.534/1.557/1.621ms，方向相同。

## 如何解释空间

- 普通宽展开已能将多个确定需求页一起提供给GPU。L256下width1→16，召回.975→.9844，轮次271.41→21.91；这是功能轨迹的变化，不是GPU实机加速。
- 首版width1的关联扩展收益很小，并且读取量显著增加。不能用弱串行基线声称预取必要。
- 本轮page关联使用原始出边频率和排名，可能重复覆盖已经由frontier产生的需求。是否存在更好的互补/路径相关目录仍未验证。
- 单查询4KiB页要达到3TB/s且latency20μs，需要约14649页在途。QD256场景仅按QD给出的宽松payload上限约52.4GB/s；所以链路峰值远不是应用可达带宽。512banks参数同样是假设，不是HBF器件规格。
- 13个shape中每页成本最低为4096页，但这意味着一次读取16MiB/评分12288向量。不能由算子效率推导应该每轮搜索这么多数据。小工作量1–8页固定成本明显；已经确定需要数百页时聚合有价值。
- 完整吞吐结论还缺原生GPU图搜索、完整候选维护计时、物理HBF参数校准、更多查询/数据集和在线到达负载。32查询不能支撑p99或全局最佳参数。

## 可复核材料

compute.json：全部GPU形状、重复与正确性；search.json / controls.json / wide_related.json：逐查询答案和每轮页数；summary.json：24条件扫描；guard.jsonl：GPU1无外来进程的检查点；manifest.json与query-gt-provenance.txt：源数据/代码哈希。analyze.py验证每轮页数守恒、终止、唯一合法结果以及模型单页/QD/bank/带宽边界。GPU0与CPU共享宿主环境，未宣称CPU隔离。
'''
(p/'RESULTS.md').write_text(text)
(p/'SHA256SUMS').write_text('\n'.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name for f in sorted(p.glob('*')) if f.is_file() and f.name!='SHA256SUMS')+'\n')
print('WROTE RESULTS.md')
