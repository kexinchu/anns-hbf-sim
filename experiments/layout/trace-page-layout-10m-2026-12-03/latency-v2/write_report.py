import json
from pathlib import Path
from trace_io import P
r=json.loads((P/'analysis/results.json').read_text());m=r['matched'];d=r['deltas'];s=r['selected'];labels={'A':'A-demand','Ac':'A-cache','B':'B：图布局＋页内候选','C':'C：训练布局＋页内候选'}
f=['# 加强 A 与 GPU 内核后的 10M 条件 latency 对比','', '**这是 GPU 阶段实测校准后的条件事件模拟，不是 HBF 或原生 GPU 搜索端到端实测。**质量来自 4096 条测试查询，latency 来自固定 8 条查询的一次并发突发；所有结果在相邻 L 端点间插值到 95.5% recall@10。不是单一配置的直接同召回率实测。','',f"加强内核、加入整页距离缓存并分别调参后，C 相对 A-cache 的平均响应变化为 **{d['C/Ac']['mean_response_us']:+.2f}%**；B 相对 A-cache 为 **{d['B/Ac']['mean_response_us']:+.2f}%**；C 相对 B 为 **{d['C/B']['mean_response_us']:+.2f}%**。旧版 C/A-demand 约 -26.23% 使用另一套成本和配置，不能当作上限或直接归因于训练布局。",'', '## 同召回率、同资源结果','', '| 方法 | 平均 response（ms） | 8 查询完成（ms） | 读页/查询 | 评分/查询 | 读页轮次/查询 |','|---|---:|---:|---:|---:|---:|']
for mode,v in m.items():f.append(f"| {labels[mode]} | {v['mean_response_us']/1000:.3f} | {v['makespan_us']/1000:.3f} | {v['pages']:.1f} | {v['scores']:.1f} | {v['rounds']:.2f} |")
f+=['','上表的工作量与 latency 都来自同一 8 条计时查询。读页轮次只计包含新 HBF 读的搜索波次；全部导航轮次（含仅命中缓存的轮次）另存于 endpoints.csv 的 navigation_epochs。两者都不乘固定延迟来估算 response。所有方案共享 8 GiB 模拟 HBM、每查询 256 MiB 冷页缓存、32 个读信用/页帧、一个 GPU 服务队列；16 B/node/query 的状态预留对所有方法一致。','', '## 归因','',f"- A-cache/A-demand：response {d['Ac/A']['mean_response_us']:+.2f}%，评分 {d['Ac/A']['scores']:+.2f}%。本轮两者选出的 width、页批次上限、L 端点和插值权重完全相同，导航路径严格一致；这项差值对应兼容原导航语义的缓存优化。",f"- B/A-cache：response {d['B/Ac']['mean_response_us']:+.2f}%，读页 {d['B/Ac']['pages']:+.2f}%，依赖轮次 {d['B/Ac']['rounds']:+.2f}%。这是允许页内额外节点进入导航后的净变化。",f"- C/B：response {d['C/B']['mean_response_us']:+.2f}%，读页 {d['C/B']['pages']:+.2f}%，依赖轮次 {d['C/B']['rounds']:+.2f}%。只有这一项对应训练布局相对图布局的剩余差异。",'', '四种方法本轮都选择 width=16、页批次上限=32；B/C 为匹配召回率使用不同 L。因此 B/A-cache 和 C/B 是同质量下的系统比较，不是固定 L 的单因素比较。样本量不支持总体 P95、稳态 QPS 或显著性结论。','', '## GPU 服务与读算重叠','', '| 方法 | 距离评分服务（ms/批次） | 候选合并服务（ms/批次） | 控制服务（ms/批次） | HBF 在途并集（ms） | 读算重叠并集（ms） | 仅 HBF 在途（ms） |','|---|---:|---:|---:|---:|---:|---:|']
for mode,v in m.items():f.append('| '+labels[mode]+' | '+' | '.join(f"{v[k]/1000:.3f}" for k in ['score_service_us','merge_service_us','control_service_us','HBF_outstanding_union_us','overlap_us','HBF_only_us'])+' |')
f+=['','服务总量按整个 8 查询批次统计，不是每查询 response；在途并集包含排队，且与 GPU 服务重叠，不能相加。GPU 服务队列忙碌不等于 SM 利用率。旧报告的 `HBF Lat/批次` 实际是候选合并服务，已改正标签，旧数字未改。','', '## 公平调参与原始质量端点','', '| 方法 | 校准选择的 width / 页批次上限 | L 下/上端点 | recall 下/上端点（4096条） | recall 下/上端点（计时8条） | 上端点权重 |','|---|---|---|---|---|---|']
for mode,b in r['brackets'].items():
 cohort=[next(e['recall_latency_cohort'] for e in r['endpoints'] if e['name']==f"test_{b[k]['tag']}_t{b['tile']}") for k in ['lower','upper']]
 f.append(f"| {labels[mode]} | {s[mode]['tag']} / {b['tile']} | {b['lower']['L']} / {b['upper']['L']} | {b['lower']['recall']:.6f} / {b['upper']['recall']:.6f} | {cohort[0]:.4f} / {cohort[1]:.4f} | {b['upper_weight']:.6f} |")
f+=['','全部四方法都测 width={4,16}、评分页批次上限={8,32}，只依据独立校准查询选配置。共同按形状选择已通过验证的评分/合并内核，选择只看拟合数据。L 沿用独立质量校准搜索。没有按测试 latency 挑赢家。','', '## 验收与边界','', '- A/A-cache 36 组独立语义检查通过，1604 次后续距离缓存复用；小规模 24 个事件配置、2 项负向变异通过；10M 的 256 条路径核对通过。','- GPU 24 个评分、112 个排序正确性用例通过；八个评分/排序内核族通过留出形状门槛；控制→评分→合并组合预测误差中位数 3.62%、最大 4.65%。','- 评分比较 thread/warp ×128/256 线程；合并比较 bitonic/CUB ×128/256 线程。全部 FP32；未测 Tensor Core/低精度，CUB 仍是全排序后输出 top-L，不能宣称全局最优。','- 物理 HBF 未校准；使用旧模型 sense=2.72 μs、Core=16 B/ns。GPU 实测为热驻留阶段，原生完整控制、冷缓存、页解析与共享带宽争用尚未完整校准，数值只能作条件模拟。','- 完整方法、失败记录和执行资源说明见 [REPORT_METHODS.md](REPORT_METHODS.md)。','', '## 工件','', '- [原始端点表](analysis/endpoints.csv)、[插值权重与全部结果](analysis/results.json)','- [GPU 留出形状验收](gpu/validation.json)、[独立组合验收](gpu/control_pipeline.json)','- [冻结查询与参数网格](data/frozen.json)、[10M 路径核对](data/validation.json)','- [实验合同](CONTRACT.md)、[执行 manifest](runs/manifest.json)、[完成标记](runs/COMPLETE.json)','']
cohort_values={round(e['recall_latency_cohort'],10) for e in r['endpoints'] if e['split']=='test'}
if len(cohort_values)==1:
 idx=f.index('## 同召回率、同资源结果');f[idx:idx]=[f"本次 8 条计时查询在全部测试端点上的实际 recall@10 都为 {next(iter(cohort_values))*100:.2f}%。因此计时子集也没有方法间质量差异，但它不等于 4096 条查询上的 95.5% 质量目标，且不足以代表总体难度分布。",'']
margins=[]
for mode in ['A','Ac','B','C']:
 cal=sorted([e for e in r['endpoints'] if e['split']=='cal' and e['mode']==mode],key=lambda e:e['mean_response_us']);gap=100*(cal[1]['mean_response_us']/cal[0]['mean_response_us']-1);margins.append(f"{labels[mode]} {gap:.2f}%")
idx=f.index('## GPU 服务与读算重叠');f[idx:idx]=['校准中最佳与次佳配置的 response 差距：'+ '；'.join(margins)+'。这些是条件模型中的最小值选择；小差距可能被成本近似误差改变。留出形状误差不是统计置信区间，也不是所有搜索情形的误差上界。','']
ratios=[v['GPU_busy_union_us']/v['makespan_us']*100 for v in m.values()]
interpret=[f"这组突发中，GPU 服务队列忙碌时间占 makespan 的 {min(ratios):.2f}%–{max(ratios):.2f}%。它描述单服务队列排队/服务模型，不是 SM 利用率。HBF 在途时间与 GPU 大量重叠，因此不能把观察到的 response 收益全部归因为 HBF 关键依赖链缩短；全局 HBF-only 小也不代表每条查询没有 HBF 等待。尚未做消除 HBF 等待的反事实，不能据此给出 HBF 链的因果贡献比例。",'',f"A-cache/A-demand 的实际评分数变化为 {d['Ac/A']['scores']:+.2f}%，评分内核调用数变化为 {d['Ac/A']['score_kernel_calls']:+.2f}%。这两个量需要一起看：整页预评分增加向量工作量，同时可能减少后续小批次调用。具体收益已经计入评分服务成本，而不是把额外计算设为零。",'']
idx=f.index('## 公平调参与原始质量端点');f[idx:idx]=interpret
fit=json.loads((P/'gpu/fit.json').read_text());kt=['## GPU 内核实测形状对比','','单位为 μs/次设备阶段，热驻留输入，CUDA Graph 内测量；不是查询 latency。表内各族取已测线程配置的最小值。','','| 阶段 | 输入数 | thread / bitonic 最好 | warp / CUB 最好 |','|---|---:|---:|---:|']
for kind,n,a,b in [('S',24,'thread','warp'),('S',96,'thread','warp'),('M',64,'bitonic','radix'),('M',128,'bitonic','radix'),('M',512,'bitonic','radix'),('M',1024,'bitonic','radix')]:
 costs=[min(v['ns'] for v in fit if v['kind']==kind and v['n']==n and v['kernel'].startswith(k))/1000 for k in [a,b]]
 kt.append(f"| {'距离评分' if kind=='S' else '候选合并'} | {n} | {costs[0]:.3f} | {costs[1]:.3f} |")
kt+=['','小形状并非 CUB 必胜；所有方法使用共同的分形状选核表，见 dispatch.json。',''];idx=f.index('## 验收与边界');f[idx:idx]=kt
g=['## 4096 条质量查询的工作量','','这张表使用全部质量查询；不要与上面的 8 条计时查询混算百分比。A-cache 的全体评分量没有单独执行统计，因此不填。','','| 方法 | 页/查询 | 轮次/查询 | 评分/查询 |','|---|---:|---:|---:|']
for mode,v in m.items():
 score='未测' if v['quality4096_scored'] is None else f"{v['quality4096_scored']:.1f}"
 g.append(f"| {labels[mode]} | {v['quality4096_pages']:.1f} | {v['quality4096_rounds']:.2f} | {score} |")
g.append('');idx=f.index('## 工件');f[idx:idx]=g
(P/'REPORT.md').write_text('\n'.join(f))
