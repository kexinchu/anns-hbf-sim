from pathlib import Path
import json,statistics as st
P=Path(__file__).resolve().parent;a=json.loads((P/'analysis.json').read_text());sel=json.loads((P/'SELECTED.json').read_text());done=json.loads((P/'COMPLETE.json').read_text());sensitivity=json.loads((P/'SENSITIVITY_COMPLETE.json').read_text());ret=json.loads((P/'retirement.json').read_text());names={'A':'A-demand','Ac':'A-cache','B':'B','C':'C'}
row=lambda m,k:next(r for r in a['rows'] if r['method']==m and r['kind']==k and r['selected'])
pair=lambda m,label:next(r for r in a['pairs'] if r['method']==m and r['comparison']==label)
lines=['# Coupled 逐 CTA 归还信用：单 query 验证与比较','',
'日期：2026-12-07（America/New_York）。GPU阶段成本、并发观察探针和Nsight kernel时间线为本轮实测；完整query latency与HBF请求发出时间来自已有EventLab/OnlineHbm条件模拟。没有物理HBF或原生全GPU搜索的端到端wall测量。','',
'## 主要结果','',
'相同Text2Image10M索引、冻结路径/FP32评分/搜索参数，2个冻结测试query，每次单query，四方法recall@10均100%。coupled整批归还、coupled逐CTA归还、split均在独立校准query上搜索goal1/8/16/32。测试结果不参与选参。所有方案共用新一轮评分、信用归还、FIFO、观察/轮询成本和资源预算。','',
'|方法|整批coupled μs|逐CTA coupled μs|split μs|CTA相对整批降低|split相对最强coupled降低|校准最强coupled|','|---|---:|---:|---:|---:|---:|---|']
for m in sel:
 b,c,s=[row(m,k) for k in ['batch','cta','split']];x=pair(m,'split_vs_strongest_coupled');lines.append(f"|{names[m]}|{b['latency_us']:.2f}|{c['latency_us']:.2f}|{s['latency_us']:.2f}|{100*(1-c['latency_us']/b['latency_us']):+.2f}%|{x['reduction_pct']:.2f}%|{a['strongest_coupled'][m]}|")
lines+=['','|方法|整批goal|逐CTA goal|split goal|','|---|---:|---:|---:|']
for m,x in sel.items():lines.append(f"|{names[m]}|{x['batch']}|{x['cta']}|{x['split']}|")
lines+=['','逐CTA归还不是预设赢家：更早回收可能把后续reserve拆成小批次，增加生产者操作次数。如果校准选择整批归还，应保留它作为兼容的强基线。两个query仅是机制pilot，不支持总体或尾延迟统计结论，也不是原完整测试集95.5%插值结果。','',
'## 相同goal8的因果对照','',
'|方法|CTA相对整批降低|split相对CTA降低|CTA节省query μs|其中评分节省 μs|其中其余关键路径节省 μs|','|---|---:|---:|---:|---:|---:|']
for m in sel:
 x=pair(m,'cta_vs_batch_same8');y=pair(m,'split_vs_cta_same8');lines.append(f"|{names[m]}|{x['reduction_pct']:+.2f}%|{y['reduction_pct']:.2f}%|{x['saving_us']:+.2f}|{x['score_saving_us']:+.2f}|{x['other_saving_us']:+.2f}|")
lines+=['','表中小数位用于事件对账，不代表硬件计时准确度。这里仅改变退休时点；批次实际边界仍可能因到达节奏变化而不同。其余关键路径包含生产者服务、控制/合并和暴露等待，不等于纯HBF等待。各阶段service与overlap不能直接相加当响应时间。','',
'## 信用真的在整批结束前用起来了吗','',
'统计按校准选择的逐CTA coupled配置；均为每query均值。归还提前量是batch_end减producer实际观察并释放frame的时刻，可为负。','',
'|方法|整批结束前回收页数|回收后且原批未结束前发出的新读数|平均frame归还提前 ns|平均完成→被观察 ns|空轮询数|','|---|---:|---:|---:|---:|---:|']
for m in sel:
 r=row(m,'cta');lines.append(f"|{names[m]}|{r['returned_before_batch_end']:.1f}|{r['reused_issue_before_prior_batch_end']:.1f}|{r['frame_return_lead_mean_ns']:+.2f}|{r['observe_delay_mean_ns']:.2f}|{r['empty_polls']:.1f}|")
lines+=['','frame可复用、完成标记被观察、reserve完成、HBF issue是不同事件。没有把atomicAdd发生时刻直接当作下一条读取发出。当前共用生产者策略在无可执行dispatch/publish/reserve时才扫描完成标记；因此观察延迟包括排队，可能大于扫描本身。改变观察优先级是未覆盖的调度策略，不应把本结果称作逐CTA回收的理论上限。每个I/O物理槽位有明确owner，只有旧owner归还后才能分配新owner。','',
'## 下一轮请求发出时间','',
'以下为同一方法、同一query、同一epoch配对，正数表示更早。累计提前不能跨轮相加当总收益；epoch内提前从epoch_known重新起算。','',
'|方法|CTA相对整批平均累计提前 μs|split相对最强coupled平均累计提前 μs|split的epoch内提前 μs|最强coupled→split第一后继请求 μs|','|---|---:|---:|---:|---:|']
for m in sel:
 c=pair(m,'cta_vs_batch_selected');s=pair(m,'split_vs_strongest_coupled');lines.append(f"|{names[m]}|{c['mean_request_advance_us']:+.3f}|{s['mean_request_advance_us']:+.3f}|{s['epoch_local_advance_us']:+.4f}|{s['first_successor_us'][0]:.3f}→{s['first_successor_us'][1]:.3f}|")
lines+=['','图导航轮数、读页总量、精确评分总量未变。逐轮绝对issue时刻和epoch内准备时间保存在request_times.csv；这轮评估的是执行调度，不是图依赖深度或布局再次变化。','',
'## 完成时序的实测与不确定性','',
f"每次观察使用一个32线程CTA，device acquire读取完成标记、ballot生成可回收集合。扫描成本实测中位数{ret['scan_ns']:.2f}ns；包括空扫描在内，均与reserve/publish/dispatch占用同一个串行生产者。完成过程中发生的新通知必须等待下一次扫描，不能免费瞬时可见。",
'GPU融合kernel在所有warp评分写入后做CTA barrier，再发布FREE、coupled信用release atomic以及完成标记release；观察者acquire后复用。split同样获得逐CTA就绪lease回收，I/O帧仍在HBM落地/发布后释放。共享32completion槽位在原scratch/descriptor预算内，没有额外生产者或GPU。消费者阶段计时循环关闭错误检查、保留状态/原子指令；每次合法生命周期及并发复用另行验证，计时循环不冒充完整原生查询闭环。',
'相对时序：一个观察warp上的clock64记录所有页通知，避免跨SM clock64直接相减；长probe的globaltimer/cycle差校准ns/cycle。每种1..32页形状、两种模式64次，使用满页3向量；混合1/2/3向量页的退休时序套用满页profile，评分服务成本仍按实际向量数。',
'主模型把最后一个观察到的CTA放在batch结束时刻，并按实测平均相对提前量安排其余CTA。该公共尾部对齐是条件假设，并非已证明的时间界限，不能宣称每页完成绝对时点已完整校准。',
'Nsight补测1024对observer/worker并发kernel，用CUPTI start/end与观察warp内部周期做时间范围核对。观察者入口+退出差约1.0–1.5μs，无法仅从这组数据唯一拆分。因此额外做下表的偏向coupled的提前归还敏感性，避免只凭主模型认定独立残余。首次profile未预热fused入口，observer先超时，失败记录保留且排除；预热后全部并发核对通过。',
'官方时间字段定义见[NVIDIA CUPTI kernel activity](https://docs.nvidia.com/cupti/api/structCUpti__ActivityKernel8.html)；SQL采用[Nsight Systems分析指南](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)的kernel start/end字段。','',
'## 刻意有利于coupled的时序敏感性','',
'此项不作为公平点估计或已证明硬件上界：将coupled通知放在Nsight均值区间允许的更早端，重新在校准query上调goal；split保持主模型。资源、语义和队列扫描费用不变。该不对称设置用于检验时间对齐不确定性是否可能吃掉残余。','',
'|方法|乐观coupled goal|乐观coupled μs|主模型split μs|split剩余降低|','|---|---:|---:|---:|---:|']
sens=[]
for m in sel:
 t=st.mean(x['latency_ps']/1e6 for x in sensitivity['test'] if x['method']==m);s=row(m,'split')['latency_us'];pct=100*(1-s/t);sens.append(dict(method=m,coupled_us=t,split_us=s,remaining_pct=pct));lines.append(f"|{names[m]}|{sensitivity['selected'][m]}|{t:.2f}|{s:.2f}|{pct:+.2f}%|")
(P/'sensitivity_analysis.json').write_text(json.dumps(sens,indent=2))
lines+=['','这些仍是两个query上的条件结果。负数代表该有利假设下coupled更快，正数仅表示在这一特定敏感性设置中仍有残余，不能排除未覆盖的持久化完整frontier融合、联合带宽争用或硬件时序。','',
'## 正确性、公平性与工件','',
f"- 52个小图配置、21个事件删除反例及3个提前复用/重复观察/槽位覆盖反例通过；GPU48种状态/评分组合、8个真实query评分逐bit一致，状态/FIFO/复用各10000代检查通过。主实验{done['cal_cases']}个校准和{done['test_cases']}个测试逐页检查全部通过；敏感性16个校准＋8个测试另行通过。",
'- 8GiB容量上限、相同实际预留HBM字节数、32读信用/帧、128ready lease、256MiB冷query cache、同一生产者CTA32threads、最多32页评分CTA、单query。生产者轮询不免费，也不与其自身R/P/D并发。',
'- 另将当前真实向量/查询逐维FP32标量评分与冻结trace逐bit核对，当前图的每轮邻居需求与trace核对，8个案例全部一致，并保存访问数据哈希。固定原输入和搜索路径。A-demand按需求评分；A-cache整页预评分缓存但不提前准入额外导航；B图布局＋页内候选；C训练布局＋页内候选。',
'- 现有HBF sense2.72μs、core16B/ns配置沿用，完整query未跑物理HBF。GPU阶段温热测量，未校准真实DMA轮询/doorbell、冷缓存、共享HBM读写/生产者消费者缓存争用；消费者stage成本单独测，联合争用尚不是完整模型。',
'- 相比上一轮，补计了观察、空轮询和release/完成标记同步，重新测量阶段成本，因此绝对latency不可跨轮直接归因于逐CTA优化。因果比较使用本轮相同成本的batch控制。',
'- GPU0无外来compute任务时才校准/采样，逐组检查；回放最多4个nice19 CPU worker，独立临时目录。没有操作其他任务、时钟、功率或驱动。',
'- 保留GPU raw probes、Nsight .nsys-rep/sqlite、失败首次profile、原始ledger、命令、校准选择、hash和每query输出。原single-query-batch-20261206完全未改写。',
'', '核心文件：CONTRACT.md、queue.cu/cubin、gpu_cta.py、retirement.json、profile_analysis.json、replay.cpp、checks.py、extra_checks.py、run_matrix.py、sensitivity.py、MANIFEST.json、events/、sensitivity/、analysis.json、request_times.csv、FINAL_CHECKS.json。']
main=[pair(m,'split_vs_strongest_coupled')['reduction_pct'] for m in sel];change=[pair(m,'cta_vs_batch_selected')['reduction_pct'] for m in sel]
lines[3:3]=[f"本轮逐CTA coupled相对整批coupled的latency降幅为{min(change):+.2f}%～{max(change):+.2f}%（负数为变慢），未观察到提速；校准均保留整批coupled作为较强基线。主模型中split残余为{min(main):.2f}%～{max(main):.2f}%；偏向coupled的提前归还敏感性中剩余{min(x['remaining_pct'] for x in sens):.2f}%～{max(x['remaining_pct'] for x in sens):.2f}%。这些是两查询条件模拟结果，不是物理HBF收益或理论下界。",'']
(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
