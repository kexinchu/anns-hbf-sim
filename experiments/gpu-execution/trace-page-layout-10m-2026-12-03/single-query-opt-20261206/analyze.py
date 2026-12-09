from pathlib import Path
import json,statistics as st,hashlib
P=Path(__file__).resolve().parent
resident=json.loads((P/'resident_results.json').read_text());rr=resident['results'];cal=json.loads((P/'calibration.json').read_text())
rows=[]
for mode in ['A','Ac','B','C']:
 for kind in ['warp','cta']:
  for split in [0,1]:
   cases=[json.loads((P/'events'/f'{mode}_q{q}_{kind}_split{split}'/'PASS.json').read_text()) for q in range(2)]
   row=dict(mode=mode,kernel=kind,split=split,latency_us=st.mean(c['query']['response_ps']/1e6 for c in cases),next_request_us=st.mean(c['first_request_ps']['1']/1e6 for c in cases),pages=st.mean(c['query']['pages'] for c in cases),scores=st.mean(c['query']['scores'] for c in cases),peak_leases=max(c['summary']['peak_ready_leases'] for c in cases),reserved_HBM_bytes=cases[0]['summary']['reserved_HBM_bytes'])
   for name in ['score_service_ps','merge_service_ps','control_service_ps','HBF_outstanding_union_ps','GPU_busy_union_ps','overlap_ps']:row[name.replace('_ps','_us')]=st.mean(c['summary'][name]/1e6 for c in cases)
   # Compare matching read-wave request release times against this method's coupled warp.
   advances=[];case_advances=[]
   for q,c in enumerate(cases):
    base=json.loads((P/'events'/f'{mode}_q{q}_warp_split0'/'PASS.json').read_text());assert set(c['first_request_ps'])==set(base['first_request_ps']);a=[(base['first_request_ps'][e]-t)/1e6 for e,t in c['first_request_ps'].items() if int(e)>0];advances+=a;case_advances.append(dict(query=q,latency_us=c['query']['response_ps']/1e6,next_read_advances_us=a))
   row.update(mean_next_read_advance_us=st.mean(advances),min_next_read_advance_us=min(advances),max_next_read_advance_us=max(advances),cases=case_advances)
   # Count actual launch-size distribution, not launched CTAs as utilization.
   batches=[]
   for q in range(2):
    bytime={}
    for line in (P/'events'/f'{mode}_q{q}_{kind}_split{split}'/'ledger.jsonl').open():
     e=json.loads(line)
     if e['event']=='score_start':bytime[e['t']]=bytime.get(e['t'],0)+e['value']
    batches+=list(bytime.values())
   row.update(score_calls=len(batches)/2,mean_score_batch=st.mean(batches),max_score_batch=max(batches));rows.append(row)
actual=[]
for mode in ['A','Ac','B','C']:
 for kind in ['warp','cta']:
  x=[r for r in rr if r['mode']==mode and r['kernel']==kind]
  actual.append(dict(mode=mode,kernel=kind,median_ms=st.median(r['wall_us'] for r in x)/1000,min_ms=min(r['wall_us'] for r in x)/1000,max_ms=max(r['wall_us'] for r in x)/1000,next_request_us=st.median(r['requests'][1]['issued_us'] for r in x),score_interval_ms=st.median(r['score_event_us'] for r in x)/1000))
(P/'analysis.json').write_text(json.dumps(dict(conditional=rows,resident_actual=actual),indent=2))
import csv
with (P/'request_times.csv').open('w') as f:
 writer=csv.writer(f);writer.writerow(['method','query','kernel','split','epoch','baseline_issue_us','issue_us','cumulative_advance_us','interval_since_previous_read_wave_us'])
 for m in ['A','Ac','B','C']:
  for q in range(2):
   base=json.loads((P/'events'/f'{m}_q{q}_warp_split0'/'PASS.json').read_text())
   for k in ['warp','cta','ctafast']:
    for sp in [0,1]:
     path=P/'events'/f'{m}_q{q}_{k}_split{sp}'/'PASS.json'
     if not path.exists():continue
     c=json.loads(path.read_text());prev=None
     for ep,t in sorted(c['first_request_ps'].items(),key=lambda kv:int(kv[0])):
      writer.writerow([m,q,k,sp,ep,base['first_request_ps'][ep]/1e6,t/1e6,(base['first_request_ps'][ep]-t)/1e6,'' if prev is None else (t-prev)/1e6]);prev=t
get=lambda m,k,s:next(r for r in rows if (r['mode'],r['kernel'],r['split'])==(m,k,s))
lines=['# 单 query warp/CTA 与 I/O 信用分离实验','', '日期：2026-12-06。先通过数值/路径/所有权验证，再测时。原 v2 工件保持不变。','',
'## 结论与范围','',
'本轮是一轮两查询机制 pilot，不代表10M总体分布。复用10M索引，四方法分别固定原v2 width16和L；同一方法的所有实现保持完全相同的搜索路径。两个预先冻结的heldout查询，四方法实测recall@10均100%。这不等于原4096-query上的95.5%插值点，不能把本轮改善与旧26.97%直接拼接。','',
'实测路径使用真实向量、动态CPU导航和GPU评分，包含每批descriptor上传、同步、评分结果回传、CPU候选维护；查询涉及的页集合预先整理为1056B紧凑record放入GPU作为resident backing fixture，预加载/整理不在查询计时内；没有实测4KiB HBF落地页解析路径。该集合不参与导航决策；任何轨迹外访问会失败。它是缓存驻留、host控制的真实闭环实现，不是设备侧全GPU搜索，也不是HBF硬件端到端。','',
'I/O分离的收益通过已有EventLab/OnlineHbm逐页条件模拟评估；真实HBF缺失，不能提供其硬件wall latency。GPU阶段成本由本轮GPU0温热CUDA Graph测量，不能视作完整查询缓存状态/控制器成本已校准。','',
'## 正确性与公平性','',
'- 13个评分形状逐bit验证warp/CTA相同，并检查FP64参考误差界；不改FP32精度或FMA。CTA128线程协同生成200个乘积，shared中保存，再按原warp累加顺序归约；这是一个保持归约顺序的CTA实现，不是所有CTA实现的最优上界。',
'- 8个真实搜索案例：答案、每轮parents/required/navigation序列、读页和评分节点集合与原scalarFP32轨迹一致；80次计时重复路径hash不变。A-cache仅缓存评分，未提前准入页内节点。',
'- 小图24个事件配置：frames1/4/16 × coupled/split ×四方法；7种删除/提前释放负例均被拒绝。真实查询的32个事件回放逐页独立检查，验证无未完成读取被评分、无覆盖未消费页、无重复评分、无提前导航/跨轮发请求。',
'- coupled：帧持有到score_done；split：HBM写入query cache完成后释放帧。两者最多32个读/帧信用，128个预留就绪描述符；split从issue到score_done持有就绪lease，满则反压。页数据在256MiB read-once query cache内独立持有，未复制出未计费的新数据缓存。',
'- 统一8GiB设备预算、16B/node状态、页对齐的地址映射和每query1MiB控制scratch；128×256B描述符在两者均收费。单query、同一GPU服务队列、tile≤32页。实际GPU池峰值另见GPU_COMPLETE.json，设备上下文与host后备不冒充模拟器HBM占用。',
'- 小图发现旧cache地址未页对齐，多出HBM burst；本轮所有实现统一页对齐，初始失败证据保存在initial_evidence。',
'', '## 实测 GPU 评分阶段','', '|候选数|warp μs|CTA μs|','|---:|---:|---:|']
for n in [1,3,24,96]:
 vals={r['kind']:r['us'] for r in cal['scores'] if r['n']==n};lines.append(f"|{n}|{vals['warp']:.3f}|{vals['cta']:.3f}|")
lines+=['','固定128threads；warm Graph每批重复32次、7次取中位数；不是SM利用率或冷VRAM吞吐。CTA暴露更多block，但shared写/同步和归约带来代价，不能从覆盖更多SM推导更短时间。随机稀疏节点ID地址的补测见sparse_state/calibration.json：两个kernel族的逐形状耗时比中位数均1.00，未发现温热条件下连续地址造成明显偏差；仍不等于真实冷页/cache争用已校准。','','## 实测 resident 闭环 query latency','','下表每格为2查询×5次交替warp/CTA执行的中位数，毫秒；Python host控制和同步占据很大比例，只用于这条实现的端到端对照，不能充当优化GPU搜索系统的最强基线。','','|方法|warp ms|CTA ms|变化|','|---|---:|---:|---:|']
for m in ['A','Ac','B','C']:
 a=next(r for r in actual if r['mode']==m and r['kernel']=='warp');b=next(r for r in actual if r['mode']==m and r['kernel']=='cta');lines.append(f"|{m}|{a['median_ms']:.3f}|{b['median_ms']:.3f}|{(b['median_ms']/a['median_ms']-1)*100:+.2f}%|")
lines+=['','只有2独立查询，重复执行不是新增独立样本；不把小幅wall差异解释成稳健收益。实际请求时间记录的是host发出页需求的时间，resident backing没有物理HBF I/O。逐轮时间见resident_results.json。','','## 条件 HBF query latency','','单位μs，每次只执行一个query；两个查询取均值。sense=2.72μs、core16B/ns，沿用原模拟器配置，未做物理HBF校准。读写/评分按事件依赖执行，未用round×latency。','','|方法|warp coupled|CTA coupled|warp split|CTA split|warp分离变化|','|---|---:|---:|---:|---:|---:|']
for m in ['A','Ac','B','C']:
 a,b,c,d=[get(m,k,s) for k,s in [('warp',0),('cta',0),('warp',1),('cta',1)]];lines.append(f"|{m}|{a['latency_us']:.2f}|{b['latency_us']:.2f}|{c['latency_us']:.2f}|{d['latency_us']:.2f}|{(c['latency_us']/a['latency_us']-1)*100:+.2f}%|")
lines+=['','## 收益来自哪里','','单query、单GPU服务队列下，response = score service + merge service + control service + 暴露的非GPU时间。以下配对只改帧生命周期；导航轮数、评分总数、merge/control工作均不变。','','|方法|query节省 μs|score service节省 μs|暴露非GPU时间节省 μs|评分调用 coupled→split|','|---|---:|---:|---:|---:|']
for m in ['A','Ac','B','C']:
 a=get(m,'warp',0);b=get(m,'warp',1);dt=a['latency_us']-b['latency_us'];ds=a['score_service_us']-b['score_service_us'];lines.append(f"|{m}|{dt:.3f}|{ds:.3f}|{dt-ds:.3f}|{a['score_calls']:.1f} → {b['score_calls']:.1f}|")
lines+=['','分离队列扩大了可供合批的就绪集合，主要可能减少小kernel固定开销。它没有改变图导航依赖轮数，也不能直接宣称消除了同等时长的HBF空等。当前调度器有就绪任务即启动评分；显式合批等待、更强fusion/persistent实现是尚未比较的兼容基线，因此这些百分比不是分离机制相对所有强实现的不可消除收益。']
lines+=['','## 下一轮请求发出时间','','各方法与自己的warp coupled配对；正数表示请求更早，负数表示更晚。不同方法路径不同，不能逐轮强行配对。以下统计所有后续有实际HBF读取的波次。这是相对query开始的累计发出时刻差，各轮提前量不能相加当总收益；request_times.csv保留每轮绝对时刻和相邻读取波次间隔。','','|方法|warp split平均提前 μs|提前范围 μs|初次后继请求 coupled→split μs|peak leases|平均评分批量 coupled→split|','|---|---:|---:|---:|---:|---:|']
for m in ['A','Ac','B','C']:
 a=get(m,'warp',0);b=get(m,'warp',1);lines.append(f"|{m}|{b['mean_next_read_advance_us']:.2f}|{b['min_next_read_advance_us']:.2f} ~ {b['max_next_read_advance_us']:.2f}|{a['next_request_us']:.2f} → {b['next_request_us']:.2f}|{b['peak_leases']}|{a['mean_score_batch']:.1f} → {b['mean_score_batch']:.1f}|")
lines+=['','释放I/O帧不等于允许下一导航轮提前读：仍须当前波次全部评分、候选提交后，才知道下一轮parents。分离只让当前已知需求更连续地进入HBM/就绪队列，不能消除未知邻居的依赖。GPU服务时间、读取在途时间和重叠是区间统计，有重叠不能相加当响应时间；analysis.json保留各项。','','## 证据边界与后续','',
'共享HBM写入与GPU读取的真实带宽争用、HBF DMA的缓存可见性、原生ready队列的执行开销尚未校准。stage成本来自温热复用输入；物理冷页评分可能不同。条件模型不能替代这些验证，也不能把resident host查询的毫秒数与HBF条件模型直接相加。',
'本轮未使用Tensor Core、低精度、未来多跳预取、扩大beam或额外查询并发。没有L1/L2/DRAM硬件计数器，未把kernel busy或CTA数量称为SM利用率。没有测到“理想GPU计算上限”。',
'单query优化优先依据本轮实际反馈：保留有收益的帧生命周期改变；CTA若未获益则不替换warp。下一步要把CPU候选维护/请求控制迁到设备端、减少每tile同步，再重新测完整反馈周期；这一实现变化须重新验证搜索语义，不能直接拿本轮warm阶段成本承诺收益。',
'服务器只用当时无外来计算任务的GPU0，分组前后检查；GPU1未使用。回放起初2个、确认64CPU及充足余量后最多4个nice19 CPU worker。未改变时钟、驱动权限或其他任务。',
'', '常规CTA分层归约补测另见FAST_CTA.md与fast_analysis.json；它保持本pilot的路径/答案，但不要求逐bit评分相同。主表保留原保序CTA，避免静默替换实现。',
'工件：gpu_experiment.py / score.cu；replay.cpp；event_checks.py；resident_results.json；calibration.json；events/*/{ledger.jsonl,PASS.json,command.json}；EVENT_GATE.json、GPU_COMPLETE.json、EVENT_COMPLETE.json。']
extra=['## 分离队列的额外开销盈亏点','','描述符已计入空间预算，但原生队列新增执行成本未实测。下表将节省时间除以读页数，给出平均每页新增、无法重叠的串行开销预算；超过它可能抵消收益，不是已测得队列成本。','','|方法|额外不可重叠开销预算 ns/page|','|---|---:|']
for m in ['A','Ac','B','C']:
 a=get(m,'warp',0);b=get(m,'warp',1);extra.append(f"|{m}|{(a['latency_us']-b['latency_us'])*1000/a['pages']:.2f}|")
extra+=['','## 不能叠加为训练布局额外收益','']
a0=get('Ac','warp',0)['latency_us'];a1=get('Ac','warp',1)['latency_us'];c0=get('C','warp',0)['latency_us'];c1=get('C','warp',1)['latency_us']
extra.append(f'在本两查询pilot内，C相对A-cache的平均响应降幅：coupled为{(1-c0/a0)*100:.2f}%，split为{(1-c1/a1)*100:.2f}%。分离是四方法共享的执行优化，不是训练布局再额外提升约18%；也不能与旧8-query/95.5%插值结果的26.97%直接相加。')
extra.append('');idx=lines.index('## 证据边界与后续');lines[idx:idx]=extra
lines[3:3]=['','主要结果：保序CTA未胜过warp；分离I/O信用与就绪buffer在当前条件模型下降低17.28%–18.26% query latency。收益主要来自合批减少评分调用，图导航轮数没有减少；非GPU暴露时间反而略增。尚未测得物理HBF端到端加速。','']
(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(rows,indent=2))
