"""Remote-only verification and publication of the completed experiment."""
import socket,json,hashlib
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;D=P/'integrated_strong'
m=json.loads((D/'manifest.json').read_text());assert m['complete'] and len(m['rows'])==508
rows=[json.loads((D/x).read_text()) for x in m['rows']]
ref=np.load(P/'reference_keys.npy');gt=np.load(P/'groundtruth.npy')
recall=float(np.mean([len(set((x&np.uint64(0xffffffff)).tolist())&set(y.tolist()))/10 for x,y in zip(ref,gt)]))
checks=0;max_memory=0
for rep in (0,1):
 for B in (64,128,256,512,1024,2048,4096):
  for mode in ('query','page'):
   rr=sorted([x for x in rows if (x['rep'],x['B'],x['mode'])==(rep,B,mode)],key=lambda x:x['start'])
   assert [x['start'] for x in rr]==list(range(0,4096,B))
   for r in rr:
    assert r['raw_budget_bytes']==8*1024**3
    for u in r['units']:
     assert sum(c['cold_pages'] for c in u['chunks'])==u['cold_pages']
     for c in u['chunks']:
      assert c['pages']*4096+min(c['fragments'],1024**2)*132<=512*1024**2
    max_memory=max(max_memory,r['sampled_device_bytes'],*[g['sampled_gpu_bytes'] for g in r['producer']['groups']])
    assert sorted(q for g in r['producer']['groups'] for q in g['qids'])==list(range(r['start'],r['start']+B))
    for variant in ('separate','fused'):
     f=P/f"answer_strong_r{rep}_{mode}_{variant}_B{B}_{r['start']}.npy"
     assert np.array_equal(np.load(f),ref[r['start']:r['start']+B]);checks+=B
assert max_memory<32*1024**3
protocol=json.loads((D/'protocol.json').read_text())
for name,sha in protocol['source_sha256'].items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==sha,name
audit=dict(complete=True,batch_records=len(rows),unique_queries=4096,answer_query_checks=checks,recall_at_10=recall,raw_bytes=8*1024**3,max_sampled_device_bytes=max_memory,scope='Exact top10 uint64 distance+ID equality checked independently from saved outputs for both variants and both repetitions. Candidate sets and cache directory/pin invariants were asserted during execution. Memory maximum is sampled, not allocation-traced.')
(D/'verification.json').write_text(json.dumps(audit,indent=2))
analysis=json.loads((D/'analysis.json').read_text());s=analysis['summary']
bs=[64,128,256,512,1024,2048,4096]
fig,ax=plt.subplots(1,3,figsize=(17,4.6),constrained_layout=True)
for mode,marker in [('query','o'),('page','s')]:
 rr=[next(x for x in s if x['B']==B and x['mode']==mode) for B in bs]
 ax[0].plot(bs,[x['cold_pages']/1e6 for x in rr],marker=marker,label=mode)
 ax[1].plot(bs,[x['gpu_side_ms'] for x in rr],marker=marker,label=mode+' GPU-side spans (measured)')
 ax[1].plot(bs,[x['hbf_3TB_ms'] for x in rr],marker=marker,ls='--',label=mode+' HBF link (modeled)')
 ax[2].plot(bs,[x['model_producer_overlap_ms'] for x in rr],marker=marker,label=mode+' overlap model')
 ax[2].plot(bs,[x['model_producer_overlap_zero_io_ms'] for x in rr],marker=marker,ls='--',label=mode+' zero-I/O model')
for a in ax:a.set_xscale('log',base=2);a.set_xticks(bs,labels=bs,rotation=45);a.set_xlabel('Batch size');a.grid(alpha=.25);a.legend(fontsize=7)
ax[0].set_ylabel('New cold pages / batch (million)');ax[1].set_ylabel('Milliseconds / batch');ax[2].set_ylabel('Modeled endpoint milliseconds / batch')
fig.suptitle('A6000 / BIGANN1B / 4096 queries / 8 GiB raw budget / fixed recall')
fig.savefig(D/'bottleneck.png',dpi=160)
lines=['# A6000 完整 4096 查询实验：实测与 HBF 模型','',f'完成 508 个 batch 记录；两轮顺序相反的复测。保存输出独立核验 {checks:,} query-results（包含重复与两种核变体），唯一查询数 4096。Recall@10 = {recall:.9f}。','',
'固定 BIGANN1B、MIQ 2×1024、nprobe=317、PQ8×8、R=20000。原始 uint8 向量 128 GB，远大于 GPU；GPU 原向量区域固定为 7 GiB 页缓存＋两块 512 MiB staging。全量 8 GB PQ code 常驻。32 GiB 总预算另行约束索引、元数据和工作区。', '',
f'最大采样设备占用 {max_memory/1024**3:.3f} GiB；不是分配事件级峰值证明。两种模式都使用同候选集合与相同精确 top10。query 模式为 GPU 去重＋受保护 FIFO；page 模式为整 batch 页聚合＋LRU。因此这是两种系统组合的比较，不是仅改变分组方式的单因素消融。','',
'基线：原索引语义下的 cuVS float select + 边界并列修正、共享 LUT ADC、官方 RAFT/cuVS 分块精确 top-k。选择器及 ADC 配置先校准再冻结。ADC 及分页 gather 是适配实现；本结果不等同于证明完整原生 cuVS IVF-PQ 已达到最优。','',
'## 实测阶段（每个 batch 的均值，毫秒）','',
'|B|模式|CPU路由|候选GPU跨度|LUT|ADC|R选择|并列修正/输出|页分组|gather|独立距离|融合gather+距离|最终top-k|',
'|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for x in s:lines.append('|'+str(x['B'])+'|'+x['mode']+'|'+'|'.join(f'{x[k]:.3f}' for k in ['route_ms','producer_gpu_ms','lut_ms','adc_ms','selection_R_ms','tie_and_output_ms','group_ms','gather_ms','distance_ms','fused_ms','topk_ms'])+'|')
lines+=['','gather＋独立距离与融合版本是替代路径，不应相加。候选GPU跨度等于 LUT、ADC、R选择与修正/输出之和；CUDA event 包含启动间隙，不能解释为纯算术忙碌。分组另有 host wall、admission、key-pack、pin release，均记录在 CSV 并进入模型。','',
'## 冷页与端到端模型（每 batch）','',
'|B|模式|新增冷页|3 TB/s链路毫秒|无重叠模型ms|两缓冲屏障模型ms|候选重叠模型ms|移除I/O收益%|',
'|---:|:---|---:|---:|---:|---:|---:|---:|']
for x in s:lines.append(f"|{x['B']}|{x['mode']}|{x['cold_pages']:.0f}|{x['hbf_3TB_ms']:.3f}|{x['model_serial_ms']:.3f}|{x['model_two_slot_ms']:.3f}|{x['model_producer_overlap_ms']:.3f}|{x['model_producer_overlap_io_gain_pct']:.3f}|")
lines+=['','计数是 GPU 实际执行缓存目录/去重/替换得到的新增冷页，含跨页记录；不是候选数×向量字节，也不是设备 sense 次数。每种 B 从同一预热状态开始，4096 条查询按固定顺序消费，batch 间保留缓存；表中是两轮所有 batch 平均。','',
'模型读取时间 = 新增冷页×4096 / (3×10^12) 秒。候选重叠模型按实测 producer group 顺序释放候选，页单元只有在所有相关查询就绪后才能分组；GPU侧任务串行，HBF链路串行且最多两块在途缓冲，计入填充/排空。跨外层 batch 的额外并行未建模。完整 batch 页聚合天然等待全部候选；query 小块可以提前读。','',
'## 证据边界','']
lines+=['- '+x for x in analysis['scope']]
lines+=['- 页内容由保存的候选原始字节离线重建；只填充实际消费的字节。重建、验证、冷却与启动不算作 HBF 服务时间；replay_wall_ms 保留这些开销，因此也不是 HBF 实测延迟。',
'- 两种核变体及重放插入会改变实际缓存/时钟背景；阶段计时不是在真实 HBF 并发写入下测量。模型假定 HBF 可直接落到分配好的缓存页，没有额外 staging-to-cache 拷贝；未校准 GPU 入站、DRAM 写竞争、bank/sense、控制器效率。3 TB/s 仅为给定理论链路假设。',
'- 模型是所测阶段的合成延迟；未完整捕获页路径中各阶段之间的 Python 控制与临时分配开销，因此不能当作已实现在线 endpoint 的完整 wall-clock 测量。候选准备、路由、页分组 host envelope 则已经计入。',
'- 相同测试查询反复用于正确性校验和阶段测量，校准使用前 128 条；这不是独立测试集上的学习策略泛化结论。', '',
'复现：远程目录 `/home/kec23008/hbf-outofcore-2026-11-20/`；`full_driver_strong.py --repetitions 2`，随后 `analyze_integrated.py`、`report_integrated.py`。协议及 source SHA256 在 `integrated_strong/protocol.json`，全批次清单在 manifest，原始阶段记录与答案保留在服务器。']
q=next(x for x in s if x['B']==4096 and x['mode']=='query');v=next(x for x in s if x['B']==4096 and x['mode']=='page')
lines+=['','## 结果解释','',
f"B=4096 时，整批页聚合相对 query 流式去重少读 {100*(1-v['cold_pages']/q['cold_pages']):.2f}% 冷页。3 TB/s 链路占用从 {q['hbf_3TB_ms']:.3f} ms 降至 {v['hbf_3TB_ms']:.3f} ms，但两缓冲端到端阶段模型仅从 {q['model_producer_overlap_ms']:.3f} ms 变为 {v['model_producer_overlap_ms']:.3f} ms，差约 {100*(1-v['model_producer_overlap_ms']/q['model_producer_overlap_ms']):.3f}%，不足以作为稳定延迟收益；两次 page 模型结果分别落在 {v['model_two_slot_min_ms']:.3f}–{v['model_two_slot_max_ms']:.3f} ms。",'',
f"在所有 B 和两种模式中，进一步把 HBF 读取时间降为零，当前模型最大收益仅 {max(x['model_producer_overlap_io_gain_pct'] for x in s):.3f}%。本实验没有支持‘固定 3 TB/s 时，仅扩大 batch 就使完整 retrieval 在计算和 HBF I/O 之间切换’。候选生成是最大的已测软件阶段，但这不能说明 GPU 的浮点计算单元已饱和。",'',
'B=4096 的候选阶段由 LUT/元数据约 172 ms、ADC 约 218 ms、cuVS R=20000 选择约 152 ms、并列边界处理与输出约 159 ms 构成。下一步若讨论优化，应优先解释这些阶段的访存、选择和启动成本，不能直接把它们归结为距离核 FLOPS 不够。', '',
'有效带宽敏感性分析保存在 bandwidth_sweep.csv。降低有效带宽会重新暴露 I/O，但这是不同硬件服务条件下的模型结果，不是本次实测的瓶颈切换。']
(D/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(audit));print('REPORT COMPLETE')
