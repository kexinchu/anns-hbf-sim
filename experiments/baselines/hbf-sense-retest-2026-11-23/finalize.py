import socket,json,csv,hashlib
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;D=P.parent/'hbf-outofcore-2026-11-20';S=P/'strict';O=P/'results';O.mkdir(exist_ok=True)
manifest=json.loads((P/'integrated/manifest.json').read_text());assert manifest['complete']
rows=[json.loads((P/'integrated'/f).read_text()) for f in manifest['rows']];assert len(rows)==127
ref=np.load(D/'reference_keys.npy');gt=np.load(D/'groundtruth.npy');checks=0;maxmem=0
for B in (64,128,256,512,1024,2048,4096):
 rr=sorted([r for r in rows if r['B']==B],key=lambda r:r['start']);assert [r['start'] for r in rr]==list(range(0,4096,B))
 for r in rr:
  assert r['raw_budget_bytes']==8*1024**3;maxmem=max(maxmem,r['sampled_device_bytes']);assert maxmem<32*1024**3
  for variant in ['fused','separate']:
   ans=np.load(D/f"answer_sense_r0_page_{variant}_B{B}_{r['start']}.npy");assert np.array_equal(ans,ref[r['start']:r['start']+B]);checks+=B
  old=json.loads((P.parent/'hbf-native-audit-2026-11-23/integrated'/f"r0_page_B{B}_{r['start']}.json").read_text())
  assert sum(c['cold_pages'] for u in r['units'] for c in u['chunks'])==sum(c['cold_pages'] for u in old['units'] for c in u['chunks'])
recall=np.mean([len(set((a&np.uint64(0xffffffff)).tolist())&set(b.tolist()))/10 for a,b in zip(ref,gt)])
ss=json.loads((S/'summary.json').read_text())+json.loads((P/'intermediate/summary.json').read_text());opt=json.loads((P/'summary.json').read_text())
services=list(csv.DictReader((S/'io_only_service.csv').open()))+list(csv.DictReader((P/'intermediate/io_only_service.csv').open()));joined=[]
for s in ss:
 if s['sense_us']==0:continue
 rr=[r for r in rows if r['B']==s['B']]
 gpu=np.mean([sum(g['gpu_ms'] for g in r['producer']['groups'])+sum(u['group_ms']+sum(c['admit_ms']+c['fused_ms'] for c in u['chunks']) for u in r['units'])+sum(r['selection']['fused'].values()) for r in rr])
 vals=[float(v['io_only_service_ms']) for v in services if int(v['B'])==s['B'] and int(v['banks'])==s['banks'] and float(v['sense_us'])==s['sense_us']]
 assert len(vals)==4096//s['B'];io=float(np.mean(vals))
 optimistic=next((v for v in opt if all(v[k]==s[k] for k in ['B','banks','sense_us'])),None)
 assert s['modeled_ms']+1e-4>=s['zero_io_ms']
 joined.append(dict(**s,io_only_service_ms=io,gpu_stage_sum_ms=float(gpu),service_ratio_io_to_gpu=io/gpu,io_removal_gain_pct=100*(1-s['zero_io_ms']/s['modeled_ms']),optimistic_order_endpoint_ms=optimistic['modeled_ms'] if optimistic else None,exploratory_midpoint=s['banks'] in (512,2048)))
joined.sort(key=lambda x:(x['banks'],x['sense_us'],x['B']))
with (O/'summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(joined[0]));w.writeheader();w.writerows(joined)
(O/'summary.json').write_text(json.dumps(joined,indent=2))
cf=[];gh=json.loads((P/'gpu_half/summary.json').read_text());ih=json.loads((P/'io_half/summary.json').read_text())
for r in joined:
 if r['banks']!=512 or r['sense_us']!=12:continue
 g=next(x for x in gh if x['B']==r['B']);i=next(x for x in ih if x['B']==r['B']);base=r['modeled_ms']
 assert g['modeled_ms']<=base+1e-5 and i['modeled_ms']<=base+1e-5
 cf.append(dict(B=r['B'],baseline_ms=base,gpu_half_ms=g['modeled_ms'],io_half_ms=i['modeled_ms'],gpu_gain_pct=100*(1-g['modeled_ms']/base),io_gain_pct=100*(1-i['modeled_ms']/base)))
with (O/'counterfactual.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(cf[0]));w.writeheader();w.writerows(cf)
audit=dict(complete=True,fresh_gpu_batches=127,unique_queries=4096,answer_checks=checks,recall_at_10=float(recall),max_sampled_gpu_bytes=maxmem,raw_bytes=8*1024**3,all_cold_page_counts_match_prior_native_run=True,model_directed=json.loads((S/'model_tests.json').read_text()),model_independent=json.loads((S/'independent_model_audit.json').read_text()))
(O/'verification.json').write_text(json.dumps(audit,indent=2))
fig,axes=plt.subplots(2,5,figsize=(23,8),constrained_layout=True)
for ax,(b,t) in zip(axes.flat,[(b,t) for t in (12.,20.) for b in (256,512,1024,2048,4096)]):
 rr=[x for x in joined if x['banks']==b and x['sense_us']==t];xx=[x['B'] for x in rr]
 ax.plot(xx,[x['gpu_stage_sum_ms'] for x in rr],'o-',label='GPU-side stage sum (measured)')
 ax.plot(xx,[x['io_only_service_ms'] for x in rr],'s-',label='HBF service (modeled)')
 ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(xx,labels=xx,rotation=45);ax.set_title(f'{b} banks, sense {t:g} us');ax.set_ylabel('ms / batch');ax.grid(alpha=.25);ax.legend(fontsize=7)
fig.suptitle('Fixed new A6000 kernels / 3 TB/s link / conservative same-bank ordering\nService-cost comparison, not physical HBF measurement or FP32 saturation')
fig.savefig(O/'crossover.png',dpi=150)
focus=[x for x in joined if x['banks']==512 and x['sense_us']==12]
fig2,aa=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True);xx=[x['B'] for x in focus]
aa[0].plot(xx,[x['gpu_stage_sum_ms'] for x in focus],'o-',label='GPU-side stages: measured')
aa[0].plot(xx,[x['io_only_service_ms'] for x in focus],'s-',label='HBF service: modeled')
aa[0].set_yscale('log');aa[0].set_ylabel('Service cost, ms / batch')
aa[1].plot(xx,[x['gpu_gain_pct'] for x in cf],'o-',label='Halve GPU-side service')
aa[1].plot(xx,[x['io_gain_pct'] for x in cf],'s-',label='Double HBF service speed')
aa[1].set_ylabel('Modeled endpoint latency reduction (%)')
for ax in aa:ax.set_xscale('log',base=2);ax.set_xticks(xx,labels=xx,rotation=45);ax.grid(alpha=.25);ax.set_xlabel('Batch size');ax.legend(fontsize=8)
fig2.suptitle('Exploratory scenario: 512 banks, 12 us sense, 3 TB/s link\nNew A6000 measurements + bank-aware model; not physical HBF timing')
fig2.savefig(O/'focus_512_12.png',dpi=160)
lines=['# A6000 重测：显式 sense 与 bank 约束','',
'本轮重新编写回放脚本，并在 cloudsys02 的 A6000 上重新执行完整 4096 查询、B=64/128/256/512/1024/2048/4096。所有实验、统计和绘图均在远程完成。新跑一轮完整查询；既有两轮仅用作一致性参照，不把它们算作本轮 sense 硬件复测。','',
f'固定 BIGANN1B、MIQ 2×1024、nprobe317、PQ8×8、R20000；Recall@10={recall:.9f}。候选生成热阶段为 C++＋官方 cuVS 选择，页分组为 C++/CUB。7 GiB 页缓存＋2×512 MiB staging，原向量总预算8 GiB。{checks} 个保存 query-results 独立比对均通过；127批新增冷页数逐批等于上一版原生对照。','',
'## 预先声明的参数组合与设计','',
'- 初始256/1024/4096 bank × 12/20 μs sense，共六组；另有sense=0链路对照。看到bank并行度显著影响结果后，探索性补齐512/2048两个中间点及两种sense，共四组；这是后续边界定位，不冒充预注册的独立确认。全部十组均报告，未删除不交叉的结果。参数属于敏感性假设，不是恢复了截图原参数或证明这些参数构成某款真实器件。',
'- 总链路3×10^12 B/s、16个独立通道，均分带宽；bank=实际页号 mod bank数，channel=bank mod16。',
'- 主结果采用保守同bank顺序：上一页完整传输完成，才启动下一页sense。每bank两个保留页缓冲；命中跳过sense；被读取的槽在传输完成前不能替换。另保留允许sense与前页传输重叠的乐观版本。',
'- GPU缓存命中不访问HBF。HBF buffer状态在同B的连续batch间保留，各B初始为空；GPU缓存使用原有固定预热状态。每通道credit为2×其bank数，此容量是模型设置，不是实物测量。',
'- 保留整batch候选屏障、实际页分组与分块顺序、两块host staging、填充/排空。重叠只在已就绪页读取与GPU消费之间发生；没有免费跨batch候选预取。',
'- 设计依据：[OCP HBF v0.7 §5.3.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)，包括同bank sense顺序、两个页缓冲及命中行为。12/20μs与bank总数不是由该接口条款给出的器件性能保证。','',
'## 全部参数组合的服务成本比较','',
'GPU列是候选、分组、准入、融合gather/距离、pack和top-k的实测跨度之和，含部分启动间隙，不代表纯SM算术时间。HBF服务列是在同页轨迹、同两块staging下，将GPU消费和控制时间置零后的独立模型服务时间。两者比较表示资源服务成本交叉；完整有限batch延迟另列，不能直接取max。','',
'|bank|sense μs|B|GPU阶段和 ms|HBF服务 ms|完整阶段模型 ms|暴露I/O等待 ms|移除I/O收益%|',
'|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in joined:lines.append(f"|{r['banks']}|{r['sense_us']:g}|{r['B']}|{r['gpu_stage_sum_ms']:.3f}|{r['io_only_service_ms']:.3f}|{r['modeled_ms']:.3f}|{r['exposed_io_ms']:.3f}|{r['io_removal_gain_pct']:.2f}|")
lines+=['','## 交叉判定','']
for b in (256,512,1024,2048,4096):
 for t in (12.,20.):
  rr=[r for r in joined if r['banks']==b and r['sense_us']==t]
  pattern=', '.join(f"B{r['B']}:{'I/O' if r['service_ratio_io_to_gpu']>1 else 'GPU侧'}" for r in rr)
  lines.append(f'- {b} bank / {t:g} μs：{pattern}。')
lines+=['','## 完整阶段模型的资源敏感性：探索性512 bank /12μs','',
'将GPU侧实测阶段跨度减半，保留CPU路由、输入准备和host包络剩余；另一对照将sense减半至6μs、链路翻倍至6TB/s，bank数与预算不变。均为模型干预，不是新硬件实测，也不是FP32算力翻倍实验。比较相同幅度资源服务改善所带来的总延迟收益。','',
'|B|原模型ms|GPU阶段减半ms|HBF服务加速2倍ms|GPU改善收益%|HBF改善收益%|',
'|---:|---:|---:|---:|---:|---:|']
for r in cf:lines.append(f"|{r['B']}|{r['baseline_ms']:.3f}|{r['gpu_half_ms']:.3f}|{r['io_half_ms']:.3f}|{r['gpu_gain_pct']:.2f}|{r['io_gain_pct']:.2f}|")
lines+=['','## 证据限制','',
'GPU核、地址轨迹、GPU缓存冷页、候选一致性和最终答案是实测；bank buffer hit、sense次数、HBF服务和重叠延迟全是模拟。模型没有实测GPU入站、DMA写竞争、控制器协议开销、ECC重试或更小credit限制；不是物理HBF端到端测量，也不是完整OCP合规性认证。部分Python外层临时分配与控制仍未完整计入阶段模型。', '',
'原图脚本不可得；用户授权重新编写脚本。本轮沿用已核验的1B数据、固定召回和新核，不能称为原图recall0.9/16bit/B8192配置的严格复现。', '',
'远程目录 `/home/kec23008/hbf-sense-retest-2026-11-23/`。运行 `prepare_remote.py` → `run_gpu.py`；编译 `bank_model.cpp` 后运行 `replay.py`；运行 `strict_variant.py`，编译 strict/bank_model.cpp，再运行 strict/replay.py 与 strict/service_audit.py；最后运行 finalize.py。原始页轨迹、GPU阶段JSON、答案、模型源码、所有参数及验证记录均保留。']
lines[2:2]=['**结论：在探索性512 bank、12μs sense情景中，服务成本及端到端资源敏感性均在B=1024到2048之间反转。不是所有参数下都会交叉：256 bank始终I/O成本更高，1024及以上始终GPU侧成本更高；512bank/20μs也始终I/O更高。**','',
'B64时两种服务成本仅相差约6%，不能描述为悬殊的I/O主导。B128到1024读取成本较高，B2048到4096GPU侧成本较高。GPU侧跨度含选择、访存和启动，不证明FMA峰值饱和。','',
'因果解释：当前每个B64 batch已有约60万冷页，不能把现象简单归因于请求过少、bank并行度不足。sense主要限制持续供页速度；大batch页聚合与GPU缓存复用压低每query冷页数，GPU工作随query数增长，二者增长率不同形成交叉。','',
'此前“移除I/O最多只收益0.30%”仅是无sense链路模型结果；在本轮512bank/12μs情景中，移除I/O的模型收益约36%到49%（B64约41%），大batch仍有显著I/O等待，不能说I/O已完全被隐藏。','']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(audit));print('\n'.join(lines[-12:-6]))
