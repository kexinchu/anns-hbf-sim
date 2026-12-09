import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,hashlib,time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;R=D.parent;O=D/'load_report'
plan=json.loads((D/'confirmation_load/frozen_test_plan.json').read_text())
assert len(plan['jobs'])==128
assert all((D/'confirmation_load'/(j['name']+'.json')).exists() for j in plan['jobs'])
agg=json.loads((O/'aggregate.json').read_text());diag=json.loads((O/'free_score_diagnostic.json').read_text())
def row(layout,rate,method,mode='dispatch_microbatch_max32',closed=False):
 a=next(x for x in agg if x['layout']==layout and x['rate']==rate and x['method']==method and x['gpu_mode']==mode and x['closed']==closed)
 assert a['seeds']==2
 return a
def pair(layout,rate,mode='dispatch_microbatch_max32'):
 return [row(layout,rate,m,mode) for m in ['ordinary','pq8t']]
lines=['# HNSW 共享负载：PQ parent 预测预取是否还有净收益','','结论：在本次冻结参数、同资源预算的共享资源重放中，未发现当前 PQ 方案相对重新调优普通预取的延迟净收益。两个布局均出现更高的 p95/p99、更早的排队增长，以及约 23% 更低的主实现吞吐平台。不能把此前单查询约 4% 收益外推到并发服务。','','全部实验、原生 GPU 测量、统计和绘图在 cloudsys01 完成。以下是使用实测 GPU primitive 成本的 HBF 共享事件重放，不是 HBF 实机端到端性能。上层导航与 gather/staging/exact 已计入，图与队列控制仍理想化。','','## 主结果','','两种方法均在 validation 上调优后冻结；每点两个相同到达流种子，每种子 527 warmup + 2,108 measured arrivals。p95/p99 包含入口排队且等所有测量请求排空；表中为两个种子结果均值。QPS 是窗口完成吞吐，和名义到达率不同。','','|布局|名义 kQPS|普通完成 kQPS|PQ 完成 kQPS|p95 普通 → PQ (ms)|p99 普通 → PQ (ms)|','|---|---:|---:|---:|---:|---:|']
for layout in ['gorder','porder']:
 for rate in [1000,16000,20000,24000,32000]:
  a,b=pair(layout,rate)
  lines.append(f"|{layout}|{rate/1000:g}|{a['completed_qps']/1000:.2f}|{b['completed_qps']/1000:.2f}|{a['p95_response_us']/1000:.3f} → {b['p95_response_us']/1000:.3f}|{a['p99_response_us']/1000:.3f} → {b['p99_response_us']/1000:.3f}|")
lines+=['','20k 下 PQ 两个种子均出现过载，普通方法未见过载证据。24k 的普通方法处于有限窗口边界（需查看各 seed 的 ambiguous 标签），不能宣称严格稳定；28k 两种方法均过载。因此主实现的测试网格给出 PQ 的未见过载/过载区间为 16k–20k，普通为 20k–28k（24k 边界），均为名义到达率。','','## 吞吐平台与实现敏感性','','|GPU 实现|布局|普通平台 QPS|PQ 平台 QPS|PQ 变化|','|---|---|---:|---:|---:|']
for mode in ['dispatch_microbatch_max32','persistent_serial_lane1']:
 for layout in ['gorder','porder']:
  a=row(layout,1,'ordinary',mode,True);b=row(layout,1,'pq8t',mode,True)
  lines.append(f"|{mode}|{layout}|{a['completed_qps']:.0f}|{b['completed_qps']:.0f}|{100*(b['completed_qps']/a['completed_qps']-1):.1f}%|")
lines+=['','平台来自固定 32-active、始终有请求等待的 closed loop，使用高负载 validation 锚点配置。它只辅助容量判断，不是 open-loop p99，也不是任意并发数下的硬件极限。主实现和 persistent 是不同的已测 kernel/dispatch 路径，绝对值差异不能归因于单一并发因素。','','## 是更多 sense，还是评分争用？','','以 Gorder 为例：','','|名义 kQPS|方案|sense/请求|全局无用预取页/请求|bank sense 忙时|link 忙时|GPU 预测准备+评分忙时占比|平均外来预取在服务 bank 阻塞 us|','|---:|---|---:|---:|---:|---:|---:|---:|']
for rate in [16000,24000]:
 for a in pair('gorder',rate):
  lines.append(f"|{rate/1000:g}|{a['method']}|{a['senses_per_request']:.1f}|{a['unused_spec_per_request']:.1f}|{100*a['bank_sense_util']:.1f}%|{100*a['link_util']:.1f}%|{100*(a['gpu_prep_busy_fraction']+a['gpu_score_busy_fraction']):.1f}%|{a['mean_foreign_spec_inservice_bank_block_us']:.3f}|")
lines+=['','这里 sense/请求和全局无用页按完整排空流统计，忙时按测量窗口统计。其他 query 用到的预取不算全局无用；直接 bank 阻塞是区间并集诊断，不是完整互斥延迟归因。所有实际干扰均在事件调度中发生。']
a,b=pair('gorder',24000)
lines += [f"\n24k 下，普通/PQ 的平均入口等待分别为 {a['mean_admission_wait_us']/1000:.3f}/{b['mean_admission_wait_us']/1000:.3f} ms；平均入场后服务为 {a['mean_service_response_us']/1000:.3f}/{b['mean_service_response_us']/1000:.3f} ms。尾延迟的数量级放大主要发生在吞吐不足后的入口队列。",
'','免费准备与评分的条件消融保留 code 内存、预测目标规则、共享缓存、bank、带宽和错误预取；评分仍按规则选目标，只把执行时间设为零。它会改变完成时机和 ready-gate 状态，因此不是可相加的延迟分解，也不是可部署配置。','','|布局|名义 kQPS|普通 p99 ms|真实 PQ p99 ms|免费预测 PQ p99 ms|免费预测完成 kQPS|','|---|---:|---:|---:|---:|---:|']
for layout in ['gorder','porder']:
 for rate in [16000,24000]:
  a,b=pair(layout,rate);ds=[r for r in diag if r['layout']==layout and r['rate']==rate]
  v=lambda k:float(np.mean([r[k] for r in ds]))
  lines.append(f"|{layout}|{rate/1000:g}|{a['p99_response_us']/1000:.3f}|{b['p99_response_us']/1000:.3f}|{v('p99_response_us')/1000:.3f}|{v('completed_qps')/1000:.2f}|")
lines+=['','移除预测准备/评分成本后，大部分负载退化消失，但没有出现可靠的正向 p99 收益：16k 仅接近普通预取，24k 仍略差。结合 bank/link 利用率，当前最先限制该实现的是共享 GPU 的预测工作与调度，不能将退化简单归因为 sense 总带宽耗尽。较多页面流量仍有真实代价；在其他 GPU/HBF 配比下可能成为首要瓶颈。','','## 决策与限制','','当前方案不应以“约 4% 单查询加速”作为继续推进的系统收益依据。普通浅队列预取在本轮并发下更合适。若继续探索，需要新的可测机制减少预测 GPU 工作或避免预测扰乱精确距离执行；例如取消尚未开始且已失去提前量的评分，但本轮没有实现或验证该机制，不能算作已有收益。','','本结论覆盖本工作负载、固定 32-active 和已测试调优空间；不证明所有 PQ/预测调度策略无效。此前单查询到本轮还增加了共享缓存、上层导航、融合 gather/staging 成本与有限 GPU，因此两轮绝对延迟差不是纯粹的并发消融。527 queries 是本轮调优的保留集，在此前单查询研究中用过，不是全新独立采集查询。每个种子的查询循环反复采样固定经验混合；统计区间不覆盖硬件模型不确定性。','','## 工件','','- METHOD.md：完整资源、调优、调度和指标定义。','- TABLES.md / aggregate.json / per_seed.csv：所有负载、原始 seed 指标与资源统计。','- paired_comparison.json：配对 arrival-order block bootstrap，仅非过载/非 ambiguous 点给区间。','- FREE_SCORE.md / free_score_diagnostic.json：条件消融。','- frozen_selection_refined.json / frozen_test_plan.json：验证选择与预注册测试计划。','- artifact_manifest.json：远程原始结果和源文件校验和。','- dispatch_microbatch_max32.png / persistent_serial_lane1.png：QPS、p95、p99 曲线。']
(O/'FINAL_ANALYSIS.md').write_text('\n'.join(lines))
profile_sha=hashlib.sha256((D/'shared_gpu_final_profile.json').read_bytes()).hexdigest()
engine_sha=hashlib.sha256((R/'concurrent_analysis/shared_simulator.py').read_bytes()).hexdigest()
paths=[]
for job in plan['jobs']:
 p=D/'confirmation_load'/(job['name']+'.json');r=json.loads(p.read_text())
 assert r['gpu_profile_sha256']==profile_sha
 assert r['source_sha256'][str(R/'concurrent_analysis/shared_simulator.py')]==engine_sha
 assert r['result']['host'].startswith('cloudsys')
 assert len(r['result']['requests']) in [1581,2635]
 paths.append(p)
paths+=list((D/'free_score_diagnostic').glob('*.json'))+list(D.glob('*.py'))+list((R/'concurrent_analysis').glob('*.py'))+list(R.glob('*.py'))
paths += [D/'shared_gpu_final_profile.json',D/'upper_work_counts.json',D/'load_tuning/frozen_selection_refined.json',D/'confirmation_load/frozen_test_plan.json',D/'load_tuning/source_manifest.json']
paths += [R/x for x in ['validation_causal.json.gz','confirmation527_causal.json.gz','validation_pq8t_scores.npz','confirmation527_pq8t_scores.npz']]
manifest={'host':socket.gethostname(),'created_epoch':time.time(),'raw_remote_root':str(R),'formal_runs':128,'free_score_runs':8,'files':[]}
for p in sorted(set(paths)):
 if p.exists():manifest['files'].append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size})
(O/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2))
print('FINAL REPORT AND MANIFEST VERIFIED',len(manifest['files']))
