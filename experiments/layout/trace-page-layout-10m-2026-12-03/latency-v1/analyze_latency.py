import json,csv,sys
import numpy as np
from trace_io import P
out=P/'analysis';out.mkdir(exist_ok=True)
complete=(P/'runs/COMPLETE.json').exists()
assert complete or '--interim' in sys.argv
if complete:assert json.loads((P/'runs/COMPLETE.json').read_text())['pass_']
quality={r['tag']:r for r in json.loads((P/'data/results.json').read_text())['selected_test']+json.loads((P/'data/curves.json').read_text())}
qids=np.load(P/'data/sample_qids.npy')[:8];gt=np.load(P.parent/'followup/gt.npz')['ids'][4096:]
rows=[];raw={};pending=[]
for folder in sorted((P/'runs').iterdir()):
 if not folder.is_dir():continue
 if not (folder/'PASS.json').exists():pending.append(folder.name);continue
 assert json.loads((folder/'PASS.json').read_text())['pass_']
 tag,b,o,s=folder.name.rsplit('_',3);b=int(b[1:]);ov=int(o[1:]);scale=int(s[1:]);lines=[json.loads(x) for x in (folder/'result.jsonl').read_text().splitlines()];summary=lines[-1];qs=lines[:-1];assert len(qs)==b
 responses=np.array([q['response_ps'] for q in qs])/1e6
 a=np.load(P/'data'/f'test_{tag}.npz')['answers'];rr=[len(set(map(int,a[i]))&set(map(int,gt[i,:10])))/10 for i in qids[:b]]
 row=dict(case=folder.name,tag=tag,L=quality[tag]['L'],recall_4096=quality[tag]['recall'],recall_latency_cohort=float(np.mean(rr)),n=b,overlap=ov,gpu_scale=scale,mean_response_us=float(responses.mean()),makespan_us=summary['makespan_ps']/1e6,pages=float(np.mean([q['pages'] for q in qs])),scores=float(np.mean([q['scores'] for q in qs])),**{k:summary[k.removesuffix('_us')+'_ps']/1e6 for k in ['HBF_outstanding_union_us','GPU_busy_union_us','overlap_us','score_service_us','merge_service_us','control_service_us']},peak_frames=summary['peak_frames'],peak_read_credits=summary['peak_read_credits'],reserved_HBM_bytes=summary['reserved_HBM_bytes'],max_cache_bytes=max(q['cache_bytes'] for q in qs),wall_seconds=summary['wall_seconds'])
 row['HBF_only_us']=row['HBF_outstanding_union_us']-row['overlap_us'];row['GPU_only_us']=row['GPU_busy_union_us']-row['overlap_us'];row['neither_us']=row['makespan_us']-row['HBF_outstanding_union_us']-row['GPU_busy_union_us']+row['overlap_us'];assert row['neither_us']>=-1e-6
 score_times=set();score_count=0
 for line in (folder/'ledger.jsonl').open():
  event=json.loads(line)
  if event['event']=='score_start':score_times.add(event['t']);score_count+=event['value']
 assert score_count==sum(q['scores'] for q in qs)
 assert summary['HBM_write_bytes']==sum(q['pages'] for q in qs)*4096
 row['score_kernel_calls']=len(score_times);row['vectors_per_score_call']=score_count/len(score_times)
 rows.append(row);raw[folder.name]=dict(queries=qs,summary=summary)
with (out/'endpoints.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lookup={r['case']:r for r in rows};matched=[]
for b in [1,8]:
 for mode in 'ABC':
  curve=sorted([q for tag,q in quality.items() if tag.startswith(mode+'_w4')],key=lambda q:q['recall']);low=max([q for q in curve if q['recall']<=.955],key=lambda q:q['recall']);hi=min([q for q in curve if q['recall']>=.955],key=lambda q:q['recall']);alpha=(.955-low['recall'])/(hi['recall']-low['recall']);l=lookup[f"{low['tag']}_b{b}_o1_s1"];h=lookup[f"{hi['tag']}_b{b}_o1_s1"]
  r=dict(mode=mode,burst=b,target_recall=.955,lower=low['tag'],upper=hi['tag'],upper_weight=alpha,kind='linear recall-curve interpolation of conditional means, not a directly measured configuration')
  for key in ['mean_response_us','makespan_us','pages','scores','score_service_us','merge_service_us','control_service_us','HBF_outstanding_union_us','GPU_busy_union_us','overlap_us','HBF_only_us','GPU_only_us','neither_us','score_kernel_calls']:r[key]=(1-alpha)*l[key]+alpha*h[key]
  for key in ['pages','rounds','scored']:r['quality4096_'+key]=(1-alpha)*low[key]+alpha*hi[key]
  matched.append(r)
deltas=[]
for b in [1,8]:
 z={r['mode']:r for r in matched if r['burst']==b}
 for a,c in [('A','B'),('B','C'),('A','C')]:
  deltas.append(dict(burst=b,comparison=f'{c}/{a}',**{key:100*(z[c][key]/z[a][key]-1) for key in ['mean_response_us','makespan_us','pages','scores','score_service_us','merge_service_us','quality4096_pages','quality4096_rounds','quality4096_scored']}))
controls=[]
for mode in 'ABC':
 base=lookup[f'{mode}_w4_b1_o1_s1']
 for suffix in ['o0_s1','o1_s4']:
  r=lookup[f'{mode}_w4_b1_{suffix}'];controls.append(dict(mode=mode,control=suffix,response_us=r['mean_response_us'],change_percent=100*(r['mean_response_us']/base['mean_response_us']-1),score_service_us=r['score_service_us'],overlap_us=r['overlap_us']))
report=dict(matrix_complete=complete,pending=pending,conditional_simulation=True,hardware_accepted=False,latency_queries=8,single_query_only=1,quality_queries=4096,completed_cases=len(rows),latency_qids=qids.tolist(),matched=matched,deltas=deltas,controls=controls,endpoints=rows,raw=raw)
(out/'results.json').write_text(json.dumps(report,indent=2))
text=['# Conditional latency pilot: numeric results','', 'All durations below are microseconds. Timing is conditional event simulation, not hardware measurement. Eight-query burst is one burst; single-query rows use only query0. No statistical significance or population P95 claims.','', '| Burst | Mode | Mean response | Burst makespan | Pages/query | Scores/query | GPU score service/burst | GPU merge service/burst |','|---|---|---|---|---|---|---|---|']
for r in matched:text.append(f"| {r['burst']} | {r['mode']} | {r['mean_response_us']:.2f} | {r['makespan_us']:.2f} | {r['pages']:.1f} | {r['scores']:.1f} | {r['score_service_us']:.2f} | {r['merge_service_us']:.2f} |")
text+=['','Above: interpolated at95.5% recall from4096-query evaluation curves; timing sampled on the fixed8-query subset (single-query uses one).','', '```json',json.dumps(deltas,indent=2),'```']
(out/'NUMBERS.md').write_text('\n'.join(text)+'\n');print('\n'.join(text[:14]))
