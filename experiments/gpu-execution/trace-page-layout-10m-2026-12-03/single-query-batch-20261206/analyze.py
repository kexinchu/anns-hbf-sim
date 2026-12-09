from pathlib import Path
import json,statistics as st,csv,hashlib
import numpy as np
from trace_io import read_trace
P=Path(__file__).resolve().parent;V=Path('/dev/shm/trace-page-layout-latency-v2-20261204');OLD=Path('/dev/shm/single-query-opt-kec-20261206')
selected=json.loads((P/'SELECTED.json').read_text());complete=json.loads((P/'COMPLETE.json').read_text());assert complete['pass_']
get=lambda m,q,s,g:json.loads((P/'events'/f'test_{m}_q{q}_s{s}_g{g}'/'PASS.json').read_text())
def blocked_intervals(m,q,sp,g):
 t=read_trace(V/'data/test'/f'{m}_w16'/f'{q:04}.bin');held=credits=remaining=leases=0;last=0;frameblocked=creditblocked=leaseblocked=0
 for line in (P/'events'/f'test_{m}_q{q}_s{sp}_g{g}'/'ledger.jsonl').open():
  e=json.loads(line);dt=e['t']-last;last=e['t']
  if remaining>0:
   if held==32:frameblocked+=dt
   if credits==32:creditblocked+=dt
   if leases==128:leaseblocked+=dt
  ev=e['event']
  if ev=='control_done':assert remaining==0;remaining=len(t['waves'][e['epoch']]['fresh'])
  elif ev=='reserve_start':remaining-=1;held+=1;credits+=1;leases+=1
  elif ev=='read_done':credits-=1
  elif ev=='frame_release':held-=1
  elif ev=='lease_release':leases-=1
  assert 0<=held<=32 and 0<=credits<=32 and remaining>=0 and 0<=leases<=128
 assert remaining==held==credits==leases==0
 return dict(frame_block_us=frameblocked/1e6,credit_block_us=creditblocked/1e6,lease_block_us=leaseblocked/1e6)
cal=[]
for m in selected:
 for s in [0,1]:
  for g in [1,8,16,32]:
   r=json.loads((P/'events'/f'cal_{m}_q0_s{s}_g{g}'/'PASS.json').read_text());cal.append(dict(method=m,split=s,goal=g,latency_us=r['query']['response_ps']/1e6,calls=len(r['check']['dispatch'])))
rows=[];pairs=[];request_rows=[];verified=[];gt=np.load(V/'data/gt_test8.npy')
for m in selected:
 for s in [0,1]:
  for g in sorted(set(selected[m].values())):
   cases=[get(m,q,s,g) for q in range(2)];row=dict(method=m,split=s,goal=g,selected=g==selected[m][str(s)],latency_us=st.mean(c['query']['response_ps']/1e6 for c in cases),per_query_latency_us=[c['query']['response_ps']/1e6 for c in cases],calls=st.mean(len(c['check']['dispatch']) for c in cases),pages=st.mean(c['query']['pages'] for c in cases),scores=st.mean(c['query']['scores'] for c in cases),peak_leases=max(c['summary']['peak_ready_leases'] for c in cases),budget=cases[0]['summary']['reserved_HBM_bytes'])
   for k in ['score_service_ps','merge_service_ps','control_service_ps','producer_service_ps','reserve_service_ps','publish_service_ps','dispatch_service_ps','GPU_busy_union_ps','HBF_outstanding_union_ps','overlap_ps']:row[k.replace('_ps','_us')]=st.mean(c['summary'][k]/1e6 for c in cases)
   bi=[blocked_intervals(m,q,s,g) for q in range(2)]
   for k in bi[0]:row[k]=st.mean(x[k] for x in bi)
   row['non_score_us']=row['latency_us']-row['score_service_us'];rows.append(row)
   for q,c in enumerate(cases):
    t=read_trace(V/'data/test'/f'{m}_w16'/f'{q:04}.bin');old=json.loads((OLD/'events'/f'{m}_q{q}_warp_split0'/'PASS.json').read_text());assert c['query']['pages']==old['query']['pages']==t['stats'][0] and c['query']['scores']==old['query']['scores']==t['stats'][2]
    assert c['summary']['peak_frames']<=32 and c['summary']['peak_read_credits']<=32 and c['summary']['peak_ready_leases']<=128
    assert c['summary']['reserved_HBM_bytes']==old['summary']['reserved_HBM_bytes'] and c['query']['cache_bytes']<=256<<20
    recall=len(set(map(int,t['answers']))&set(map(int,gt[q,:10])))/10;assert recall==1
    verified.append(dict(method=m,query=q,split=s,goal=g,recall=recall,pages=c['query']['pages'],scores=c['query']['scores'],epochs=len(t['waves'])))
 for kind,g0,g1 in [('selected',selected[m]['0'],selected[m]['1'])]+[(f'same_goal_{g}',g,g) for g in sorted(set(selected[m].values()))]:
  a=next(r for r in rows if (r['method'],r['split'],r['goal'])==(m,0,g0));b=next(r for r in rows if (r['method'],r['split'],r['goal'])==(m,1,g1));adv=[];local=[];first=[]
  for q in range(2):
   ca,cb=get(m,q,0,g0),get(m,q,1,g1);assert set(ca['first_request_ps'])==set(cb['first_request_ps']);prev_a=prev_b=None
   for ep in sorted(ca['first_request_ps'],key=int):
    ta,tb=ca['first_request_ps'][ep],cb['first_request_ps'][ep];advance=(ta-tb)/1e6;da=(ta-ca['epoch_known_ps'][ep])/1e6;db=(tb-cb['epoch_known_ps'][ep])/1e6
    if int(ep)>0:adv.append(advance);local.append(da-db)
    if int(ep)==1:first.append([ta/1e6,tb/1e6])
    request_rows.append([m,q,kind,g0,g1,ep,ta/1e6,tb/1e6,advance,da,db,'' if prev_a is None else (ta-prev_a)/1e6,'' if prev_b is None else (tb-prev_b)/1e6]);prev_a,prev_b=ta,tb
  pairs.append(dict(method=m,kind=kind,coupled_goal=g0,split_goal=g1,coupled_us=a['latency_us'],split_us=b['latency_us'],reduction_pct=100*(1-b['latency_us']/a['latency_us']),saving_us=a['latency_us']-b['latency_us'],score_saving_us=a['score_service_us']-b['score_service_us'],non_score_saving_us=a['non_score_us']-b['non_score_us'],producer_service_change_us=b['producer_service_us']-a['producer_service_us'],calls=[a['calls'],b['calls']],advance_mean_us=st.mean(adv),advance_min_us=min(adv),advance_max_us=max(adv),epoch_local_advance_mean_us=st.mean(local),first_successor_us=[st.mean(x[i] for x in first) for i in [0,1]]))
assert len({r['budget'] for r in rows})==1
(P/'analysis.json').write_text(json.dumps(dict(rows=rows,pairs=pairs,calibration=cal,verified=verified),indent=2))
with (P/'request_times.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['method','query','comparison','coupled_goal','split_goal','epoch','coupled_issue_us','split_issue_us','cumulative_advance_us','coupled_since_epoch_known_us','split_since_epoch_known_us','coupled_interval_us','split_interval_us']);w.writerows(request_rows)
(P/'FINAL_CHECKS.json').write_text(json.dumps(dict(pass_=True,test_cases=len(verified),recall=1,budget=rows[0]['budget'],frozen_pages_scores=True,calibration_cases=len(cal)),indent=2))
print(json.dumps([r for r in pairs if r['kind']=='selected'],indent=2))
