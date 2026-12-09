from pathlib import Path
import json,statistics as st,csv,hashlib
import numpy as np
from trace_io import read_trace
P=Path(__file__).resolve().parent;V=Path('/dev/shm/trace-page-layout-latency-v2-20261204');OLD=Path('/dev/shm/single-query-batch-kec-20261206')
sel=json.loads((P/'SELECTED.json').read_text());assert json.loads((P/'COMPLETE.json').read_text())['pass_']
get=lambda m,q,k,g:json.loads((P/'events'/f'test_{m}_q{q}_{k}_g{g}'/'PASS.json').read_text())
def timing(m,q,k,g):
 es=[json.loads(l) for l in (P/'events'/f'test_{m}_q{q}_{k}_g{g}/ledger.jsonl').open()];ends={};active=[]
 for e in es:
  if e['event']=='score_start' and e['id']:active.append(e['id'])
  if e['event']=='batch_end':
   for rid in active:ends[rid]=e['t']
   active=[]
 slots={};lastslot={};previous={};done={};physical={};lead=[];delay=[];before=[];returned_before=0;poll_empty=0;reserve_batches=set();publish_batches=set()
 for e in es:
  ev=e['event'];rid=e['id'];t=e['t']
  if ev=='reserve_start':reserve_batches.add(t);slots[rid]=e['value'];previous[rid]=lastslot.get(e['value'])
  elif ev=='cta_done' and rid:physical[rid]=t
  elif ev=='observe_done':done[rid]=t;delay.append((t-physical[rid])/1e3)
  elif ev=='frame_release':
   lastslot[slots[rid]]=rid
   if k!='split':lead.append((ends[rid]-t)/1e3);returned_before+=int(t<ends[rid])
  elif ev=='issue' and previous.get(rid):
   prior=previous[rid]
   if prior in ends and t<ends[prior]:before.append((ends[prior]-t)/1e3)
  elif ev=='publish_start':publish_batches.add(t)
  elif ev=='poll_start' and not e['value']:poll_empty+=1
 return dict(observe_delay_mean_ns=st.mean(delay),frame_return_lead_mean_ns=st.mean(lead) if lead else None,returned_before_batch_end=returned_before,reused_issue_before_prior_batch_end=len(before),early_issue_mean_lead_ns=st.mean(before) if before else 0,empty_polls=poll_empty,reserve_batches=len(reserve_batches),publish_batches=len(publish_batches))
rows=[];checks=[];gt=np.load(V/'data/gt_test8.npy')
for m in sel:
 dirs=list((P/'events').glob(f'test_{m}_q0_*/PASS.json'))
 for d in dirs:
  fields=d.parent.name.split('_');k=fields[3];g=int(fields[4][1:]);cs=[get(m,q,k,g) for q in range(2)];ts=[timing(m,q,k,g) for q in range(2)]
  r=dict(method=m,kind=k,goal=g,selected=g==sel[m][k],latency_us=st.mean(c['query']['response_ps']/1e6 for c in cs),per_query_us=[c['query']['response_ps']/1e6 for c in cs],calls=st.mean(len(c['check']['dispatch']) for c in cs),pages=st.mean(c['query']['pages'] for c in cs),scores=st.mean(c['query']['scores'] for c in cs),peak_leases=max(c['summary']['peak_ready_leases'] for c in cs),budget=cs[0]['summary']['reserved_HBM_bytes'])
  for f in ['score_service_ps','merge_service_ps','control_service_ps','producer_service_ps','reserve_service_ps','publish_service_ps','dispatch_service_ps','observe_service_ps','GPU_busy_union_ps','HBF_outstanding_union_ps','overlap_ps']:r[f.replace('_ps','_us')]=st.mean(c['summary'][f]/1e6 for c in cs)
  for f in ts[0]:r[f]=st.mean(t[f] for t in ts) if ts[0][f] is not None else None
  r['non_score_us']=r['latency_us']-r['score_service_us'];r['polls']=st.mean(c['summary']['polls'] for c in cs);rows.append(r)
  for q,c in enumerate(cs):
   t=read_trace(V/'data/test'/f'{m}_w16'/f'{q:04}.bin');old=json.loads((OLD/'events'/f'test_{m}_q{q}_s0_g8/PASS.json').read_text());assert c['query']['pages']==old['query']['pages']==t['stats'][0] and c['query']['scores']==old['query']['scores']==t['stats'][2]
   assert c['summary']['reserved_HBM_bytes']==old['summary']['reserved_HBM_bytes'] and c['summary']['peak_frames']<=32 and c['summary']['peak_read_credits']<=32 and c['summary']['peak_ready_leases']<=128
   recall=len(set(map(int,t['answers']))&set(map(int,gt[q,:10])))/10;assert recall==1
   checks.append(dict(method=m,query=q,kind=k,goal=g,recall=recall,pages=c['query']['pages'],scores=c['query']['scores'],epochs=len(t['waves'])))
cal=[]
for d in (P/'events').glob('cal*/VALIDATED.json'):cal.append(json.loads(d.read_text()))
strong={m:min((x for x in cal if x['method']==m and x['kind'] in ['batch','cta']),key=lambda x:x['latency_ps'])['kind'] for m in sel}
by=lambda m,k,g:next(r for r in rows if (r['method'],r['kind'],r['goal'])==(m,k,g))
pairs=[];reqrows=[]
for m in sel:
 spec=[('cta_vs_batch_selected','batch',sel[m]['batch'],'cta',sel[m]['cta']),('cta_vs_batch_same8','batch',8,'cta',8),('split_vs_cta_selected','cta',sel[m]['cta'],'split',sel[m]['split']),('split_vs_cta_same8','cta',8,'split',8),('split_vs_strongest_coupled',strong[m],sel[m][strong[m]],'split',sel[m]['split'])]
 for label,k0,g0,k1,g1 in spec:
  a,b=by(m,k0,g0),by(m,k1,g1);adv=[];local=[];first=[]
  for q in range(2):
   ca,cb=get(m,q,k0,g0),get(m,q,k1,g1);assert set(ca['first_request_ps'])==set(cb['first_request_ps'])
   for ep in sorted(ca['first_request_ps'],key=int):
    ta,tb=ca['first_request_ps'][ep],cb['first_request_ps'][ep];da=ta-ca['epoch_known_ps'][ep];db=tb-cb['epoch_known_ps'][ep]
    if int(ep)>0:adv.append((ta-tb)/1e6);local.append((da-db)/1e6)
    if int(ep)==1:first.append([ta/1e6,tb/1e6])
    reqrows.append([m,q,label,k0,g0,k1,g1,ep,ta/1e6,tb/1e6,(ta-tb)/1e6,da/1e6,db/1e6])
  pairs.append(dict(method=m,comparison=label,baseline=k0,baseline_goal=g0,candidate=k1,candidate_goal=g1,baseline_us=a['latency_us'],candidate_us=b['latency_us'],reduction_pct=100*(1-b['latency_us']/a['latency_us']),saving_us=a['latency_us']-b['latency_us'],score_saving_us=a['score_service_us']-b['score_service_us'],other_saving_us=a['non_score_us']-b['non_score_us'],mean_request_advance_us=st.mean(adv),request_advance_range_us=[min(adv),max(adv)],epoch_local_advance_us=st.mean(local),first_successor_us=[st.mean(x[i] for x in first) for i in [0,1]]))
assert len({r['budget'] for r in rows})==1
(P/'analysis.json').write_text(json.dumps(dict(rows=rows,pairs=pairs,strongest_coupled=strong,calibration=cal,verified=checks),indent=2))
with (P/'request_times.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['method','query','comparison','baseline','baseline_goal','candidate','candidate_goal','epoch','baseline_issue_us','candidate_issue_us','cumulative_advance_us','baseline_since_known_us','candidate_since_known_us']);w.writerows(reqrows)
(P/'FINAL_CHECKS.json').write_text(json.dumps(dict(pass_=True,test_cases=len(checks),cal_cases=len(cal),recall=1,same_paths_pages_scores=True,reserved_HBM_bytes=rows[0]['budget']),indent=2))
print(json.dumps(pairs,indent=2))
