from pathlib import Path
import json,collections,statistics
P=Path(__file__).resolve().parent
files=list(P.glob('analysis-b*-r*.json'));data=[json.loads(p.read_text()) for p in files]
gates=[g for d in data for g in d['gates']];queries=[q for d in data for q in d['queries']];inventory=[s for d in data for s in d['inventory']]
report={}
for B in (1,8):
 for mode in (8,10):
  allg=[g for g in gates if g['B']==B and g['mode']==mode];late=[g for g in allg if g['views']];qq=[q for q in queries if q['B']==B and q['mode']==mode];ii=[s for s in inventory if s['B']==B and s['mode']==mode]
  r=dict(queries=len(qq),recall=statistics.mean(q['recall'] for q in qq),gates=len(allg),cold_gates=len(allg)-len(late),late_gates=len(late),release_pages=sum(len(g['release']) for g in late),unique_gate_queries=len({g['query'] for g in late}),deficit_gt64=sum(g['deficit']>64 for g in late),median_deficit=statistics.median([g['deficit'] for g in late]) if late else None,promoted_release_pages=sum(len(set(g['release'])&set(g['promoted'])) for g in late),signal_snapshots=len(ii),nonempty_signals=sum(s['current']>0 for s in ii),cap_full_snapshots=sum(s['free']==0 for s in ii),views={},union={},splits={})
  for pool in ('current_raw','current','f64raw','f64','f128raw','f128','broad'):
   r['union'][pool]=sum(g['union'][pool] for g in late)
  r['union_accepted']=sum(g['union_accepted'] for g in late)
  for view in ('first','first_signal','last'):
   gs=[g for g in late if view in g['views']];vs=[g['views'][view] for g in gs]
   vr=dict(gates_with_view=len(gs),target_pages=sum(len(g['release']) for g in gs),mean_free=statistics.mean(v['free'] for v in vs) if vs else 0,free_zero=sum(v['free']==0 for v in vs),lead_demand_us_median=statistics.median(v['demand_lead_us'] for v in vs) if vs else 0,lead_demand_ge20=sum(v['demand_lead_us']>=20 for v in vs),pools={},ranks={},source_ranks={},filters={})
   for pool in ('current_raw','current','f64raw','f64','f128raw','f128','broad'):
    vr['pools'][pool]=dict(release_hits=sum(v[pool]['release_hits'] for v in vs),mean_size=statistics.mean(v[pool]['size'] for v in vs) if vs else 0)
   for k in ('seen','attempted','active'):vr['filters'][k]=sum(v['filters'][k] for v in vs)
   for name in ('id_asc','parent_rank','support','id_desc'):
    for cap in ('64','free'):
     key=name+'_'+cap;rr=[v['ranks'][key] for v in vs];vr['ranks'][key]=dict(release_hits=sum(z['release_hits'] for z in rr),gates_hit=sum(z['release_hits']>0 for z in rr),blocked_hits=sum(z['blocked_hits'] for z in rr),deficit_covered=sum(z['deficit_covered'] for z in rr))
   for name in ('id_asc','id_desc'):vr['source_ranks'][name]=sum(v['source_ranks'][name] for v in vs)
   r['views'][view]=vr
  for split,lo,hi in (('144_159',144,160),('160_175',160,176)):
   gg=[g for g in late if lo<=g['query']<hi];r['splits'][split]=dict(gates=len(gg),pages=sum(len(g['release']) for g in gg),views={})
   for view in ('first','first_signal','last'):
    vv=[g['views'][view] for g in gg if view in g['views']];r['splits'][split]['views'][view]={k:sum(v['ranks'][k]['release_hits'] for v in vv) for k in ('id_asc_64','parent_rank_64','support_64','id_desc_64','parent_rank_free','id_desc_free')}
  report[f'B{B}_m{mode}']=r
(P/'SUMMARY.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
