"""Remote complete-only selector summary; bare winner provisional until raw quality."""
import hashlib,json,socket
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
D=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6/selector_dev_screen_v2')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
c=json.loads((D/'complete.json').read_text());assert c['complete']
assert sha(D/'rows.jsonl')==c['rows_sha256'] and sha(D/'native_rows.json')==c['native_rows_sha256']
assert sha(D/'feature_rows.json')==c['feature_rows_sha256']
exact=[json.loads(x) for x in (D/'rows.jsonl').read_text().splitlines()]
native=json.loads((D/'native_rows.json').read_text())['rows']
features=json.loads((D/'feature_rows.json').read_text())['rows'];qids=c['query_ids']
assert len(exact)==576 and len(native)==288 and len(features)==96 and len(qids)==8
result={}
for name,rows in [('exact',exact),('native',native)]:
 summary={}
 for method in sorted({x['method'] for x in rows}):
  out={};aggregate=[]
  for r in sorted({x['r'] for x in rows if x['method']==method}):
   group=[[x for x in rows if x['qid']==q and x['method']==method and x['r']==r] for q in qids]
   assert all(len(g)==3 and {x['repeat'] for x in g}=={0,1,2} for g in group)
   wall=[float(np.median([x['wall_ms'] for x in g]))*1000 for g in group]
   sel=[float(np.median([x['selection_ms'] for x in g]))*1000 for g in group]
   if r!=10:aggregate.extend(wall)
   out[str(r)]=dict(mean_query_median_wall_us=float(np.mean(wall)),mean_query_median_selection_us=float(np.mean(sel)))
  summary[method]=dict(widths=out,mean_24_query_width_median_wall_us=float(np.mean(aggregate)))
 winner=min(summary,key=lambda method:(summary[method]['mean_24_query_width_median_wall_us'],method))
 result[name]=dict(summary=summary,timing_winner=winner)
fsummary={}
for method in sorted({x['method'] for x in features}):
 groups=[[x for x in features if x['qid']==q and x['method']==method] for q in qids]
 assert all(len(g)==3 for g in groups)
 fsummary[method]=dict(mean_query_median_wall_us=float(np.mean([np.median([x['wall_ms'] for x in g])*1000 for g in groups])),
  mean_query_median_cuda_us=float(np.mean([np.median([x['cuda_ms'] for x in g])*1000 for g in groups])))
result['features']=dict(summary=fsummary,timing_winner=min(fsummary,key=lambda m:(fsummary[m]['mean_query_median_wall_us'],m)))
stability={}
for method in sorted({x['method'] for x in native}):
 groups=[[x for x in native if x['qid']==q and x['method']==method and x['r']==r] for q in qids for r in (20000,50000,100000)]
 stability[method]=dict(groups=24,stable_wall_sets=sum(len({x['positions_sha256'] for x in g})==1 for g in groups),
  stable_wall_and_event_sets=sum(len({h for x in g for h in (x['positions_sha256'],x['event_positions_sha256'])})==1 for g in groups))
result.update(complete=True,producer_complete_sha256=sha(D/'complete.json'),source_sha256=sha(Path(__file__)),
 native_set_stability=stability,ledgers=c['ledgers'],scope='Development8 only, perquery3pass medians; bare timing winner NOT quality-qualified; no fresh query/E2E/global strongest claim.')
out=D/'summary.json';assert not out.exists();out.write_text(json.dumps(result,indent=2));print(out.read_text())
