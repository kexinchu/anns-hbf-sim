import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,csv
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;O=D/'report';rows=list(csv.DictReader((O/'per_seed.csv').open()))
groups={};out=[]
for r in rows:
 if r['closed']=='True':continue
 groups.setdefault((r['layout'],int(float(r['rate'])),r['label']),[]).append(r)
for key,rs in groups.items():
 layout,rate,label=key
 if label not in ['code_all','reclaim_filter','instant_retuned_code','proposal_oracle_code','proposal_oracle_reclaim','future_h2','h2_code_selected_start']:continue
 if len(rs)!=2:continue
 base=groups[(layout,rate,'ordinary')];byseed={r['seed']:r for r in base};pairs=[];rec=dict(layout=layout,rate=rate,label=label,seeds=[])
 for r in sorted(rs,key=lambda x:x['seed']):
  b=byseed[r['seed']];rb=json.loads(Path(b['source_file']).read_text());rt=json.loads(Path(r['source_file']).read_text())
  bs=sorted([q for q in rb['result']['requests'] if q['phase']=='measure'],key=lambda q:q['request_id']);ts=sorted([q for q in rt['result']['requests'] if q['phase']=='measure'],key=lambda q:q['request_id'])
  assert [(q['request_id'],q['query_id'],q['arrival_us']) for q in bs]==[(q['request_id'],q['query_id'],q['arrival_us']) for q in ts]
  x=np.array([q['response_us'] for q in bs]);y=np.array([q['response_us'] for q in ts])
  pairs.append((x,y));rec['seeds'].append(dict(seed=r['seed'],mean_gain_pct=100*(1-y.mean()/x.mean()),p99_gain_pct=100*(1-np.quantile(y,.99)/np.quantile(x,.99)),states=[b['stability_classification'],r['stability_classification']]))
 stable=all(t=='no_overload_evidence_in_finite_window' for x in rec['seeds'] for t in x['states'])
 if stable:
  rng=np.random.default_rng(20261122);samples=[]
  blocks=[np.arange(i,min(i+64,len(pairs[0][0]))) for i in range(0,len(pairs[0][0]),64)]
  for _ in range(600):
   ms=[];ps=[]
   for x,y in pairs:
    ix=np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))])[:len(x)]
    ms.append([x[ix].mean(),y[ix].mean()]);ps.append([np.quantile(x[ix],.99),np.quantile(y[ix],.99)])
   m=np.mean(ms,axis=0);p=np.mean(ps,axis=0);samples.append([100*(1-m[1]/m[0]),100*(1-p[1]/p[0])])
  ci=np.quantile(samples,[.025,.975],axis=0);rec['paired_block_ci95_gain_pct']=dict(mean=ci[:,0].tolist(),p99=ci[:,1].tolist())
 else:rec['ci_note']='At least one baseline/treatment seed ambiguous or overloaded: report finite-stream descriptive tails, not stationary confidence.'
 out.append(rec)
(O/'paired_uncertainty.json').write_text(json.dumps(out,indent=2));print('paired comparisons',len(out))
