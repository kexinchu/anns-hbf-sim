import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;O=D/'confirmation_load';T=D/'load_report'
plan=json.loads((O/'frozen_test_plan.json').read_text());jobs=plan['jobs'];out=[]
groups={}
for j in jobs:
 a=j['args']
 if a.get('closed_loop'):continue
 groups.setdefault((a['layout'],a['gpu_mode'],a['rate']),{}).setdefault(a['seed'],{})['ordinary' if a['spec']['method']=='ordinary' else 'candidate']=j['name']
for key,seeds in groups.items():
 pairs=[];valid=True
 for seed,fam in seeds.items():
  paths=[O/(fam[k]+'.json') for k in ['ordinary','candidate']]
  if not all(p.exists() for p in paths):valid=False;break
  rs=[json.loads(p.read_text()) for p in paths]
  qq=[sorted([q for q in r['result']['requests'] if q['phase']=='measure'],key=lambda q:q['request_id']) for r in rs]
  assert [(q['request_id'],q['query_id'],q['arrival_us']) for q in qq[0]]==[(q['request_id'],q['query_id'],q['arrival_us']) for q in qq[1]]
  values=[np.array([q['response_us'] for q in qs]) for qs in qq]
  pairs.append((seed,values,rs))
 if not valid:continue
 rec=dict(zip(['layout','gpu_mode','rate'],key));rec['seeds']=[]
 for seed,vals,rs in pairs:
  rec['seeds'].append(dict(seed=seed,p99_gain_percent=100*(1-np.quantile(vals[1],.99)/np.quantile(vals[0],.99)),mean_gain_percent=100*(1-vals[1].mean()/vals[0].mean()),qps_gain_percent=100*(rs[1]['metrics']['completed_qps']/rs[0]['metrics']['completed_qps']-1),states=[r['metrics']['stability_classification'] for r in rs]))
 stable=all(r['metrics']['stability_classification']=='no_overload_evidence_in_finite_window' for _,_,rs in pairs for r in rs)
 if stable:
  rng=np.random.default_rng(20261121);samples=[]
  for _ in range(1000):
   means=[];tails=[]
   for _,vals,_ in pairs:
    n=len(vals[0]);blocks=[np.arange(i,min(i+64,n)) for i in range(0,n,64)]
    idx=np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])[:n]
    means.append([v[idx].mean() for v in vals]);tails.append([np.quantile(v[idx],.99) for v in vals])
   means=np.mean(means,axis=0);tails=np.mean(tails,axis=0)
   samples.append([100*(1-means[1]/means[0]),100*(1-tails[1]/tails[0])])
  ci=np.quantile(samples,[.025,.975],axis=0)
  rec['paired_block_ci95_percent']={'mean_gain':ci[:,0].tolist(),'p99_gain':ci[:,1].tolist()}
  rec['ci_scope']='paired arrival-order blocks64 independently sampled within each seed; mean of two seed metrics; conditional on finite empirical query mix and timing model'
 else:rec['ci_scope']='overloaded or ambiguous; descriptive seed tails only, no stationary CI'
 out.append(rec)
T.mkdir(exist_ok=True);(T/'paired_comparison.json').write_text(json.dumps(out,indent=2))
print('paired groups',len(out))
