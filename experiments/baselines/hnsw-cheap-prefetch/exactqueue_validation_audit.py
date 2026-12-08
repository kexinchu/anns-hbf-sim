import socket
assert socket.gethostname().startswith('cloudsys')
from pathlib import Path
import json,hashlib
import numpy as np
R=Path(__file__).resolve().parent
source=(R/'remote_experiment.py').read_text();old="if len(qs):ranked.append((float(qs[0]),0,0))";new="if len(qs):ranked.append((queue_best if method.endswith(('c','t')) else float(qs[0]),0,0))"
assert source.count(old)==1
(R/'exactqueue_remote_experiment.py').write_text(source.replace(old,new))
from exactqueue_remote_experiment import load,load_scores,evaluate
f=json.loads((R/'remote_frozen_selection.json').read_text())['selections']['gorder']['16'];spec={k:v for k,v in f['pq'].items() if k not in ['ledger','cache_plan','validation_us']};assert spec['method']=='pq8t' and spec['mode']=='standalone'
p=json.loads((R/'gpu_cost_profile_optimized_frozen.json').read_text());r=evaluate(load('validation'),'validation','gorder',spec,p,load_scores('validation','pq8t'))
refs=json.loads((R/'twophase_validation_complete.json').read_text())['models'];a=np.array([v['time_us'] for v in r['rows']]);ix=np.random.default_rng(20261117).integers(0,256,(10000,256));paired={}
for name in ['ordinary_frozen','pq_standalone_frozen']:
 b=np.array([v['time_us'] for v in refs[name]['rows']]);d=b-a;paired[name]={'reference_minus_exactqueue_us':float(d.mean()),'paired95_us':np.quantile(d[ix].mean(axis=1),[.025,.975]).tolist(),'wins':int(sum(d>0)),'ties':int(sum(d==0))}
out={'scope':'postfreeze validation-only exact known queue0 compatibility audit; no fresh inputs; only calibrated c/t queue0 ranking changed','result':r,'comparisons':paired,'source_sha256':hashlib.sha256((R/'exactqueue_remote_experiment.py').read_bytes()).hexdigest()}
(R/'exactqueue_validation_result.json').write_text(json.dumps(out,indent=2));print(json.dumps({'summary':r['summary'],'paired':paired},indent=2),flush=True)
lines=['# Exact known queue0 compatibility audit','','Post-freeze validation-only audit on cloudsys01, Gorder16MiB, frozen PQ8t standalone + ready-frontier gate. Only the queue0 ranking value changes from surrogate qs[0] to already available exact queue_scores[0]. All other policy, memory, measured GPU costs and modeled HBF service are unchanged. Main sources and frozen selection are untouched; no fresh inputs were read.','','| Reference minus exactqueue | Mean µs | Paired95% CI µs |','|---|---:|---|']
for name,v in paired.items():lines.append(f"| {name} | {v['reference_minus_exactqueue_us']:.6f} | {v['paired95_us']} |")
lines+=['',f"Exactqueue mean latency: {r['summary']['time_us']:.6f} µs; senses/query: {r['summary']['senses']:.6f}; wrong prefetch/query: {r['summary']['wrong_prefetch']:.6f}.",'','Bootstrap: 10,000 paired validation-query resamples, seed20261117. Positive delta favors exactqueue. Post-selection validation evidence is not a held-out benefit. Graph controller remains equally idealized; latency is GPU-component-informed HBF replay, not measured HBF end-to-end.']
(R/'EXACTQUEUE_VALIDATION_AUDIT.md').write_text('\n'.join(lines)+'\n')
