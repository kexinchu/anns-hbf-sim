"""Finite DEEP attribution audit. Validate, freeze unchanged maps, then existing test."""
import socket,os
assert socket.gethostname().startswith('cloudsys01')
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,hashlib,subprocess,sys,time
import numpy as np
root=Path(__file__).resolve().parent;os.chdir(root);out=root/'deep_base_pca_control';assert (out/'manifest.json').exists()
maps={'base_local_pca':out/'base_local_pca.npy',**{n:root/'metric_frozen'/f'{n}.npy' for n in ['ivf_recursive_geometry','local_eig_geometry','query_metric']}}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
frozen=dict(source_sha256=digest(root/'baseline/base_pca_deep.py'),evaluator_sha256=digest(Path(__file__)),layout_hashes={n:digest(p) for n,p in maps.items()},capacity=10,record_bytes=384,bank_policy='unchanged striped page%256',scope='Fixed base-only per-cell96D PCA; deterministic float64 partition matches query-layout construction, not original float32 argpartition geometry bitwise; no parameters selected or changed',test_read=False)
results={}
for split in ['validation','test']:
 for variant in ['pq12','pq24']:
  trace=root/'data'/f'{split}{"_pq24" if variant=="pq24" else ""}_trace.npz'
  with np.load(trace) as z:assert z['ids'].shape==(1024,512 if variant=='pq12' else 64)
  for name,path in maps.items():
   target=out/f'{split}_{variant}_{name}.json';assert not target.exists()
   subprocess.run([sys.executable,'baseline/evaluate_batches.py','--candidates',str(trace),'--layout',str(path),'--batch','1','--output',str(target)],check=True)
   results[f'{split}_{variant}_{name}']=json.loads(target.read_text())
 if split=='validation':
  assert {n:digest(p) for n,p in maps.items()}==frozen['layout_hashes'];frozen['validation_sha256']={k:digest(out/f'{k}.json') for k in results};frozen['frozen_at']=time.time();frozen['no_test_reselection']=True
  (out/'frozen_selection.json').write_text(json.dumps(frozen,indent=2));print('FROZEN',json.dumps(frozen),flush=True)
summary=dict(scope='Existing independent queries, frozen PCA attribution control, primary full4096 output/tR2.72 only; no bank training or query access for PCA; HBF model not E2E',frozen=frozen,results={})
for split in ['validation','test']:
 for variant in ['pq12','pq24']:
  key=f'{split}_{variant}';a=results[f'{key}_base_local_pca'];v=np.array([r['service_us'] for r in a['rows']]);item=dict(candidate_sha256=a['candidate_sha256'],means={n:results[f'{key}_{n}']['means'] for n in maps},base_pca_population_p95_p99=np.quantile(v,[.95,.99]).tolist(),comparisons={})
  for name in maps:
   if name=='base_local_pca':continue
   b=results[f'{key}_{name}'];assert a['candidate_sha256']==b['candidate_sha256'];d=np.array([r['service_us'] for r in b['rows']])-v;rng=np.random.default_rng(20261118);bs=np.array([d[rng.integers(len(d),size=len(d))].mean() for _ in range(5000)])
   item['comparisons'][name]=dict(base_pca_saving_us=float(d.mean()),paired_bootstrap95=np.quantile(bs,[.025,.975]).tolist(),base_pca_senses_saved=float(b['means']['senses']-a['means']['senses']))
  summary['results'][key]=item
assert {n:digest(p) for n,p in maps.items()}==frozen['layout_hashes']
assert digest(root/'baseline/base_pca_deep.py')==frozen['source_sha256']
assert digest(Path(__file__))==frozen['evaluator_sha256']
assert {k:digest(out/f'{k}.json') for k in frozen['validation_sha256']}==frozen['validation_sha256']
summary['complete']=True;summary['completed_at']=time.time();summary['terminal_hash_audit_pass']=True
(out/'attribution_summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)
