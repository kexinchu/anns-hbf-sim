"""Independently recompute CPU4096 quality and match measured GPU128 per-query outputs."""
from pathlib import Path
import json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent;gt=np.load(ROOT.parent/'shared/gt-v3/exact_l2_ids.npy')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
prov=json.loads((ROOT/'revisions/cpu-bc-start/PROVENANCE.json').read_text())
assert sha(ROOT/'revisions/cpu-bc-start/engine.py')==prov['engine_sha256']
out=dict(scope='CPU4096 functional quality only; GPU128 equality verified separately; no GPU4096 timing claim',provenance=prov,cpu_cases={},matched_GPU_cases={})
for name in ['B','C','Cw16']:
 p=ROOT/'cpu_checks'/f'{name}-eval4096';s=json.loads((p/'summary.json').read_text());cfg=s['config'];lo,n=cfg['offset'],cfg['count']
 assert n==4096 and s['completed']==4096 and not s['actual_gpu_measurement'] and not s['hbf_measurement']
 ids=np.load(p/'answers.npy');dd=np.load(p/'distances.npy');assert ids.shape==dd.shape==(n,10)
 assert np.all((ids>=0)&(ids<10_004_480)) and np.isfinite(dd).all() and np.all(np.diff(dd,axis=1)>=0)
 assert all(len(set(x))==10 for x in ids)
 rec=np.array([len(set(x)&set(y))/10 for x,y in zip(ids,gt[lo:lo+n])]);assert abs(rec.mean()-s['recall_at_10'])<1e-12
 assert [r['query'] for r in s['metrics']]==list(range(lo,lo+n))
 assert np.array_equal(rec,np.array([r['recall'] for r in s['metrics']]))
 rng=np.random.default_rng(20261124);boot=np.array([rng.choice(rec,n,replace=True).mean() for _ in range(5000)])
 interval=np.quantile(boot,[.025,.975]).tolist();assert np.allclose(interval,s['bootstrap_mean_recall_ci95'],atol=1e-12,rtol=0)
 out['cpu_cases'][name]=dict(queries=n,offset=lo,recall=float(rec.mean()),bootstrap_ci95=interval,answers_sha256=sha(p/'answers.npy'),distances_sha256=sha(p/'distances.npy'),actual_gpu_measurement=False)
 if name not in ['B','C']:continue
 for g in sorted((ROOT/'formal-suite-v5').glob(name+'-rep*')):
  gs=json.loads((g/'summary.json').read_text());gc=gs['config'];a=gc['offset']-lo;b=a+gc['count']
  for param in ('org','beam','width','rerank','local_steps'):assert gc[param]==cfg[param]
  gi=np.load(g/'answers.npy');gd=np.load(g/'distances.npy')
  equal=np.array_equal(gi,ids[a:b]);delta=np.abs(gd.astype(np.float64)-dd[a:b].astype(np.float64))
  assert equal,(g.name,'ID mismatch');assert np.allclose(gd,dd[a:b],rtol=2e-6,atol=2e-6),(g.name,'distance mismatch',delta.max())
  out['matched_GPU_cases'][g.name]=dict(queries=gc['count'],ordered_ID_arrays_exactly_equal=equal,distances_bitwise_equal=np.array_equal(gd,dd[a:b]),maximum_absolute_distance_difference=float(delta.max()),distance_tolerance=dict(rtol=2e-6,atol=2e-6),scope='Actual saved GPU first128 vs corresponding independent CPU4096 slice, per query and ordered rank')
out['pass']=True;(ROOT/'REVIEW_CPU.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
