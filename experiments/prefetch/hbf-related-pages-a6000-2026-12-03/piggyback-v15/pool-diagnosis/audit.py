import json,hashlib,ast
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
p=Path(__file__).resolve().parent;src=p.parent;z=np.load(p/'candidates.npz');X=z['X'];blocks=json.loads((p/'blocks.json').read_text());waves=json.loads((p/'waves.json').read_text());diag=json.loads((src/'trace-diagnosis/query-diagnosis.json').read_text());orig={r['query']:r for r in diag if r['run']=='full-b8-r0' and r['mode']==3}
for q in range(144,176):
 a=[w for w in waves if w['query']==q]
 assert sum(w['K'] for w in a)==orig[q]['proposed']
 assert sum(w['original_next64'] for w in a)==orig[q]['optimistic_next64']
# The weighted-edge feature is a deterministic transform of edge sum in this top1 pool.
assert np.allclose(np.expm1(X[:,5]),64*np.expm1(X[:,0]))
context=[]
for b,w in zip(blocks,waves):
 lo,hi=b['begin'],b['end'];assert len(set(z['page'][lo:hi]))==hi-lo
 assert np.all(z['query'][lo:hi]==b['query']) and z['original'][lo:hi].sum()==b['K']
 assert w['original_next64']==int(z['y'][lo:hi][z['original'][lo:hi]].sum())
 if hi>lo:
  assert np.ptp(X[lo:hi,7])<1e-12
  context.append(dict(query=b['query'],wave=b['wave'],quality=float(X[lo,7]),has_positive=w['pool_next64']>0,after_final_answer=b['wave']>orig[b['query']]['final10_known_wave']))
# Feature builder depends only on explicit arguments, numpy; no score cache or labels.
tree=ast.parse((p/'extract.py').read_text());f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='features')
used={n.id for n in ast.walk(f) if isinstance(n,ast.Name)}
assert not used.intersection({'score','keys','cache','y','y64','best','reference','base_exp','ancestors','results'})
metrics=[]
for split in ('train','test'):
 a=[r for r in context if (r['query']<160)==(split=='train')]
 metrics.append(dict(split=split,waves=len(a),single_known_parent_quality_AUROC=roc_auc_score([r['has_positive'] for r in a],[r['quality'] for r in a]),after_answer_waves=sum(r['after_final_answer'] for r in a),empty_after_answer=sum(r['after_final_answer'] and not r['has_positive'] for r in a),empty_before_or_at_answer=sum(not r['after_final_answer'] and not r['has_positive'] for r in a)))
inputs=[]
for name in ['full-b8-r0.jsonl','full-b8-r0-waves.jsonl','queries.f32','gt.u32','policy.cuh','kernels.cuh','audit_search.py','PROTOCOL.md']:
 f=src/name;inputs.append(dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
prior=json.loads((src/'provenance.json').read_text());priorfiles={Path(r['path']).name:r for r in prior['files']};assert next(r['sha256'] for r in inputs if r['path'].endswith('/PROTOCOL.md'))==priorfiles['PROTOCOL.md']['sha256']
for r in prior['datasets']:
 f=Path(r['path']);assert f.stat().st_size==r['size'] and f.stat().st_mtime_ns==r['mtime_ns']
(p/'AUDIT.json').write_text(json.dumps(dict(original_choices_reconstructed=True,original_proposal_counts_equal=True,prior_optimistic_labels_equal=True,feature_source_excludes_label_access=True,query_split_disjoint=True,weighted_edges_redundant=True,parent_quality_constant_within_wave=True,dataset_size_mtime_unchanged=True,input_files=inputs,context_metrics=metrics),indent=2))
(p/'context-waves.json').write_text(json.dumps(context,indent=2));print(json.dumps(metrics,indent=2))
