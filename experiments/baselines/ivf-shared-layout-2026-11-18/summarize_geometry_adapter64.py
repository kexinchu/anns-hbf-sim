"""Remote complete-only fixed64 development summary. No fitting or new replay."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
from pathlib import Path
import hashlib,json,socket
import numpy as np
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';D=O/'geometry_native1917_v1/adapter'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(p.read_text())
c=load(D/'complete.json');a=load(D/'independent_audit_v1/summary.json')
assert c['complete'] and a['complete'] and a['adapter_complete_sha256']==sha(D/'complete.json')
assert (c['queries'],c['train_queries'],c['eval_queries'])==(1981,1917,64)
for n,h in c['outputs'].items():assert sha(D/n)==h
m=load(O/'training1917_membership_v1/manifest.json');qids=m['uniform64'];assert len(set(qids))==64
rows=[json.loads(x) for x in (D/'queries.jsonl').read_text().splitlines()]
assert [r['qid'] for r in rows]==m['train_query_ids']+qids
assert [r['role'] for r in rows]==['train']*1917+['eval']*64
ev=rows[1917:];assert all(r['rawquality_executed'] for r in ev)
prior=R/'resident8/ordinary_uniform64_audit_custom6_custom8/per_query.json'
old=load(prior)['ordinary_serving_sample64_6_custom_v1']['rows']
assert len(old)==192 and set(r['qid'] for r in old)==set(qids)
for row in ev:
 ref=[r for r in old if r['qid']==row['qid']];assert len(ref)==3 and {r['repeat'] for r in ref}=={0,1,2}
 for r in ref:
  x=row['fixed_original'];quality=row['original_quality']
  assert x['pages']==r['raw_pages']==x['full_output_model']['senses']
  assert abs(x['full_output_model']['service_us']-r['hbf_service_us'])<1e-8
  assert quality['strict_id_recall']==r['strict_recall'] and quality['distance_threshold_recall']==r['distance_recall']
def describe(x):
 x=np.asarray(x,dtype='f8');assert len(x)==64 and np.isfinite(x).all()
 return dict(mean=float(x.mean()),sample_p95=float(np.quantile(x,.95)),sample_p99=float(np.quantile(x,.99)))
def paired(x,y):
 d=np.asarray(x,dtype='f8')-np.asarray(y,dtype='f8');assert len(d)==64
 mean=float(d.mean());half=float(1.96*d.std(ddof=1)/np.sqrt(64))
 return dict(mean_difference=mean,descriptive_normal95_interval=[mean-half,mean+half],query_units=64,negative_favors_first=True)
variants={};values={}
for name in ['fixed_original','fixed_relocated','actual_coorder']:
 values[name]={k:[r[name][k] for r in ev] for k in ['pages','full_output_bytes','sector_output_bytes']}
 for k in ['service_us','senses','max_bank','lb_us']:
  values[name][k]=[r[name]['full_output_model'][k] for r in ev]
 variants[name]={k:describe(v) for k,v in values[name].items()}
comparisons={name:{k:paired(values[name][k],values['fixed_original'][k]) for k in values[name]} for name in ['fixed_relocated','actual_coorder']}
quality={name:{k:describe([r[name][k] for r in ev]) for k in ['strict_id_recall','distance_threshold_recall']} for name in ['original_quality','coorder_quality']}
for name in quality:
 quality[name]['fraction_strict_recall_ge_0_9']=float(np.mean([r[name]['strict_id_recall']>=.9 for r in ev]))
out=dict(complete=True,source_sha256=sha(Path(__file__)),adapter_complete_sha256=sha(D/'complete.json'),independent_audit_sha256=sha(D/'independent_audit_v1/summary.json'),prior64_audit_sha256=sha(prior),membership_sha256=sha(O/'training1917_membership_v1/manifest.json'),fixed_original_prior64_all_pass_parity=True,variants=variants,paired_vs_original=comparisons,quality=quality,tie_changed_queries=sum(r['new_tie_only_changes']>0 for r in ev),top10_ids_unchanged_queries=sum(r['original_quality']['top10_ids_sha256']==r['coorder_quality']['top10_ids_sha256'] for r in ev),scope='All fixed64 development queries retained; query is the statistical unit, not each of its three historical passes. Normal intervals are descriptive, with no established IID assumption or population coverage claim. Virtual geometry and single-query all-ready cold full4096B HBF service only. Prior senses=unique pages in this cold model. Sorted-page/firstappearance invariance applies only to this model, not sector/multiquery/causal execution. No old16 pooling, new confirmation, physical rewrite, GPU timing or E2E claim.')
p=D/'fixed64_summary_v1.json'
with p.open('x') as f:json.dump(out,f,indent=2);f.flush();os.fsync(f.fileno())
print(json.dumps(out,indent=2))
