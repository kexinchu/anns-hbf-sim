"""SOURCE ONLY remote CPU exploratory LOO; explicit root freeze, no model fitting locally."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,hashlib,json,socket,itertools,time
from pathlib import Path
import numpy as np
ARMS=[(d,r) for d in (4,6,8) for r in (20000,50000,100000)]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--freeze',type=Path,required=True);a=ap.parse_args()
 assert socket.gethostname()=='kexin-server';F=json.loads(a.freeze.read_text());fh=sha(a.freeze)
 assert F['authorized_loo'] is True
 for p,h in F['bindings'].items():assert sha(p)==h
 assert sha(__file__)==F['source_sha256']
 audit=json.loads(Path(F['audit']).read_text());assert audit['complete']
 times=[json.loads(x) for x in Path(F['producer_rows']).read_text().splitlines()]
 rows=audit['rows'];qids=sorted({r['qid'] for r in rows});assert len(qids)==64
 quality=np.empty((64,9));cost=np.empty_like(quality);counts=[]
 for i,q in enumerate(qids):
  qr=[r for r in rows if r['qid']==q];assert len(qr)==9 and len({r['N'] for r in qr})==1;counts.append(qr[0]['N'])
  for j,(d,k) in enumerate(ARMS):
   z=[r for r in qr if (r['depth'],r['R'])==(d,k)];assert len(z)==1
   t=[r for r in times if (r['qid'],r['depth'],r['r'])==(q,d,k)];assert len(t)==3 and {r['repeat'] for r in t}=={0,1,2}
   assert all(r['positions_sha256']==z[0]['positions_sha256'] for r in t)
   quality[i,j]=z[0]['strict_recall'];cost[i,j]=float(np.median([r['wall_ms'] for r in t]))*1000+z[0]['hbf_service_us']
 counts=np.asarray(counts);folds=[]
 def eligible(v):return float(v.mean())>=.95 and float(np.mean(v>=.9))>=.9
 for i,q in enumerate(qids):
  train=np.delete(np.arange(64),i);threshold=float(np.median(counts[train]));low=counts[train]<=threshold
  best=None;fixed=None
  for j in range(9):
   v=quality[train,j];c=float(cost[train,j].mean())
   if eligible(v) and (fixed is None or c<fixed['training_cost_us']):fixed=dict(arm=j,training_cost_us=c)
  for lo,hi in itertools.product(range(9),repeat=2):
   arms=np.where(low,lo,hi);v=quality[train,arms];c=float(cost[train,arms].mean())
   if eligible(v) and (best is None or c<best['training_cost_us']):best=dict(low_arm=lo,high_arm=hi,training_cost_us=c)
  record=dict(qid=q,N=int(counts[i]),threshold=threshold,training_queries=[qids[x] for x in train],adaptive_fit=best,fixed_fit=fixed)
  for key,b in [('adaptive',best),('fixed',fixed)]:
   if b is None:record[key]=dict(qualified_training=False);continue
   j=b['arm'] if key=='fixed' else b['low_arm'] if counts[i]<=threshold else b['high_arm']
   record[key]=dict(qualified_training=True,arm=ARMS[j],strict_recall=float(quality[i,j]),conditional_cost_us=float(cost[i,j]))
  folds.append(record)
 summary={}
 for key in ('fixed','adaptive'):
  valid=all(x[key]['qualified_training'] for x in folds);v=np.asarray([x[key]['strict_recall'] for x in folds]) if valid else None
  summary[key]=dict(all_folds_training_qualified=valid,out_of_fold_sample_gate=bool(eligible(v)) if valid else False)
  if valid:summary[key].update(mean_strict_recall=float(v.mean()),fraction_ge09=float(np.mean(v>=.9)),mean_conditional_cost_us=float(np.mean([x[key]['conditional_cost_us'] for x in folds])))
 for p,h in F['bindings'].items():assert sha(p)==h
 assert sha(a.freeze)==fh and sha(__file__)==F['source_sha256']
 out=Path(F['output']);assert not out.exists()
 with out.open('x') as f:json.dump(dict(complete=True,freeze_sha256=fh,folds=folds,summary=summary,arm_order=ARMS,scope='Exposed64 exploratoryLOO; overlappingtrainingfolds, nofreshqualification/noE2E, inferencecost notyetmeasured'),f,indent=2);f.flush();os.fsync(f.fileno())
if __name__=='__main__':main()
