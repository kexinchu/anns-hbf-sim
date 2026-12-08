"""Remote-only metadata oracle: one of nine actual arms per query, aggregate quality gates."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import socket,json,hashlib,time,resource
from pathlib import Path
assert socket.gethostname()=='kexin-server'
resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import lil_matrix
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');D=R/'resident6/partial_adc64_cpu_audit_v1'
paths=[D/'complete.json',D/'loo.json',R/'resident6/partial_adc64_v1/rows.jsonl'];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();hashes={str(p):sha(p) for p in paths};sourcehash=sha(Path(__file__))
a=json.loads(paths[0].read_text());loo=json.loads(paths[1].read_text());assert a['complete'] and loo['complete'];timings=[json.loads(x) for x in paths[2].read_text().splitlines()]
arms=[(d,r) for d in (4,6,8) for r in (20000,50000,100000)];qids=sorted({r['qid'] for r in a['rows']});assert len(qids)==64
cost=[];hits=[];good=[]
for q in qids:
 for d,k in arms:
  rows=[r for r in a['rows'] if (r['qid'],r['depth'],r['R'])==(q,d,k)];assert len(rows)==1;r=rows[0]
  ts=[t for t in timings if (t['qid'],t['depth'],t['r'])==(q,d,k)];assert len(ts)==3 and {t['repeat'] for t in ts}=={0,1,2}
  assert all(t['positions_sha256']==r['positions_sha256'] for t in ts)
  cost.append(float(np.median([t['wall_ms'] for t in ts]))*1000+r['hbf_service_us']);h=int(round(r['strict_recall']*10));assert abs(h/10-r['strict_recall'])<1e-12;hits.append(h);good.append(int(h>=9))
cost=np.asarray(cost);hits=np.asarray(hits);good=np.asarray(good);A=lil_matrix((66,576))
for i in range(64):A[i,i*9:(i+1)*9]=1
A[64,:]=hits;A[65,:]=good;lo=np.r_[np.ones(64),608,58];hi=np.r_[np.ones(64),np.inf,np.inf]
start=time.monotonic();result=milp(cost,integrality=np.ones(576),bounds=Bounds(np.zeros(576),np.ones(576)),constraints=LinearConstraint(A.tocsr(),lo,hi),options={'time_limit':30.,'mip_rel_gap':0.0,'threads':1})
report=dict(complete=True,source_sha256=sourcehash,input_sha256=hashes,status=int(result.status),message=result.message,elapsed_seconds=time.monotonic()-start,scope='Hindsight cost/quality-informed finite64 nine-arm allocation under aggregate608/640 hits and58/64goodqueries. Not deployable, no perquery recall guarantee; conditional producer+HBF model, no E2E. Existing exposed cohort only.')
if result.x is not None:
 x=np.rint(result.x).astype('i4');assert np.allclose(result.x,x,atol=1e-6) and np.all(x.reshape(64,9).sum(1)==1);assert hits@x>=608 and good@x>=58
 mean=float(cost@x/64);choice=x.reshape(64,9).argmax(1);report.update(optimal=result.status==0,mean_conditional_cost_us=mean,mean_strict_recall=float(hits@x/640),fraction_ge09=float(good@x/64),mip_gap=float(result.mip_gap),dual_lower_bound_mean_us=float(result.mip_dual_bound/64),choices=[dict(qid=qids[i],arm=arms[int(j)]) for i,j in enumerate(choice)],arm_counts={str(arms[j]):int(np.count_nonzero(choice==j)) for j in range(9)},additional_saving_vs_loo_us=float(loo['summary']['adaptive']['mean_conditional_cost_us']-mean),additional_saving_vs_loo_percent=float(100*(loo['summary']['adaptive']['mean_conditional_cost_us']-mean)/loo['summary']['adaptive']['mean_conditional_cost_us']))
for p in paths:assert sha(p)==hashes[str(p)]
assert sha(Path(__file__))==sourcehash
with (D/'existing_matrix_oracle.json').open('x') as f:json.dump(report,f,indent=2);f.flush();os.fsync(f.fileno())
print(json.dumps({k:v for k,v in report.items() if k not in ('choices','input_sha256')},indent=2))
