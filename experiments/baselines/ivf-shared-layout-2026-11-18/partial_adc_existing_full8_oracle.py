"""Remote-only metadata oracle: one of nine actual arms per query, aggregate quality gates."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import socket,json,hashlib,time,resource
from pathlib import Path
assert socket.gethostname()=='kexin-server'
resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
import numpy as np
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
cost=np.asarray(cost).reshape(64,9);hits=np.asarray(hits).reshape(64,9);good=np.asarray(good).reshape(64,9)
start=time.monotonic();dp=np.full((33,7),np.inf);dp[0,0]=0;back=np.full((64,33,7),-1,'i2')
for i in range(64):
 nxt=np.full_like(dp,np.inf)
 for j in (6,7,8):
  miss=10-int(hits[i,j]);bad=1-int(good[i,j]);cand=dp[:33-miss,:7-bad]+cost[i,j]
  target=nxt[miss:,bad:];better=cand<target;target[better]=cand[better];back[i,miss:,bad:][better]=j
 dp=nxt
m,b=np.unravel_index(np.argmin(dp),dp.shape);assert np.isfinite(dp[m,b]);opt=float(dp[m,b]);choice=[]
for i in range(63,-1,-1):
 j=int(back[i,m,b]);assert j>=0;choice.append(j);m-=10-int(hits[i,j]);b-=1-int(good[i,j])
assert (m,b)==(0,0);choice=np.asarray(choice[::-1]);ix=np.arange(64);assert hits[ix,choice].sum()>=608 and good[ix,choice].sum()>=58
mean=float(cost[ix,choice].mean());assert abs(mean*64-opt)<1e-6
report=dict(complete=True,optimal=True,method='exact dynamic programming totalmisses0..32 and badqueries0..6; full8D arms only eachstage',source_sha256=sourcehash,input_sha256=hashes,elapsed_seconds=time.monotonic()-start,mean_conditional_cost_us=mean,mean_strict_recall=float(hits[ix,choice].sum()/640),fraction_ge09=float(good[ix,choice].mean()),choices=[dict(qid=qids[i],arm=arms[int(j)]) for i,j in enumerate(choice)],arm_counts={str(arms[j]):int(np.count_nonzero(choice==j)) for j in range(9)},additional_saving_vs_loo_us=float(loo['summary']['adaptive']['mean_conditional_cost_us']-mean),additional_saving_vs_loo_percent=float(100*(loo['summary']['adaptive']['mean_conditional_cost_us']-mean)/loo['summary']['adaptive']['mean_conditional_cost_us']),prior_attempt='v1 scipy import failed, no result; scipy absent, no installation',scope='Hindsight finite64 nine-arm allocation under aggregate608/640 hits and58/64goodqueries. Notdeployable, no perqueryrecall guarantee; conditionalproducer+HBFmodel, noE2E. Existingexposedcohortonly.')
for p in paths:assert sha(p)==hashes[str(p)]
assert sha(Path(__file__))==sourcehash
with (D/'existing_full8_oracle_dp_v3.json').open('x') as f:json.dump(report,f,indent=2);f.flush();os.fsync(f.fileno())
print(json.dumps({k:v for k,v in report.items() if k not in ('choices','input_sha256')},indent=2))
