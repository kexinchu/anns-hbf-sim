"""Structural rejection witness: 2 CTAs/SM, cg, no shared allocation.
One failure rejects all-groups acceptance; one pass cannot accept the model.
"""
import pathlib,json,sys,time
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from anns_live import LiveEngine
from payload_model import Config
root=pathlib.Path(sys.argv[1]);cfg=Config(**json.loads(pathlib.Path(sys.argv[2]).read_text())['config']);rows=[json.loads(s) for s in (root/'samples.jsonl').read_text().splitlines()];sms=min(r['case']['blocks'] for r in rows if r['case']['kind']=='contention')
r=next(r for r in rows if r['seed']==71003 and r['case']['kind']=='contention' and r['case']['blocks']==2*sms and r['case']['policy']=='cg' and r['case']['shared']==0);c=r['case'];n=c['nodes'];perm=np.random.default_rng(r['seed']+n).permutation(n);nxt=np.empty(n,dtype='int64');nxt[perm]=np.roll(perm,-1);jobs=[]
for b in range(c['blocks']):
 streams=[]
 for w in range(c['warps']):
  for chain in range(c['ilp']):
   node=(w*c['ilp']+chain)*97%n;stream=[]
   for _ in range(256):
    base=(b*n+int(node))*4;stream.append(tuple(range(base,base+4)));node=nxt[node]
   streams.append(stream)
 jobs.append(dict(id=b,sm=b%sms,arrival_ns=0,stages=[dict(id='first',kind='payload',streams=streams),dict(id='second',kind='payload',streams=streams)]))
e=LiveEngine(cfg);start=time.perf_counter()
for i in range(3):e.run(jobs,resident_ctas_per_sm=4,policy='cg');print('warm',i,flush=True)
v=e.run(jobs,resident_ctas_per_sm=4,policy='cg');pred=float(np.median([s['end_ns']-s['start_ns'] for s in v['stages'] if s.get('stage')=='first']));obs=float(np.median([t[3]-t[2] for s in r['samples'] for t in s['trace']]));error=abs(pred-obs)/obs
out=dict(selection='seed71003; cg; no shared; 2 CTAs/SM; chosen by structure, not error',predicted_pass_ns=pred,observed_pass_ns=obs,error=error,witness_passed=error<=.1,full_blind_timing_acceptance=False,early_reject_if_failed=True,placement_assumption='round robin, not fit to observed SM placement',physical_capacity=None,hardware_accepted=False,wall_seconds=time.perf_counter()-start,stats=v['stats']);(root/'live-contention-witness.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
