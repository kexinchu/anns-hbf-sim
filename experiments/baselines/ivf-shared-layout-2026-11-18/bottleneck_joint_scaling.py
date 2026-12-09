"""Remote exact homogeneous model scaling, with real-query event replay checks."""
import os,socket,json,hashlib
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import numpy as np
from legacy_simulate import simulate
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');D=R/'bottleneck_migration_screen_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=json.loads((D/'summary.json').read_text());rr=json.loads((D/'per_query.json').read_text());assert s['complete']
for p,h in s['input_sha256'].items():assert sha(p)==h
by={(r['bits'],r['qid']):r for r in rr};qids=[r['qid'] for r in rr if r['bits']==6];off=np.load('/data/bigann1b-gate/imi-layout.npz')['offsets']
out=[];checks=[]
for speed in (2.,4.):
 # Every finite event duration scales by1/speed when tR decreases and B increases together.
 for bits in (6,8):
  qi=qids[0];z=np.load(R/f'resident{bits}/ordinary_serving_sample64_{bits}_custom_v1/q{qi}_pass0.npz');pos=z['positions'];cells=z['cells'];ends=z['ends']
  j=np.searchsorted(ends,pos,side='right')-1;c=cells[j];a=(c%2).astype('i8')*(1<<50)+off[c].astype('i8')*4096+(pos-ends[j])*132
  pages=np.unique(np.r_[a//4096,(a+131)//4096]);h=simulate([{int(x):4096 for x in pages}],banks=256,channels=16,tr=2.72/speed,cbw=24000*speed,slots=2,full=True,outstanding=32)['service_us']
  assert abs(h-by[bits,qi]['models']['base']['H_us']/speed)<1e-7;checks.append(dict(speed=speed,bits=bits,qid=qi,actual_replay_us=h,homogeneity_pass=True))
 arr={};arms={}
 for bits in (6,8):
  p=np.array([by[bits,q]['P_us'] for q in qids]);h=np.array([by[bits,q]['models']['base']['H_us']/speed for q in qids]);arr[bits]=p+h
  arms[str(bits)]=dict(P_mean_us=float(p.mean()),H_mean_us=float(h.mean()),serial_prefix_mean_us=float((p+h).mean()),producer_larger_queries=int((p>h).sum()))
 delta=arr[8]-arr[6];mean=float(delta.mean());e=float(1.96*delta.std(ddof=1)/8)
 out.append(dict(joint_device_speed=speed,tr_us=2.72/speed,channel_bytes_us=24000*speed,arms=arms,eight_minus_six_mean_us=mean,descriptive_normal95_us=[mean-e,mean+e],six_faster_queries=int((delta>0).sum()),eight_faster_queries=int((delta<0).sum())))
result=dict(complete=True,source_sha256=sha(__file__),base_summary_sha256=sha(D/'summary.json'),per_query_sha256=sha(D/'per_query.json'),rows=out,event_replay_checks=checks,scope='Exact scaling of inherited homogeneous event model; four actual-query event replays verify. No calibrated hardware profile, GPU changes, online dual-index selection or fullE2E claim.')
p=D/'joint_scaling.json';assert not p.exists();p.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
