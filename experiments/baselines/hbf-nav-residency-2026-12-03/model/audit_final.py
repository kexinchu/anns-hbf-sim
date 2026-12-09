#!/usr/bin/env python3
"""Independent CPU-only final-pass audit. Does not estimate HBF latency."""
import argparse,csv,hashlib,json,socket,struct
from pathlib import Path
import numpy as np
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path('/home/kec23008/hbf-nav-residency-2026-12-03')
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def fbin(p):
 with open(p,'rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(p,dtype='<f4',mode='r',offset=8,shape=(n,d))
def main():
 p=argparse.ArgumentParser();p.add_argument('--time',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--events',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists()
 roots=[a.time,a.trace,a.events];fr=[load(r/'freeze.json') for r in roots]
 for f in fr[1:]:
  assert {k:v for k,v in f.items() if k!='phase'}=={k:v for k,v in fr[0].items() if k!='phase'},'Freeze mismatch'
 gt=np.load(P/'native-control/exact_l2_ids_8704.npy')[4608:8704];threshold=np.load(P/'native-control/test_gt_fp64_distance10.npy');raw=fbin('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin');query=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')
 ignore={'BC_REPS','BC_GATE_SUMMARY','BC_NAV_STATS','BC_RECORD_EXPANDED','BC_EXPANDED_OUT','BC_GATE_TRACE','BC_NAV_WAVE_TRACE','BC_PHASE_TRACE','BC_GPU_EVENTS','BC_GPU_EVENT_STATS'}
 results=[]
 for arm,choice in fr[0]['choices'].items():
  if choice.get('qualified') is False:results.append(dict(arm=arm,skipped='No qualified calibration'));continue
  cases=[r/arm for r in roots];configs=[load(x/'config.json') for x in cases]
  for c in configs[1:]:
   assert c['command'][:-1]==configs[0]['command'][:-1]
   assert c['driver_sha256']==configs[0]['driver_sha256'] and c['frozen_extra_inputs']==configs[0]['frozen_extra_inputs']
   assert {k:v for k,v in c['environment'].items() if k not in ignore}=={k:v for k,v in configs[0]['environment'].items() if k not in ignore}
  passes=[]
  for case,config in zip(cases,configs):
   status=load(case/'status.json');assert status['complete'] and status['exit_code']==0 and status['invalid_reason'] is None
   gate=load(case/'gate.json');assert gate['algorithm_device_peak_bytes']<=4<<30 and gate['pinned_peak_bytes']<=1<<30
   assert config['command'][4:6]==['4608','4096']
   timings=list(csv.DictReader((case/'run.timing.csv').open()));reps=[]
   for t in timings:
    rep=int(t['rep']);ids=np.fromfile(case/f'run.rep{rep}.ids','<i4').reshape(4096,10);dist=np.fromfile(case/f'run.rep{rep}.dist','<f4').reshape(4096,10)
    assert np.all((ids>=0)&(ids<len(raw))) and np.isfinite(dist).all() and all(len(np.unique(x))==10 for x in ids)
    rr=np.array([len(set(x)&set(y))/10 for x,y in zip(ids,gt)]);valid=[];maxerr=0.
    for lo in range(0,4096,128):
     v=raw[ids[lo:lo+128]].astype('f8')-query[4608+lo:4608+lo+128,None,:].astype('f8');dd=np.sum(v*v,axis=2)
     valid.extend((dd<=threshold[lo:lo+128,None]).mean(1).tolist());maxerr=max(maxerr,float(np.max(np.abs(dd-dist[lo:lo+128]))))
    reps.append(dict(rep=rep,strict_recall=float(rr.mean()),strict_pass=bool(rr.mean()>=.96),lower95=float(rr.mean()-1.645*rr.std(ddof=1)/np.sqrt(len(rr))),tie_aware_distance_valid_fraction=float(np.mean(valid)),max_returned_distance_fp64_abs_error=maxerr,wall_ms=float(t['wall_ms']),ids_sha256=sha(case/f'run.rep{rep}.ids')))
   passes.append(dict(case=str(case),records=reps,gate=gate,navigation=load(case/'nav.json'),gpu_events=load(case/'gpu_events.json') if (case/'gpu_events.json').exists() else None))
  results.append(dict(arm=arm,L=choice['L'],R=choice['R'],frozen_configuration_equal=True,passes=passes))
 a.out.write_text(json.dumps(dict(scope='Independent remote CPU payload, identity, quality and accounting audit; no HBF E2E estimate',freeze=fr[0],arms=results,source_sha256=sha(Path(__file__))),indent=2))
 print('AUDIT_COMPLETE',a.out)
if __name__=='__main__':main()
