"""Instrument each frozen main-arm placement; explicit GPU1 window required.

No performance ranking or parameter selection uses these instrumented runs.
"""
import argparse,json,os,socket,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--authorized-gpu-window',action='store_true');a=p.parse_args()
assert a.authorized_gpu_window and socket.gethostname().split('.')[0]=='cloudsys01'
r=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203')
src=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03/cuvs-support')
arms=['code_heavy','nav_heavy','raw_heavy','joint_ordinary_greedy']
sequence=r/'heldout-trace-l4096-sequence-001';sequence.mkdir(exist_ok=False)
results=[]
for arm in arms:
 gate=r/('trained-cal-l4096-'+arm+'-001')/'summary.json'
 cal=json.loads(gate.read_text());assert cal['complete'] and cal['eligible'] and cal['queries']==[4096,4608]
 assert len(cal['quality'])==3 and all(x['recall']>=.965 for x in cal['quality'])
 # Require the ordinary production independent pass to exist before tracing.
 prod=r/('trained-test-l4096-'+arm+'-001')/'summary.json'
 test=json.loads(prod.read_text());assert test['complete'] and test['queries']==[4608,8704]
 assert test['frozen_configuration']==cal['frozen_configuration']
 c=cal['config'];dest=r/('heldout-trace-l4096-'+arm+'-001')
 cmd=[str(r/'cuvs2610/bin/python'),'-u',str(src/'serve_endpoint_trace.py'),'--out',str(dest)]
 for field in ['graph','pq','codes_mib','graph_mib','raw_mib','K','R','L','width','feed','algo','placement_manifest','arm']:
  cmd.extend(['--'+field.replace('_','-'),str(c[field])])
 cmd.extend(['--reps','1','--mode','test','--freeze',str(gate)])
 print(json.dumps(dict(start=arm,command=cmd)),flush=True)
 with (sequence/(arm+'.log')).open('x') as f:
  ret=subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8'),stdout=f,stderr=subprocess.STDOUT).returncode
 nav=dest/'heldout_trace_manifest.json';terminal=dest/'terminal_manifest.json'
 done=ret==0 and nav.exists() and terminal.exists()
 if done:
  nm=json.loads(nav.read_text());tm=json.loads(terminal.read_text())
  done=nm['complete'] and tm['complete'] and nm['overflow']==0 and nm['arm']==tm['arm']==arm and nm['query_rows']==tm['query_rows']==[4608,8704]
 results.append(dict(arm=arm,returncode=ret,complete=bool(done),path=str(dest),performance_result=False))
 (sequence/'progress.json').write_text(json.dumps(results,indent=2));print(json.dumps(results[-1]),flush=True)
 if not done:raise RuntimeError('Trace failed: preserve artifacts; no automatic rerun')
(sequence/'complete.json').write_text(json.dumps(results,indent=2))
