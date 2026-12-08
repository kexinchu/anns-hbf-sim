"""Predeclared remote capacity sensitivity; same kernels/workspace as main endpoint."""
import argparse,json,socket,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('phase',choices=['calibrate','test']);a=p.parse_args()
assert socket.gethostname().split('.')[0]=='cloudsys01'
r=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');src=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03/native-bridge')
man=r/'lfu-pq128-l4096-cap1792-001/manifest.json';m=json.loads(man.read_text());assert m['complete'] and m['placement_capacity_bytes']==1792<<20
arms=['code_heavy','nav_heavy','raw_heavy','joint_ordinary_greedy']
if a.phase=='test':
 for arm in arms:
  gate=json.loads((r/('capacity1792-calibrate-'+arm+'-001')/'summary.json').read_text())
  assert gate['complete'] and gate['eligible'] and len(gate['quality'])==3 and all(v['recall']>=.965 for v in gate['quality']),arm
out=r/('capacity1792-'+a.phase+'-sequence-001');out.mkdir(exist_ok=False);results=[]
for arm in arms:
 counts=m['metrics'][arm]['selected_counts'];cb=counts['code']*(2<<20);gb=counts['graph']*(2<<20);rb=counts['raw']*4096
 assert cb+gb+rb==1792<<20 and rb%(1<<20)==0
 dest=r/('capacity1792-'+a.phase+'-'+arm+'-001')
 cmd=[str(r/'cuvs2610/bin/python'),'-u',str(src/'serve_endpoint_capacity1792.py'),'--out',str(dest),'--graph',str(r/'native-build-001/graph32'),'--pq',str(r/'native-pq128-001/pq128'),'--codes-mib',str(cb>>20),'--graph-mib',str(gb>>20),'--raw-mib',str(rb>>20),'--K','1024','--R','1024','--L','4096','--width','4','--feed','vector','--reps','3','--placement-manifest',str(man),'--arm',arm,'--mode',a.phase]
 if a.phase=='test':cmd.extend(['--freeze',str(r/('capacity1792-calibrate-'+arm+'-001')/'summary.json')])
 print(json.dumps(dict(start=arm,command=cmd)),flush=True);begin=time.perf_counter_ns()
 with (out/(arm+'.log')).open('w') as log:rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
 s=json.loads((dest/'summary.json').read_text()) if (dest/'summary.json').exists() else {}
 results.append(dict(arm=arm,returncode=rc,complete=s.get('complete',False),eligible=s.get('eligible',False),quality=s.get('quality'),memory=s.get('memory'),path=str(dest),instrumented_child_wall_ns=time.perf_counter_ns()-begin,child_wall_scope='Includes guard/setup/warmup/audit/output I/O; not continuous retrieval wall'))
 (out/'progress.json').write_text(json.dumps(results,indent=2));print(json.dumps(results[-1]),flush=True)
 if rc or not s.get('complete'):raise RuntimeError('Runtime budget/correctness failure; do not reduce workspace or silently retry')
(out/'complete.json').write_text(json.dumps(results,indent=2))
