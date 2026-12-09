"""Run frozen eligible configurations only. Launch only after offline work has stopped."""
import json,socket,subprocess,time
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys01'
r=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');src=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03/native-bridge')
arms=['code_heavy','nav_heavy','navigation_balanced','balanced','raw_heavy','joint_ordinary_greedy']
configs=[]
for arm in arms:
 path=r/('trained-cal-l4096-'+arm+'-001')/'summary.json';s=json.loads(path.read_text())
 assert s['complete'] and s['eligible'] and s['queries']==[4096,4608] and len(s['quality'])==3 and all(z['recall']>=.965 for z in s['quality']),('Unqualified arm',arm)
 configs.append((arm,path,s['config']))
out=r/'trained-test-l4096-sequence-001';out.mkdir(exist_ok=False);results=[]
for arm,gate,c in configs:
 dest=r/('trained-test-l4096-'+arm+'-001')
 cmd=[str(r/'cuvs2610/bin/python'),'-u',str(src/'serve_endpoint.py'),'--out',str(dest)]
 for field in ['graph','pq','codes_mib','graph_mib','raw_mib','K','R','L','width','feed','algo','placement_manifest','arm']:
  cmd.extend(['--'+field.replace('_','-'),str(c[field])])
 cmd.extend(['--reps','3','--mode','test','--freeze',str(gate)])
 print(json.dumps(dict(start=arm,command=cmd)),flush=True)
 metadata=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit','--format=csv'],text=True)
 (out/(arm+'-gpu-before.csv')).write_text(metadata)
 child_start=time.perf_counter_ns()
 with (out/(arm+'.log')).open('w') as f:ret=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
 child_wall_ns=time.perf_counter_ns()-child_start
 summary=json.loads((dest/'summary.json').read_text()) if (dest/'summary.json').exists() else {}
 results.append(dict(arm=arm,instrumented_child_wall_ns=child_wall_ns,child_wall_scope='Includes fresh60s idle guard, setup/hash/load/warmup, all service/audits/artifact I/O; NOT retrieval-loop throughput',returncode=ret,complete=summary.get('complete',False),eligible=summary.get('eligible',False),quality=summary.get('quality'),path=str(dest)))
 (out/'progress.json').write_text(json.dumps(results,indent=2));print(json.dumps(results[-1]),flush=True)
 if ret or not summary.get('complete'):raise RuntimeError('Runtime/gate failed; preserve evidence and stop')
 # A completed test recall failure is retained; no retuning or favorable-repeat selection.
(out/'complete.json').write_text(json.dumps(results,indent=2))
