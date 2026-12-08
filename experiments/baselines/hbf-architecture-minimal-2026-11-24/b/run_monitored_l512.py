import os,subprocess,threading,time,json,hashlib,csv
from pathlib import Path
r=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24/b');os.chdir(r);out=r/'results/formal_coupled_L512_c4';uuid='GPU-474505f8-4b3d-0ba7-65de-8014425baee0'
def apps():
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
 return [{'uuid':x[0].strip(),'pid':int(x[1]),'memory_mib':x[2].strip()} for x in csv.reader(s.splitlines()) if len(x)>=3 and x[0].strip()==uuid]
initial=apps()
with open(str(out)+'.preflight.jsonl','a') as f:f.write(json.dumps({'wall_ns':time.time_ns(),'monotonic_ns':time.monotonic_ns(),'target_apps':initial})+'\n')
if initial:raise RuntimeError('Target GPU not empty: '+str(initial))
e={k:v for k,v in os.environ.items() if not k.startswith('BC_')};e.update(CUDA_VISIBLE_DEVICES='1',BC_PREFAULT_HOST='1',BC_CACHE_IDS=str(r/'results/train512.onehop.cacheids.u32'),BC_CACHE_PAGES='1400000',BC_CONTEXTS='4',BC_WARMUPS='1',BC_REPS='3',BC_GATE_SUMMARY=str(out)+'.summary.json')
cmd=[str(r/'driver'),'/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index','/home/kec23008/hbf-diskann-2026-11-23/laion256_pq','/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin','512','4096','512','32',str(out)]
Path(str(out)+'.command.json').write_text(json.dumps({'cmd':cmd,'env':{k:v for k,v in e.items() if k.startswith('BC_') or k=='CUDA_VISIBLE_DEVICES'},'driver_sha256':hashlib.sha256((r/'driver').read_bytes()).hexdigest(),'scope':'bounded additional L512 configuration; sampled exclusive GPU1 guard'},indent=2)+'\n')
stop=threading.Event();foreign=[]
with open(str(out)+'.log','w') as log,open(str(out)+'.gpu_monitor.jsonl','w') as mon:
 mon.write(json.dumps({'event':'preflight','wall_ns':time.time_ns(),'target_apps':initial})+'\n');mon.flush()
 proc=subprocess.Popen(cmd,env=e,stdout=log,stderr=subprocess.STDOUT)
 def monitor():
  while not stop.is_set():
   aa=apps();gg=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=timestamp,uuid,utilization.gpu,memory.used,clocks.sm,pstate','--format=csv,noheader,nounits'],text=True).strip();bad=[a for a in aa if a['pid']!=proc.pid]
   mon.write(json.dumps({'wall_ns':time.time_ns(),'monotonic_ns':time.monotonic_ns(),'driver_pid':proc.pid,'target_apps':aa,'gpu':gg,'foreign':bad})+'\n');mon.flush()
   if bad:foreign.extend(bad);proc.terminate();return
   stop.wait(.5)
 th=threading.Thread(target=monitor);th.start();rc=proc.wait();stop.set();th.join();final=apps();mon.write(json.dumps({'event':'postflight','wall_ns':time.time_ns(),'target_apps':final,'exit_code':rc,'foreign_seen':foreign})+'\n')
if rc or foreign:raise RuntimeError('Invalid run: exit='+str(rc)+' foreign='+str(foreign))
subprocess.run(['python3','audit_run.py',str(out),'--offset','512'],check=True,stdout=open(str(out)+'.audit.log','w'))
print('DONE_L512_MONITORED',flush=True)
