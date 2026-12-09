import subprocess,time,os,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent
for attempt in range(180):
 uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 busy=[r for r in rows if r.split(',')[0].strip()==uuid]
 print(json.dumps(dict(time=time.time(),attempt=attempt,busy=busy)),flush=True)
 if not busy:
  time.sleep(3)
  with (P/f'gpu_costs_watch_attempt{attempt}.log').open('w') as f:
   r=subprocess.run([sys.executable,str(P/'gpu_costs.py')],stdout=f,stderr=subprocess.STDOUT)
  if r.returncode==0:print('MEASUREMENTS_COMPLETE',flush=True);break
  if 'GPU1 busy' not in (P/f'gpu_costs_watch_attempt{attempt}.log').read_text():raise RuntimeError('Non-availability failure; inspect measurement log')
 time.sleep(10)
else:raise RuntimeError('No safe GPU1 window in30min; other tasks left untouched')
