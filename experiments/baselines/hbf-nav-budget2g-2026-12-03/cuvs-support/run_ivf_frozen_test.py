"""Run the calibrated IP48 endpoint on untouched independent queries.

Requires coordinator-confirmed exclusive host window. All-GPU context guard
is an additional check, not proof that arbitrary CPU/memory work is absent.
"""
import argparse,json,os,signal,socket,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--exclusive-server-window',action='store_true');a=p.parse_args()
assert a.exclusive_server_window and socket.gethostname().split('.')[0]=='cloudsys01'
r=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');project=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03')
gate=r/'shared-ip48-cal48-002/summary.json';g=json.loads(gate.read_text())
assert g['complete'] and g['eligible'] and g['queries']==[4096,4608]
assert len(g['quality'])==3 and all(z['recall']>=.965 for z in g['quality'])
assert g['configuration']['raw_mib']==48 and g['configuration']['R']==32768
assert g['memory']['shared_device_peak']<=1984<<20
dest=r/'shared-ip48-test48-001';assert not dest.exists()
log=project/'ivfpq32m/shared-ip48-test48-001.log';assert not log.exists()
cmd=[str(r/'cuvs2610/bin/python'),str(project/'cuvs-support/ivf_endpoint-frozen-001.py'),'test','--out',str(dest),'--index-dir',str(r/'ivfpq32m-ip-n16384-pq48-001'),'--nprobe','4096','--R','32768','--internal-batch','1','--chunk','64','--raw-mib','48','--raw-ranking',str(r/'shared-ip48-training-001/raw_frequency.u32'),'--raw-training-manifest',str(r/'shared-ip48-training-001/summary.json'),'--qualification',str(gate),'--reps','3']
def foreign(allowed):
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True).splitlines()
 return [z for z in rows if int(z.split(',')[1]) not in allowed]
for _ in range(30):
 seen=foreign(set());assert not seen,('Foreign GPU context during exclusive fresh guard',seen)
 time.sleep(2)
metadata=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem','--format=csv'],text=True)
log.with_suffix('.before.csv').write_text(metadata)
with log.open('x') as f:
 process=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8'),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 reason=None
 try:
  while process.poll() is None:
   time.sleep(2);seen=foreign({process.pid})
   if seen:
    reason=seen;os.killpg(process.pid,signal.SIGTERM);process.wait();break
 except BaseException:
  if process.poll() is None:os.killpg(process.pid,signal.SIGTERM);process.wait()
  raise
rc=process.wait()
log.with_suffix('.exit.json').write_text(json.dumps(dict(returncode=rc,foreign=reason,command=cmd,coordinator_confirmed_exclusive_server=True,guard_scope='All GPU compute contexts; CPU exclusivity requires coordinator clearance',independent_queries=[4608,8704]),indent=2))
raise SystemExit(rc if reason is None else 72)
