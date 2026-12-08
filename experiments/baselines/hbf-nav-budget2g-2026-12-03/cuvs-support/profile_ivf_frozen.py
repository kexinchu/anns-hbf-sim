"""Authorized GPU1-only diagnostic; concurrent GPU0/CPU work is permitted.

This is not an exclusive-host performance experiment or a tuning run.
"""
import argparse,json,os,signal,socket,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--authorized-diagnostic-window',action='store_true');a=p.parse_args()
assert a.authorized_diagnostic_window and socket.gethostname().split('.')[0]=='cloudsys01'
r=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');home=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03')
directory=r/'profile-shared-ip48-001';directory.mkdir(exist_ok=False);(directory/'tmp').mkdir()
gate=r/'shared-ip48-cal48-002/summary.json';g=json.loads(gate.read_text())
assert g['complete'] and g['eligible'] and len(g['quality'])==3 and all(x['recall']>=.965 for x in g['quality'])
uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
def contexts():
 return subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory,process_name','--format=csv,noheader'],text=True).splitlines()
def foreign(allowed):
 return [z for z in contexts() if z.split(',')[0].strip()==uuid and int(z.split(',')[1]) not in allowed]
def descendants(root):
 pairs=[tuple(map(int,line.split())) for line in subprocess.check_output(['ps','-eo','pid=,ppid='],text=True).splitlines()]
 allowed={root}
 while True:
  more={pid for pid,parent in pairs if parent in allowed}
  if more<=allowed:return allowed
  allowed|=more
for _ in range(30):
 seen=foreign(set());assert not seen,('Foreign GPU1 context',seen);time.sleep(2)
nsys='/opt/nvidia/nsight-systems/2026.1.3/target-linux-x64/nsys'
cmd=[nsys,'profile','--trace=cuda,nvtx,osrt','--sample=none','--cpuctxsw=none','--capture-range=nvtx','--capture-range-end=stop','--nvtx-capture=capture_region','--force-overwrite=false','--output='+str(directory/'timeline'),str(r/'cuvs2610/bin/python'),str(home/'cuvs-support/ivf_endpoint-frozen-001.py'),'profile','--out',str(directory/'run'),'--index-dir',str(r/'ivfpq32m-ip-n16384-pq48-001'),'--nprobe','4096','--R','32768','--internal-batch','1','--chunk','64','--raw-mib','48','--raw-ranking',str(r/'shared-ip48-training-001/raw_frequency.u32'),'--raw-training-manifest',str(r/'shared-ip48-training-001/summary.json'),'--qualification',str(gate),'--reps','1']
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',NSYS_NVTX_PROFILER_REGISTER_ONLY='0',TMPDIR=str(directory/'tmp'))
site=r/'cuvs2610/lib/python3.13/site-packages'
env['LD_LIBRARY_PATH']=':'.join(str(site/d) for d in ['libcuvs/lib64','librmm/lib64','libkvikio/lib64','rapids_logger/lib64'])+':/usr/local/cuda/lib64'
scope='GPU1-only profiler diagnostic with possible external GPU0 and archive/model CPU contention; no host-wall ranking or exclusive performance claim; one frozen test batch, no tuning'
(directory/'launch.json').write_text(json.dumps(dict(command=cmd,scope=scope,contexts_before=contexts(),queries=[4608,4736],reps=1),indent=2))
with (directory/'profile.log').open('x') as f:
 process=subprocess.Popen(cmd,env=env,cwd=directory,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 reason=None
 try:
  while process.poll() is None:
   time.sleep(2);seen=foreign(descendants(process.pid))
   if seen:reason=seen;os.killpg(process.pid,signal.SIGTERM);process.wait();break
 except BaseException:
  if process.poll() is None:os.killpg(process.pid,signal.SIGTERM);process.wait()
  raise
rc=process.wait();(directory/'exit.json').write_text(json.dumps(dict(returncode=rc,foreign=reason,contexts_after=contexts(),scope=scope),indent=2))
assert rc==0 and reason is None,'Preserve failed profiler run'
summary=json.loads((directory/'run/summary.json').read_text());assert summary['complete'] and summary['queries']==[4608,4736] and len(summary['quality'])==1
rep=directory/'timeline.nsys-rep';assert rep.exists()
# Export only with explicit official command in a clean cwd; never scan home reports.
subprocess.run([nsys,'export','--type=sqlite','--force-overwrite=false','--output='+str(directory/'timeline.sqlite'),str(rep)],cwd=directory,check=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
(directory/'complete.json').write_text(json.dumps(dict(complete=True,scope=scope,nsys_report=str(rep),sqlite=str(directory/'timeline.sqlite'),summary=str(directory/'run/summary.json')),indent=2))
print((directory/'complete.json').read_text())
