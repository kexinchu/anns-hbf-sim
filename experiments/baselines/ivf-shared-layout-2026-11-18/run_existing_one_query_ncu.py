"""Authorized two-process bounded cloud02 attribution; no retries."""
import hashlib,json,os,signal,socket,subprocess,time
from pathlib import Path
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18')
D=R/'one_query_ncu_v1'
PY='/home/kec23008/miniconda3/envs/gpu-anns/bin/python'
NCU='/usr/local/bin/ncu'
METRICS=['dram__bytes_read.sum','dram__bytes_write.sum','lts__t_bytes.sum',
         'gpu__time_duration.sum','sm__throughput.avg.pct_of_peak_sustained_elapsed',
         'dram__throughput.avg.pct_of_peak_sustained_elapsed']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def save(p,x):
 t=p.with_suffix('.tmp')
 with t.open('w') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p)
def kill(p):
 try:os.killpg(p.pid,signal.SIGTERM)
 except ProcessLookupError:return
 try:p.wait(timeout=5)
 except subprocess.TimeoutExpired:pass
 try:os.killpg(p.pid,signal.SIGKILL)
 except ProcessLookupError:pass
 p.wait()
def idle():
 return subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip()
def main():
 assert socket.gethostname().startswith('cloudsys02') and os.geteuid()==0
 assert not D.exists();D.mkdir()
 terminal=dict(complete=False,phases=[]);child=None
 try:
  assert not idle()
  query=subprocess.check_output([NCU,'--query-metrics','--query-metrics-mode','suffix',
       '--chips','ga102','--metrics',','.join(['dram__bytes_read','dram__bytes_write','lts__t_bytes','gpu__time_duration','sm__throughput','dram__throughput'])],timeout=20).decode()
  (D/'metric_catalog.txt').write_text(query)
  names={l.split()[0] for l in query.splitlines() if l.split()}
  assert set(METRICS)<=names
  F=dict(authorized=True,source_sha256=sha(R/'profile_existing_one_query.py'),
   launcher_sha256=sha(__file__),input_sha256={
   str(R/'refine_inputs/ivf4096_pq40.faiss'):'ba2151335a307fb3db6c64b323b8f0f6671d00bf202219037e8bffbe38fd3e00',
   str(R/'refine_inputs/train_queries.npz'):'ea3324a819dbf3110b6a191a659cbe472a81717f0c2f1e25ef05206fa87a92b3'},
   policy=dict(query_row=0,nprobe=256,width=1024,gpu=0,omp_threads=8,scratch_bytes=536870912,warmups=1,ordinary_repetitions=3,profile_repetitions=1),
   limits=dict(wall_seconds_per_process=120,rss_bytes=8*1024**3,output_bytes=256*1024**2),metrics=METRICS)
  for mode in ('ordinary','profile'):
   assert not idle()
   if mode=='profile':F['ordinary_reference_sha256']=sha(D/'ordinary/actual.npz')
   freeze=D/(mode+'_freeze.json');save(freeze,F)
   cmd=[PY,str(R/'profile_existing_one_query.py'),'--freeze',str(freeze),'--mode',mode,'--output',str(D/mode)]
   if mode=='profile':
    cmd+=['--reference',str(D/'ordinary/actual.npz')]
    cmd=[NCU,'--config-file','off','--profile-from-start','off','--replay-mode','kernel','--devices','0','--target-processes','application-only','--clock-control','none','--cache-control','none','--launch-count','64','--metrics',','.join(METRICS),'--export',str(D/'counters')]+cmd
   start=time.monotonic();peak=0
   with (D/(mode+'.log')).open('x') as log:
    child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(D/(mode+'_process.json'),dict(pid=child.pid,command=cmd))
    while child.poll() is None:
     rss=0
     for f in Path('/proc').glob('[0-9]*/stat'):
      try:
       fields=f.read_text().rsplit(')',1)[1].split()
       if int(fields[2])==child.pid:rss+=int(fields[21])*os.sysconf('SC_PAGE_SIZE')
      except (FileNotFoundError,ProcessLookupError,PermissionError):pass
     peak=max(peak,rss)
     assert time.monotonic()-start<=120,'wall cap'
     assert rss<=8*1024**3,'RSS cap'
     assert sum(f.stat().st_size for f in D.rglob('*') if f.is_file())<=256*1024**2,'artifact cap'
     time.sleep(.2)
    assert child.returncode==0,(mode,child.returncode)
   complete=json.loads((D/mode/'complete.json').read_text());assert complete['complete']
   terminal['phases'].append(dict(mode=mode,elapsed_s=time.monotonic()-start,peak_rss_bytes=peak,complete_sha256=sha(D/mode/'complete.json')))
   assert not idle()
   assert sha(__file__)==F['launcher_sha256'] and sha(R/'profile_existing_one_query.py')==F['source_sha256']
   child=None
  with (D/'counters.csv').open('x') as out:
   subprocess.run([NCU,'--import',str(D/'counters.ncu-rep'),'--page','raw','--csv'],stdout=out,check=True,timeout=20)
  terminal['complete']=True
 except BaseException as e:terminal['error']=repr(e)
 finally:
  if child is not None:kill(child)
  terminal['gpu_compute_pids_after']=idle()
  save(D/'terminal.json',terminal);print(json.dumps(terminal),flush=True)
 assert terminal['complete'] and not terminal['gpu_compute_pids_after']
if __name__=='__main__':main()
