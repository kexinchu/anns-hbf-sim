"""SOURCE ONLY sequential fresh-process qualification watchdog; no retries."""
import argparse,hashlib,json,os,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');D=R/'resident7/fastmiq_qualification_v1';W=R/'resident7/fastmiq_qualification_watchdog_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 t=p.with_suffix('.tmp')
 with t.open('x') as f:json.dump(v,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p)
 fd=os.open(p.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
def group_rss(pgid):
 total=0
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   if int((p/'stat').read_text().rsplit(')',1)[1].split()[2])==pgid:
    total+=next((int(x.split()[1])*1024 for x in (p/'status').read_text().splitlines() if x.startswith('VmRSS:')),0)
  except (FileNotFoundError,ProcessLookupError,PermissionError):pass
 return total
def kill(child):
 if child is None:return
 try:os.killpg(child.pid,signal.SIGTERM)
 except ProcessLookupError:pass
 try:child.wait(timeout=10)
 except subprocess.TimeoutExpired:pass
 try:os.killpg(child.pid,signal.SIGKILL)
 except ProcessLookupError:pass
 child.wait()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--freeze',type=Path,required=True);a=ap.parse_args()
 assert socket.gethostname()=='kexin-server';F=json.loads(a.freeze.read_text());fh=sha(a.freeze);L=F['limits']
 assert F['authorized_qualification'] is True and L['cpu_threads']==L['gpu_devices']==1
 assert L['host_rss_bytes']==12*1024**3 and L['artifact_bytes']==2*1024**3 and 0<L['quality_raw_page_bytes']<=2*1024**4
 assert set(L['phase_wall_seconds'])=={'routes','extract','quality'} and all(0<x<=21600 for x in L['phase_wall_seconds'].values())
 for n,h in F['source_sha256'].items():assert sha(R/n)==h
 assert not D.exists() and not W.exists();D.mkdir();W.mkdir();phase_rows=[];current=None;error=None;detail=None;start=time.monotonic()
 def interrupted(sig,frame):raise RuntimeError('wrapper signal '+str(sig))
 for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,interrupted)
 steps=[('routes',None),('extract','six50'),('extract','seven20'),('extract','seven30'),('extract','seven50'),('quality',None)]
 try:
  for phase,arm in steps:
   label=arm or phase;begin=time.monotonic();peak=0
   available=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'));assert available>=14*1024**3
   cmd=[sys.executable,'-u',str(R/'qualify_fastmiq_geometry.py'),'--freeze',str(a.freeze.resolve()),'--phase',phase]
   if arm:cmd+=['--arm',arm]
   with (W/(label+'.log')).open('x') as log:
    current=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0'))
    save(W/(label+'_process.json'),dict(pid=current.pid,pgid=current.pid,freeze_sha256=fh,command=cmd))
    while current.poll() is None:
     assert time.monotonic()-begin<L['phase_wall_seconds'][phase],'phase wall cap'
     rss=group_rss(current.pid);peak=max(peak,rss);assert rss<=L['host_rss_bytes'],'group RSS cap'
     assert sum(p.stat().st_size for folder in (D,W) for p in folder.rglob('*') if p.is_file())<=L['artifact_bytes'],'artifact cap'
     time.sleep(.5)
    assert current.wait()==0,'phase failed; no retry/fallback'
   if phase=='extract':assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip(),'GPU not released after phase'
   output=D/'routes_complete.json' if phase=='routes' else D/arm/'complete.json' if phase=='extract' else D/'quality_complete.json'
   result=json.loads(output.read_text());assert result['complete'] and result['freeze_sha256']==fh
   phase_rows.append(dict(phase=phase,arm=arm,returncode=current.returncode,elapsed_seconds=time.monotonic()-begin,peak_group_rss_bytes=peak,output=str(output),output_sha256=sha(output)))
   save(W/'progress.json',dict(complete=False,phases=phase_rows));current=None
  assert sha(a.freeze)==fh
  for n,h in F['source_sha256'].items():assert sha(R/n)==h
 except BaseException:
  error='qualification incomplete';detail=traceback.format_exc()
 finally:
  for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,signal.SIG_IGN)
  if current is not None:kill(current)
  save(W/'terminal.json',dict(complete=error is None,reason=error,traceback=detail,freeze_sha256=fh,phases=phase_rows,elapsed_seconds=time.monotonic()-start,scope='Development correctness/quality jobs; elapsed timings are not serving performance'))
 if error:raise SystemExit(1)
if __name__=='__main__':main()
