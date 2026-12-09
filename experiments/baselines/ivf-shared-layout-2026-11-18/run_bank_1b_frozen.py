"""SOURCE ONLY explicit-budget, single-attempt process-group watchdog. No fit retries."""
import argparse,hashlib,json,os,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
assert socket.gethostname()=='kexin-server' or socket.gethostname().startswith('cloudsys01')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
 t=p.with_suffix('.tmp')
 with t.open('w') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p);fd=os.open(p.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
p=argparse.ArgumentParser();p.add_argument('--freeze',required=True);a=p.parse_args();fp=Path(a.freeze).resolve();F=json.loads(fp.read_text());fh=sha(fp);R=Path(__file__).resolve().parent
assert F['authorized_fit'] is True and F['policy']=='ordinary_compact_union_then_unchanged_greedy_v1' and F['cpu_threads']==1
assert F['memory_bytes'] in (16*1024**3,24*1024**3) and 0<F['wall_seconds']<=21600 and F['output_bytes']>=512*1024**2
assert F['sources'][Path(__file__).name]==sha(__file__)
for n,h in F['sources'].items():assert sha(R/n)==h
assert F['minimum_mem_available_bytes']>=F['memory_bytes']+2*1024**3
mem={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()};assert mem['MemAvailable']>=F['minimum_mem_available_bytes']
D=Path(F['output']);assert not D.exists();D.mkdir();atomic(D/'watchdog_config.json',dict(freeze_sha256=fh,freeze=F,mem_available_bytes=mem['MemAvailable'],scope='Single attempt. Hard caps do not predict runtime; failure retained without fallback/restart.'))
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
start=time.monotonic();reason=None;peak=0;lastscan=0;child=None;error=None
with (D/'stdout.log').open('x') as log:
 try:
  child=subprocess.Popen([sys.executable,str(R/'fit_bank_1b_frozen.py'),'--freeze',str(fp)],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
  atomic(D/'process.json',dict(pid=child.pid,pgid=child.pid,wrapper_pid=os.getpid(),freeze_sha256=fh))
  while child.poll() is None:
   elapsed=time.monotonic()-start
   try:
    status=Path(f'/proc/{child.pid}/status').read_text();rss=next((int(x.split()[1])*1024 for x in status.splitlines() if x.startswith('VmRSS:')),0);peak=max(peak,rss)
   except FileNotFoundError:
    if child.poll() is not None:break
    rss=0
   if elapsed>=F['wall_seconds']:reason='wall_limit'
   elif rss>F['memory_bytes']:reason='rss_limit'
   if elapsed-lastscan>=5:
    total=sum(x.stat().st_size for x in D.rglob('*') if x.is_file());lastscan=elapsed
    if total>F['output_bytes']:reason='artifact_limit'
   if reason:break
   time.sleep(.5)
 except BaseException as e:reason='watchdog_exception';error=repr(e);traceback.print_exc(file=log)
 finally:
  if child is not None:
   if reason and child.poll() is None:
    try:os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    try:child.wait(timeout=10)
    except subprocess.TimeoutExpired:
     try:os.killpg(child.pid,signal.SIGKILL)
     except ProcessLookupError:pass
     child.wait()
   rc=child.wait()
  else:rc=None
  if sha(fp)!=fh:reason='freeze_changed'
  complete_path=D/'fit/complete.json';valid=False
  if rc==0 and reason is None and complete_path.exists():
   x=json.loads(complete_path.read_text());valid=x.get('complete') is True and x.get('freeze_sha256')==fh
  atomic(D/'terminal.json',dict(complete=valid,returncode=rc,reason=reason,error=error,elapsed_seconds=time.monotonic()-start,peak_child_rss_bytes=peak,freeze_sha256=fh,fit_complete_sha256=sha(complete_path) if complete_path.exists() else None))
if not valid:raise SystemExit(1)
print('COMPLETE',flush=True)
