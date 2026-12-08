"""Single-attempt CPU union audit then frozen exploratory LOO, combined wall cap."""
import argparse,hashlib,json,os,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');W=R/'resident6/partial_adc64_cpu_watchdog_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2);f.flush();os.fsync(f.fileno())
def rss(pgid):
 total=0
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   if int((p/'stat').read_text().rsplit(')',1)[1].split()[2])==pgid:total+=next((int(x.split()[1])*1024 for x in (p/'status').read_text().splitlines() if x.startswith('VmRSS:')),0)
  except (FileNotFoundError,ProcessLookupError,PermissionError):pass
 return total
def stop(p):
 if p is None:return
 for sig in (signal.SIGTERM,signal.SIGKILL):
  try:os.killpg(p.pid,sig)
  except ProcessLookupError:pass
  if sig==signal.SIGTERM:
   try:p.wait(timeout=5)
   except subprocess.TimeoutExpired:pass
 p.wait()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--freeze',type=Path,required=True);a=ap.parse_args()
 assert socket.gethostname()=='kexin-server';F=json.loads(a.freeze.read_text());fh=sha(a.freeze)
 assert F['authorized_cpu_audit'] is True
 assert F['limits']==dict(cpu_threads=1,wall_seconds=1800,memory_bytes=16*1024**3,raw_page_bytes=160*1024**3,output_bytes=2*1024**3)
 for n,h in F['sources'].items():assert sha(R/n)==h
 D=Path(F['output']);assert not W.exists() and not D.exists();W.mkdir();start=time.monotonic();child=None;error=None;detail=None;peak=0
 def interrupt(s,f):raise RuntimeError('signal '+str(s))
 for s in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(s,interrupt)
 def run(name,freeze):
  nonlocal child,peak
  with (W/(name+'.log')).open('x') as log:
   child=subprocess.Popen([sys.executable,'-u',str(R/name),'--freeze',str(freeze)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
   save(W/(name+'.process.json'),dict(pid=child.pid,pgid=child.pid,wrapper_pid=os.getpid(),freeze_sha256=fh))
   while child.poll() is None:
    assert time.monotonic()-start<1800,'wall cap';peak=max(peak,rss(child.pid));assert peak<=16*1024**3,'RSS cap'
    assert sum(p.stat().st_size for folder in (W,D) if folder.exists() for p in folder.rglob('*') if p.is_file())<=2*1024**3,'output cap'
    time.sleep(.5)
   assert child.wait()==0,'failed, no retry';child=None
 try:
  run('audit_partial_adc_union.py',a.freeze)
  C=D/'complete.json';c=json.loads(C.read_text());assert c['complete'] and c['freeze_sha256']==fh
  lp=W/'loo_freeze.json';rows=Path(F['gpu_complete_path']).parent/'rows.jsonl'
  save(lp,dict(authorized_loo=True,source_sha256=F['sources']['select_partial_adc_loo.py'],bindings={str(C):sha(C),str(rows):sha(rows),str(a.freeze):fh,str(R/'PARTIAL_ADC_ORDINARY_ADAPTIVE_PROTOCOL.md'):sha(R/'PARTIAL_ADC_ORDINARY_ADAPTIVE_PROTOCOL.md')},audit=str(C),producer_rows=str(rows),output=str(D/'loo.json')))
  run('select_partial_adc_loo.py',lp)
  for p,h in F['input_sha256'].items():assert sha(p)==h
  for n,h in F['sources'].items():assert sha(R/n)==h
  assert sha(a.freeze)==fh
 except BaseException:error='incomplete';detail=traceback.format_exc()
 finally:
  for s in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(s,signal.SIG_IGN)
  stop(child);save(W/'terminal.json',dict(complete=error is None,reason=error,traceback=detail,freeze_sha256=fh,elapsed_seconds=time.monotonic()-start,peak_group_rss_bytes=peak,audit_sha256=sha(D/'complete.json') if (D/'complete.json').exists() else None,loo_sha256=sha(D/'loo.json') if (D/'loo.json').exists() else None))
 if error:raise SystemExit(1)
if __name__=='__main__':main()
