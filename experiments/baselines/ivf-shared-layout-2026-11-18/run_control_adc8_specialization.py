"""One authorized remote run, hard wall/RSS/output limits, no retry."""
import argparse, hashlib, json, os, signal, socket, subprocess, sys, time
from pathlib import Path
R=Path('/home/kexin/ivf-shared-layout-2026-11-18')
D=R/'resident6/adc8_specialization_control_watchdog_v1'; OUT=R/'resident6/adc8_specialization_control_v1'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,x):
 t=p.with_suffix('.tmp')
 with t.open('w') as f: json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p);fd=os.open(p.parent,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def stop(child):
 if child.poll() is not None:return
 try:os.killpg(child.pid,signal.SIGTERM)
 except ProcessLookupError:pass
 try:child.wait(timeout=10)
 except subprocess.TimeoutExpired:
  try:os.killpg(child.pid,signal.SIGKILL)
  except ProcessLookupError:pass
  child.wait()
def main():
 assert socket.gethostname()=='kexin-server'
 a=argparse.ArgumentParser();a.add_argument('--freeze',required=True)
 fpath=Path(a.parse_args().freeze);F=json.loads(fpath.read_text());fh=sha(fpath)
 assert F['authorized'] is True
 assert F['limits']==dict(wall_seconds=600,host_rss_bytes=12*1024**3,output_bytes=64*1024**2)
 for n in ('run_control_adc8_specialization.py','control_adc8_specialization.py'):
  assert sha(R/n)==F['source_sha256'][n]
 assert not D.exists() and not OUT.exists();D.mkdir()
 child=None;reason=None;started=time.monotonic();peak=0
 def interrupted(signum,frame): raise RuntimeError('watchdog_signal_'+str(signum))
 for sig in (signal.SIGHUP,signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupted)
 try:
  with (D/'stdout.log').open('x') as log:
   child=subprocess.Popen([sys.executable,'-u',str(R/'control_adc8_specialization.py'),'--freeze',str(fpath)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   atomic(D/'process.json',dict(pid=child.pid,pgid=child.pid,freeze_sha256=fh,limits=F['limits']))
   print('CHILD_STARTED',child.pid,flush=True)
   while child.poll() is None:
    rss=0
    for path in Path('/proc').glob('[0-9]*/stat'):
     try:
      txt=path.read_text();fields=txt[txt.rfind(')')+2:].split()
      if int(fields[2])==child.pid:rss+=int(fields[21])*os.sysconf('SC_PAGE_SIZE')
     except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    peak=max(peak,rss)
    if time.monotonic()-started>600:reason='wall_limit'
    if rss>12*1024**3:reason='process_group_rss_limit'
    size=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) if OUT.exists() else 0
    if size>64*1024**2:reason='output_limit'
    if reason:stop(child);break
    time.sleep(.5)
   child.wait()
  assert child.returncode==0 and reason is None
  assert sha(fpath)==fh
  for n,h in F['source_sha256'].items():assert sha(R/n)==h
  complete=json.loads((OUT/'complete.json').read_text())
  assert complete['complete'] and complete['freeze_sha256']==fh
 except BaseException as e:
  reason=reason or repr(e)
 finally:
  if child is not None:stop(child)
  result=dict(complete=reason is None and child is not None and child.returncode==0,
   reason=reason,returncode=child.returncode if child else None,freeze_sha256=fh,
   elapsed_seconds=time.monotonic()-started,peak_group_rss_bytes=peak)
  if result['complete']:result['complete_sha256']=sha(OUT/'complete.json')
  atomic(D/'terminal.json',result);print(json.dumps(result),flush=True)
 assert result['complete'],'Failure preserved; never retry automatically'
if __name__=='__main__':main()
