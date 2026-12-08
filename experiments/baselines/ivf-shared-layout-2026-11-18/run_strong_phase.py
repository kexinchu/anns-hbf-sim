"""Single remote phase with wall, process-group RSS and output caps; no retry."""
import argparse,hashlib,json,os,signal,socket,subprocess,sys,time
from pathlib import Path
R=Path('/home/kexin/ivf-shared-layout-2026-11-18')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 t=Path(str(p)+'.tmp')
 with t.open('w') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p)
def stop(p):
 if p is None or p.poll() is not None:return
 try:os.killpg(p.pid,signal.SIGTERM)
 except ProcessLookupError:return
 try:p.wait(timeout=10)
 except subprocess.TimeoutExpired:
  try:os.killpg(p.pid,signal.SIGKILL)
  except ProcessLookupError:pass
  p.wait()
def main():
 assert socket.gethostname()=='kexin-server'
 ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True);a=ap.parse_args();fp=Path(a.freeze);F=json.loads(fp.read_text());fh=sha(fp)
 assert F['authorized'];entry=F['entrypoint'];assert entry in ('extract_strong_policy_candidates.py','audit_strong_policy_candidates.py','serve_strong_policy.py')
 assert sha(__file__)==F['watchdog_sha256']
 D=Path(F['watchdog_dir']);out=Path(F['output']);assert not D.exists() and not out.exists();D.mkdir()
 limits=F['limits'];p=None;error=None;start=time.monotonic();peak=0
 def interrupted(sig,frame):raise RuntimeError('watchdog signal '+str(sig))
 for sig in (signal.SIGHUP,signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
 try:
  with (D/'stdout.log').open('x') as log:
   p=subprocess.Popen([sys.executable,'-u',str(R/entry),'--freeze',str(fp)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   save(D/'process.json',dict(pid=p.pid,pgid=p.pid,freeze_sha256=fh,entrypoint=entry))
   print('STARTED',p.pid,flush=True)
   while p.poll() is None:
    rss=0
    for f in Path('/proc').glob('[0-9]*/stat'):
     try:
      s=f.read_text();x=s[s.rfind(')')+2:].split()
      if int(x[2])==p.pid:rss+=int(x[21])*os.sysconf('SC_PAGE_SIZE')
     except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    peak=max(peak,rss)
    assert time.monotonic()-start<=limits['wall_seconds'],'wall cap'
    assert rss<=limits['memory_bytes'],'RSS cap'
    assert sum(f.stat().st_size for f in out.rglob('*') if f.is_file())<=limits['output_bytes'],'output cap'
    time.sleep(.5)
   assert p.returncode==0,p.returncode
  assert sha(fp)==fh
  c=json.loads((out/'complete.json').read_text());assert c['complete'] and c['freeze_sha256']==fh
 except BaseException as e:error=repr(e)
 finally:
  stop(p);result=dict(complete=error is None,error=error,returncode=p.returncode if p else None,freeze_sha256=fh,peak_group_rss_bytes=peak,elapsed_s=time.monotonic()-start)
  if error is None:result['complete_sha256']=sha(out/'complete.json')
  save(D/'terminal.json',result);print(json.dumps(result),flush=True)
 assert error is None,'Failure preserved; no automatic retry'
if __name__=='__main__':main()
