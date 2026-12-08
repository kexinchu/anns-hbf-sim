"""One-shot outer wall/RSS/output watchdog. No restart or GPU context."""
import argparse,hashlib,json,os,signal,socket,subprocess,sys,time
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');D=R/'resident6/native_training1917_watchdog_v1'
p=argparse.ArgumentParser();p.add_argument('--freeze',required=True);a=p.parse_args();freeze=Path(a.freeze)
F=json.loads(freeze.read_text());assert F['authorized'] is True
for name in ['run_native6_training.py','extract_native6_training.py']:
 assert hashlib.sha256((R/name).read_bytes()).hexdigest()==F['source_sha256'][name]
assert not D.exists();D.mkdir();start=time.monotonic();reason=None
with (D/'stdout.log').open('x') as log:
 child=subprocess.Popen([sys.executable,'-u',str(R/'extract_native6_training.py'),'--freeze',str(freeze)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 (D/'process.json').write_text(json.dumps(dict(pid=child.pid,process_group=child.pid,wall_limit_seconds=1800,host_rss_limit_bytes=12*1024**3,output_limit_bytes=2*1024**3)))
 print('CHILD_STARTED',child.pid,flush=True)
 while child.poll() is None:
  if time.monotonic()-start>1800:reason='hard outer wall timeout'
  status=Path(f'/proc/{child.pid}/status')
  try:lines=status.read_text().splitlines()
  except FileNotFoundError:lines=[]
  v=[x for x in lines if x.startswith('VmRSS:')]
  if v and int(v[0].split()[1])*1024>12*1024**3:reason='outer RSS limit'
  output=R/'resident6/native_training1917_v1'
  if output.exists() and sum(x.stat().st_size for x in output.rglob('*') if x.is_file())>2*1024**3:reason='outer output limit'
  if reason:
   try:os.killpg(child.pid,signal.SIGTERM)
   except ProcessLookupError:pass
   try:child.wait(timeout=10)
   except subprocess.TimeoutExpired:
    try:os.killpg(child.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    child.wait()
   break
  time.sleep(.5)
result=dict(returncode=child.returncode,reason=reason,elapsed_s=time.monotonic()-start,complete=child.returncode==0 and reason is None)
(D/'terminal.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
assert result['complete'],'Failure preserved; no automatic restart'
