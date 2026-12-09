"""One-shot CPU construction watchdog, no GPU, no automatic restart."""
import argparse,hashlib,json,os,signal,socket,subprocess,sys,time
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');D=R/'resident6/geometry_native1917_watchdog_v1'
p=argparse.ArgumentParser();p.add_argument('--freeze',required=True);a=p.parse_args();freeze=Path(a.freeze);F=json.loads(freeze.read_text())
assert F['authorized_construction'] is True and F['wall_seconds']==21600
for name in ['run_geometry_construction.py','build_geometry_native1917.py']:
 assert hashlib.sha256((R/name).read_bytes()).hexdigest()==F['source_sha256'][name]
assert not D.exists();D.mkdir();start=time.monotonic();reason=None
with (D/'stdout.log').open('x') as log:
 child=subprocess.Popen([sys.executable,'-u',str(R/'build_geometry_native1917.py'),'--freeze',str(freeze)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 (D/'process.json').write_text(json.dumps(dict(pid=child.pid,process_group=child.pid,wall_seconds=21600,rss_bytes=16*1024**3,output_bytes=32*1024**3)))
 print('CHILD_STARTED',child.pid,flush=True)
 while child.poll() is None:
  if time.monotonic()-start>21600:reason='hard wall limit'
  try:
   v=[x for x in Path(f'/proc/{child.pid}/status').read_text().splitlines() if x.startswith('VmRSS:')]
   if v and int(v[0].split()[1])*1024>16*1024**3:reason='RSS limit'
  except FileNotFoundError:pass
  output=R/'resident6/geometry_native1917_v1/construction'
  if output.exists() and sum(x.stat().st_size for x in output.rglob('*') if x.is_file())>32*1024**3:reason='output limit'
  if reason:
   try:os.killpg(child.pid,signal.SIGTERM)
   except ProcessLookupError:pass
   try:child.wait(timeout=10)
   except subprocess.TimeoutExpired:
    try:os.killpg(child.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    child.wait()
   break
  time.sleep(1)
result=dict(returncode=child.returncode,reason=reason,elapsed_s=time.monotonic()-start,complete=child.returncode==0 and reason is None)
(D/'terminal.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
assert result['complete'],'Failure preserved; no automatic restart'
