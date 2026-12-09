"""SOURCE ONLY hard single-attempt watchdog for geometry-order7B code build."""
import argparse,hashlib,json,os,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident7';D=O/'geometry_codes_watchdog_v1';OUT=O/'geometry_codes_v1';deadline=None

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):
   if deadline is not None and time.monotonic()>deadline:raise TimeoutError('wall during readback')
   h.update(b)
 return h.hexdigest()
def atomic(p,x):
 t=p.with_suffix('.tmp')
 with t.open('x') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p);fd=os.open(p.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
def kill(child):
 if child is None:return
 if child.poll() is None:
  try:os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError:pass
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:
   try:os.killpg(child.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   child.wait()
 else:child.wait()
p=argparse.ArgumentParser();p.add_argument('--freeze',required=True);args=p.parse_args();fp=Path(args.freeze);F=json.loads(fp.read_text());fh=sha(fp)
assert F['authorized_build7'] is True and F['wall_seconds']==21600 and F['threads']==4 and F['memory_bytes']==4*1024**3 and F['output_bytes']==8_000_000_000
for n,h in F['sources'].items():assert sha(R/n)==h
assert not D.exists() and not OUT.exists();D.mkdir();start=time.monotonic();deadline=start+21600;child=None;reason=None;detail=None;bindings={};peak=0

def interrupted(signum,frame):raise RuntimeError(f'watchdog interrupted {signum}')
for s in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(s,interrupted)
try:
 mem={k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())};assert mem['MemAvailable']>=6*1024**3
 with (D/'stdout.log').open('x') as log:
  child=subprocess.Popen([sys.executable,'-u',str(R/'build_geometry_pq7.py'),'--freeze',str(fp)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  atomic(D/'process.json',dict(pid=child.pid,pgid=child.pid,wrapper_pid=os.getpid(),freeze_sha256=fh,mem_available_at_launch=mem['MemAvailable']))
  while child.poll() is None:
   if time.monotonic()>deadline:raise TimeoutError('wall limit')
   try:
    lines=[x for x in Path(f'/proc/{child.pid}/status').read_text().splitlines() if x.startswith('VmRSS:')]
    if lines:
     rss=int(lines[0].split()[1])*1024;peak=max(peak,rss)
     if rss>F['memory_bytes']:raise RuntimeError('RSS limit')
   except FileNotFoundError:pass
   if OUT.exists() and sum(x.stat().st_size for x in OUT.rglob('*') if x.is_file())>F['output_bytes']:raise RuntimeError('output limit')
   time.sleep(1)
  assert child.wait()==0
 c=json.loads((OUT/'complete.json').read_text());assert c['complete'] and c['vectors']==1000000000 and c['output_code_bytes']==7000000000 and c['freeze_sha256']==fh
 assert set(c['output_sha256'])=={'codes7_file0.bin','codes7_file1.bin'}
 for n,h in c['output_sha256'].items():assert sha(OUT/n)==h
 for n,k in [('contract.json','contract_sha256'),('index.npz','index_sha256'),('chunks.jsonl','journal_sha256')]:assert sha(OUT/n)==c[k]
 assert sha(fp)==fh
 for n,h in F['sources'].items():assert sha(R/n)==h
 bindings=dict(complete_sha256=sha(OUT/'complete.json'),output_sha256=c['output_sha256'])
except BaseException as e:reason=f'{type(e).__name__}: {e}';detail=traceback.format_exc()
finally:
 for s in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(s,signal.SIG_IGN)
 kill(child);atomic(D/'terminal.json',dict(complete=reason is None,returncode=None if child is None else child.returncode,reason=reason,traceback=detail,elapsed_seconds=time.monotonic()-start,peak_child_rss_bytes=peak,freeze_sha256=fh,bindings=bindings))
assert reason is None,'Failure preserved; no retry'
print('COMPLETE',flush=True)
