"""One-shot full1B watchdog; durable failure terminal, no resume."""
import argparse,hashlib,json,os,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');D=R/'resident6/geometry_full1b_watchdog_v1';OUT=R/'resident6/geometry_full1b_v1'
deadline=None;hash_read_bytes=0
def sha(p):
 global hash_read_bytes
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):
   if deadline is not None and time.monotonic()>deadline:raise TimeoutError('hard wall limit during binding')
   h.update(b);hash_read_bytes+=len(b)
 return h.hexdigest()
def atomic(p,x):
 t=p.with_suffix('.tmp')
 with t.open('x') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p);fd=os.open(p.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
def terminate(p):
 if p is None:return
 if p.poll() is None:
  try:os.killpg(p.pid,signal.SIGTERM)
  except ProcessLookupError:pass
  try:p.wait(timeout=10)
  except subprocess.TimeoutExpired:
   try:os.killpg(p.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   p.wait()
 else:p.wait()
p=argparse.ArgumentParser();p.add_argument('--freeze',required=True);a=p.parse_args();freeze=Path(a.freeze);F=json.loads(freeze.read_text());freeze_hash=sha(freeze)
assert F['authorized_rewrite'] is True and F['wall_seconds']==21600
for name in ['run_geometry_full1b.py','rewrite_geometry_full1b.py']:assert sha(R/name)==F['source_sha256'][name]
assert not D.exists() and not OUT.exists();D.mkdir();start=time.monotonic();deadline=start+21600;child=None;reason=None;detail=None;bindings={}
def interrupted(signum,frame):raise RuntimeError(f'watchdog signal {signum}')
for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,interrupted)
try:
 mem={k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
 assert mem['MemAvailable']>=18*1024**3,'MemAvailable below18GiB; no launch'
 with (D/'stdout.log').open('x') as log:
  child=subprocess.Popen([sys.executable,'-u',str(R/'rewrite_geometry_full1b.py'),'--freeze',str(freeze)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  atomic(D/'process.json',dict(pid=child.pid,process_group=child.pid,freeze_sha256=freeze_hash,mem_available_at_launch=mem['MemAvailable'],wall_seconds=21600,rss_bytes=16*1024**3,output_bytes=200_000_000_000))
  print('CHILD_STARTED',child.pid,flush=True)
  while child.poll() is None:
   if time.monotonic()>deadline:raise TimeoutError('hard wall limit')
   try:
    lines=[x for x in Path(f'/proc/{child.pid}/status').read_text().splitlines() if x.startswith('VmRSS:')]
    if lines and int(lines[0].split()[1])*1024>16*1024**3:raise RuntimeError('RSS limit')
   except FileNotFoundError:pass
   if OUT.exists() and sum(x.stat().st_size for x in OUT.rglob('*') if x.is_file())>200_000_000_000:raise RuntimeError('output limit')
   time.sleep(1)
  assert child.wait()==0,'worker nonzero exit'
 assert sha(freeze)==freeze_hash,'freeze changed'
 contract=json.loads((OUT/'contract.json').read_text());complete=json.loads((OUT/'complete.json').read_text())
 assert contract['freeze_sha256']==freeze_hash and complete['complete'] is True and complete['vectors']==1000000000
 assert complete['contract_sha256']==sha(OUT/'contract.json') and complete['all_original_ids_exact_once'] is True
 required={'raw_file0.bin','raw_file1.bin','codes6_file0.bin','codes6_file1.bin','inverse.u32'}
 assert set(complete['output_sha256'])==required
 # Charged additional readback, not part of worker loop time.
 for name,h in complete['output_sha256'].items():assert sha(OUT/name)==h,'output hash binding failed'
 for key,name in [('index_sha256','index.npz'),('journal_sha256','cells.jsonl')]:assert sha(OUT/name)==complete[key]
 for name,h in F['source_sha256'].items():assert sha(R/name)==h,'source changed during readback'
 assert sha(freeze)==freeze_hash
 bindings=dict(complete_sha256=sha(OUT/'complete.json'),contract_sha256=sha(OUT/'contract.json'),output_sha256=complete['output_sha256'])
except BaseException as exc:
 reason=f'{type(exc).__name__}: {exc}';detail=traceback.format_exc()
finally:
 for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,signal.SIG_IGN)
 terminate(child)
 result=dict(complete=reason is None,returncode=None if child is None else child.returncode,reason=reason,traceback=detail,elapsed_s=time.monotonic()-start,freeze_sha256=freeze_hash,hash_verification_read_bytes=hash_read_bytes,bindings=bindings)
 atomic(D/'terminal.json',result);print(json.dumps(result),flush=True)
assert result['complete'],'Failure preserved; no automatic restart'
