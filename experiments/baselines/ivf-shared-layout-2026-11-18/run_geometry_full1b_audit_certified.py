"""Separate once-only audit runner; never edits frozen auditor or rewrite sources."""
import argparse,hashlib,json,os,resource,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';D=O/'geometry_full1b_v1';W=O/'geometry_full1b_audit_wrapper_v1'
AUDITOR_SHA='7db05b21c7275c42ea14eedccdbeea1beeea63e64f665fc14f9809695b0dda02'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def snapshot(paths):
 out={}
 for p in paths:
  s=p.stat();out[str(p)]=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
 return out
def atomic(p,x):
 t=p.with_suffix('.tmp')
 with t.open('x') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p);fd=os.open(p.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
def limits():
 resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3));resource.setrlimit(resource.RLIMIT_CPU,(7200,7200))
def stop(child):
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
ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True);args=ap.parse_args();fp=Path(args.freeze);F=load(fp);fh=sha(fp)
assert F['authorized_audit_wrapper'] is True and F['wall_seconds']==7200 and F['memory_bytes']==16*1024**3
selfhash=sha(Path(__file__));assert F['wrapper_sha256']==selfhash
auditor=R/'audit_geometry_full1b.py';assert sha(auditor)==F['auditor_sha256']==AUDITOR_SHA
af=Path(F['audit_freeze']);afh=sha(af);assert afh==F['audit_freeze_sha256'];AF=load(af)
assert AF['authorized_audit'] is True and AF['source_sha256']==AUDITOR_SHA
assert AF['wall_seconds']==7200 and AF['memory_bytes']==16*1024**3 and AF['sample_payload_cap_bytes']==2*1024**3
terminal=O/'geometry_full1b_watchdog_v1/terminal.json';t=load(terminal)
assert t['complete'] is True and t['returncode']==0 and t['reason'] is None
assert all(not Path(f'/proc/{pid}').exists() for pid in (955348,955349))
complete=D/'complete.json';ch=sha(complete);c=load(complete);assert c['complete'] is True and ch==t['bindings']['complete_sha256']
assert c['output_sha256']==t['bindings']['output_sha256']
paths=[D/n for n in ['raw_file0.bin','raw_file1.bin','codes6_file0.bin','codes6_file1.bin','inverse.u32']]
assert set(c['output_sha256'])=={p.name for p in paths}
before=snapshot(paths);assert not W.exists() and not (D/'independent_audit_v1').exists();W.mkdir()
atomic(W/'before.json',dict(complete_sha256=ch,output_sha256=c['output_sha256'],strongstats=before,wrapper_freeze_sha256=fh,audit_freeze_sha256=afh))
child=None;reason=None;detail=None;start=time.monotonic();certificate=None
def interrupted(signum,frame):raise RuntimeError(f'wrapper signal {signum}')
for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,interrupted)
try:
 with (W/'stdout.log').open('x') as log:
  child=subprocess.Popen([sys.executable,'-u',str(auditor),'--freeze',str(af)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=limits,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
  atomic(W/'process.json',dict(wrapper_pid=os.getpid(),pid=child.pid,process_group=child.pid,wall_seconds=7200,memory_bytes=16*1024**3,wrapper_freeze_sha256=fh))
  print('CHILD_STARTED',child.pid,flush=True)
  while child.poll() is None:
   if time.monotonic()-start>7200:raise TimeoutError('audit wall limit')
   try:
    rss=[x for x in Path(f'/proc/{child.pid}/status').read_text().splitlines() if x.startswith('VmRSS:')]
    if rss and int(rss[0].split()[1])*1024>16*1024**3:raise RuntimeError('audit RSS limit')
   except FileNotFoundError:pass
   time.sleep(1)
  assert child.wait()==0,'auditor failed'
 summary=D/'independent_audit_v1/summary.json';s=load(summary)
 assert s['complete'] is True and s['rewrite_complete_sha256']==ch and s['audit_freeze_sha256']==afh and s['source_sha256']==AUDITOR_SHA
 assert all(s[k] for k in ['global_output_hashes_verified','all_cell_inverse_bijections_offsets','all_cached_inverse_matches','all_padding_zero'])
 after=snapshot(paths);assert after==before and sha(complete)==ch
 assert sha(fp)==fh and sha(af)==afh and sha(auditor)==AUDITOR_SHA and sha(Path(__file__))==selfhash
 certificate=dict(complete=True,summary_path=str(summary),audit_summary_sha256=sha(summary),rewrite_complete_sha256=ch,output_sha256=c['output_sha256'],output_stats=after,before_after_equal=True,returncode=0,before_snapshot_sha256=sha(W/'before.json'),auditor_source_sha256=AUDITOR_SHA,wrapper_sha256=selfhash,wrapper_freeze_sha256=fh,audit_freeze_sha256=afh,scope='Auditor streamed and verified full output hashes; wrapper confirms same inode/device/size/mtime/ctime before and after audit. Native consumer must verify certificate chain and current strongstats before/after use. This avoids repeated raw-file hashing only under immutable trusted-filesystem provenance, not adversarial content authentication.')
except BaseException as exc:reason=f'{type(exc).__name__}: {exc}';detail=traceback.format_exc()
finally:
 for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,signal.SIG_IGN)
 stop(child)
 atomic(W/'terminal.json',dict(complete=reason is None,returncode=None if child is None else child.returncode,reason=reason,traceback=detail,elapsed_s=time.monotonic()-start,wrapper_freeze_sha256=fh,certificate_pending=certificate is not None))
if reason is None:
 certificate['wrapper_terminal_sha256']=sha(W/'terminal.json');atomic(W/'certificate.json',certificate);print('COMPLETE',flush=True)
assert reason is None,'Failure preserved; no restart'
