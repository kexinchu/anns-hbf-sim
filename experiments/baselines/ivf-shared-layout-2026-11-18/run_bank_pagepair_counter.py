"""Single frozen remote descriptive counter; no layout fit or evaluation."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import socket,json,hashlib,subprocess,sys,time,resource,signal
from pathlib import Path
assert socket.gethostname().startswith('cloudsys01')
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');P=R/'t2i/bank_nested_scale_v1'
D=P/'pagepair_counter_v1';assert not D.exists()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
source=R/'bank_pagepair_exposure.py';expected='d474ec560e44c2f81e6e480c5135ee9d26c839cb9073178d179965340ddc2d9f'
assert sha(source)==expected
tiny=R/'t2i/bank_pagepair_selftest_v1/unit_result.json';t=json.loads(tiny.read_text());assert t['pass_'] and t['source_sha256']==expected
manifest=P/'assembled/counter_input_manifest.json';m=json.loads(manifest.read_text())
for p,h in m['inputs'].items():assert sha(p)==h
assert m['sizes']==[1024,8192,31744,126976]
native=json.loads((P/'native_complete.json').read_text());assert native['complete'] and sha(P/'native_manifest.json')==native['manifest_sha256']
assert m['policy_fingerprint']==sha(P/'native_manifest.json')
bindings={str(p):sha(p) for p in [Path(__file__),source,tiny,manifest,P/'native_complete.json']}
D.mkdir();(D/'launch_manifest.json').write_text(json.dumps(dict(inputs=bindings,limits=dict(threads=1,address_space_bytes=16*1024**3,wall_seconds=1800,output_bytes=4*1024**3),scope='One fixed descriptive exposure counter; no fit/evaluation or restart'),indent=2))
def limits():resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
out=D/'counter';assert not out.exists();start=time.monotonic()
with (D/'stdout.log').open('x') as stdout,(D/'stderr.log').open('x') as stderr:
 p=subprocess.Popen(['/usr/bin/time','-v','-o',str(D/'resource.log'),sys.executable,str(source),'--manifest',str(manifest),'--output',str(out)],stdout=stdout,stderr=stderr,start_new_session=True,preexec_fn=limits)
 (D/'process.json').write_text(json.dumps(dict(pid=p.pid,process_group=p.pid)));print('COUNTER_STARTED',p.pid,flush=True)
 reason=None
 while p.poll() is None:
  if time.monotonic()-start>1800:reason='wall limit'
  elif sum(x.stat().st_size for x in D.rglob('*') if x.is_file())>4*1024**3:reason='output limit'
  if reason:os.killpg(p.pid,signal.SIGKILL);p.wait();break
  time.sleep(1)
 if reason or p.returncode!=0:
  (D/'failed.json').write_text(json.dumps(dict(reason=reason,returncode=p.returncode)));raise RuntimeError('Preserved failure; no restart')
for path,h in bindings.items():assert sha(path)==h
s=json.loads((out/'summary.json').read_text());assert s['complete'] and s['source_sha256']==expected and s['manifest_sha256']==sha(manifest)
(D/'complete.json').write_text(json.dumps(dict(complete=True,summary_sha256=sha(out/'summary.json'),pair_sha256=s['pair_sha256'],elapsed_s=time.monotonic()-start,inputs=bindings),indent=2))
print('COMPLETE',str(out/'summary.json'),flush=True)
