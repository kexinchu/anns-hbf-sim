"""One predeclared126976-query ordinary bank fit; remote CPU only, no evaluation."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import socket,json,hashlib,subprocess,sys,time,resource,signal
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys01')
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');P=R/'t2i/bank_nested_scale_v1';D=P/'large_fit';assert not D.exists()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(16*1024**2):h.update(b)
 return h.hexdigest()
source=R/'baseline/bank_one_layout.py';base=R/'t2i/base_pca_control/base_local_pca.npy';manifest=P/'assembled/counter_input_manifest.json';m=json.loads(manifest.read_text());trace=Path(m['large_fit']['path'])
assert sha(trace)==m['large_fit']['sha256']
expected={Path(__file__):sha(__file__),source:'22e6f602e587a42ae0b372b36098bc1d2aa26608bc49573a5d054e6a1d27da20',base:'f518ced28bf31c4d6365e7737566e09750dc22cf52f0a918378786923a6d8e23',trace:m['large_fit']['sha256'],manifest:sha(manifest)}
def check():
 for p,h in expected.items():assert sha(p)==h
check();D.mkdir();(D/'manifest.json').write_text(json.dumps(dict(inputs={str(p):h for p,h in expected.items()},queries=126976,scope='Fixed large nested training set; original query-free PCA geometry; no selection or evaluation'),indent=2))
def limits():resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
out=D/'trainedbank.npy';start=time.monotonic()
with (D/'fit.log').open('x') as log:
 proc=subprocess.Popen(['/usr/bin/time','-v','-o',str(D/'resource.log'),sys.executable,str(source),'--layout',str(base),'--train',str(trace),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=limits);print('FIT_STARTED',proc.pid,flush=True)
 while proc.poll() is None:
  if time.monotonic()-start>1800 or sum(p.stat().st_size for p in D.iterdir() if p.is_file())>2*1024**3:
   os.killpg(proc.pid,signal.SIGKILL);proc.wait();raise RuntimeError('limit; no restart')
  time.sleep(1)
 assert proc.returncode==0
check();a=np.load(out);assert a.shape==(10000000,) and a.min()==0 and a.max()==1999999 and np.all(np.bincount(a,minlength=2000000)==5)
r=json.loads(out.with_suffix('.json').read_text());assert r['train_queries']==126976 and r['train_sha256']==expected[trace] and r['layout_sha256']==expected[base]
result=dict(complete=True,map_sha256=sha(out),mapper_report_sha256=sha(out.with_suffix('.json')),manifest_sha256=sha(D/'manifest.json'),elapsed_s=time.monotonic()-start,evaluated=False)
(D/'map_frozen.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
