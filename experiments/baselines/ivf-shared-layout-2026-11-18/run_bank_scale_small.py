"""Two predeclared nested ordinary bank fits, cloud01 CPU; no evaluation."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import socket,json,hashlib,subprocess,sys,time,resource,signal
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys01')
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');P=R/'t2i/bank_nested_scale_v1';D=P/'small_fits';assert not D.exists()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=R/'baseline/bank_one_layout.py';base=R/'t2i/base_pca_control/base_local_pca.npy';trace=R/'t2i/gpu_t2i_train_p256_r1024.npz'
expected={source:'22e6f602e587a42ae0b372b36098bc1d2aa26608bc49573a5d054e6a1d27da20',base:'f518ced28bf31c4d6365e7737566e09750dc22cf52f0a918378786923a6d8e23',trace:'e92f6ee15265f26b6422b2b202ffbbd782ada9fa12d08e8dbc65cd10f5c9f033'}
selfhash=sha(__file__)
def check():
 assert sha(__file__)==selfhash
 for p,h in expected.items():assert sha(p)==h
check();prep=json.loads((P/'preparation_manifest.json').read_text());assert prep['complete'] and sha(P/'nested_membership.npz')==prep['membership_sha256']
expected[P/'preparation_manifest.json']=sha(P/'preparation_manifest.json');expected[P/'nested_membership.npz']=prep['membership_sha256']
member=np.load(P/'nested_membership.npz');fit=member['eligible_fit_rows'];expectedorder=np.random.default_rng(20261126).permutation(fit);assert np.array_equal(expectedorder,member['shuffled_fit_rows'])
D.mkdir();z=np.load(trace);summary={}
def limits():resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
for n in [1024,8192]:
 check();A=D/str(n);A.mkdir();rows=member['small'+str(n)];assert np.array_equal(rows,expectedorder[:n])
 inp=A/'fit_trace.npz';np.savez_compressed(inp,ids=z['ids'][rows],source_rows=rows,query_ids=z['query_ids'][rows]);ih=sha(inp)
 manifest=dict(source_sha256=selfhash,inputs={str(p):h for p,h in expected.items()},preparation_manifest_sha256=sha(P/'preparation_manifest.json'),membership_sha256=prep['membership_sha256'],fit_trace_sha256=ih,queries=n,seed=20261126,initial='query-free PCA geometry',scope='Fixed nested ordinary bank fit; no evaluation/selection')
 (A/'manifest.json').write_text(json.dumps(manifest,indent=2));out=A/'trainedbank.npy';start=time.monotonic()
 with (A/'fit.log').open('x') as log:
  proc=subprocess.Popen(['/usr/bin/time','-v','-o',str(A/'resource.log'),sys.executable,str(source),'--layout',str(base),'--train',str(inp),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=limits);print('FIT_STARTED',n,proc.pid,flush=True)
  while proc.poll() is None:
   if time.monotonic()-start>1800 or sum(p.stat().st_size for p in A.iterdir() if p.is_file())>2*1024**3:
    os.killpg(proc.pid,signal.SIGKILL);proc.wait();raise RuntimeError('limit; no restart')
   time.sleep(1)
  assert proc.returncode==0
 check();assert sha(inp)==ih;m=np.load(out);assert m.shape==(10000000,) and m.max()==1999999 and m.min()==0 and np.all(np.bincount(m,minlength=2000000)==5)
 r=json.loads(out.with_suffix('.json').read_text());assert r['train_queries']==n and r['train_sha256']==ih and r['layout_sha256']==expected[base]
 result=dict(complete=True,map_sha256=sha(out),mapper_report_sha256=sha(out.with_suffix('.json')),manifest_sha256=sha(A/'manifest.json'),elapsed_s=time.monotonic()-start,evaluated=False)
 (A/'map_frozen.json').write_text(json.dumps(result,indent=2));summary[str(n)]=result;print('MAP_FROZEN',n,flush=True)
(D/'summary.json').write_text(json.dumps(dict(complete=True,arms=summary,scope='Only1024/8192 fits;31744 reused;126976 not claimed here'),indent=2))
