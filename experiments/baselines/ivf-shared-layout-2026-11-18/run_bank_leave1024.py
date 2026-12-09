"""Frozen single ordinary bank fit. Evaluation is a separate postfreeze audit."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import socket,json,hashlib,subprocess,sys,time,resource,signal
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys01')
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');D=R/'t2i/bank_leave1024_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
 assert not p.exists();tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def limits():
 resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
 resource.setrlimit(resource.RLIMIT_FSIZE,(2*1024**3,2*1024**3))
source=R/'baseline/bank_one_layout.py';initial=R/'t2i/base_pca_control/base_local_pca.npy';train=R/'t2i/gpu_t2i_train_p256_r1024.npz';test=R/'t2i/gpu_t2i_test_p256_r1024_b128_candidates.npz'
expected={source:'22e6f602e587a42ae0b372b36098bc1d2aa26608bc49573a5d054e6a1d27da20',initial:'f518ced28bf31c4d6365e7737566e09750dc22cf52f0a918378786923a6d8e23',train:'e92f6ee15265f26b6422b2b202ffbbd782ada9fa12d08e8dbc65cd10f5c9f033',test:'b092035de1c0423f7f7201f1cfe7aa5a4c962501f7ac93ad22c17f60fbc14738'}
selfhash=sha(__file__)
def check():
 assert sha(__file__)==selfhash
 for p,h in expected.items():assert sha(p)==h
check();assert not D.exists();D.mkdir();start=time.monotonic()
z=np.load(train);ids=z['ids'];qid=z['query_ids'];assert ids.shape==(32768,1024) and qid.shape==(32768,)
assert len(np.unique(qid))==32768
hold=np.random.default_rng(20261123).choice(32768,1024,replace=False)
fit=np.setdiff1d(np.arange(32768),hold);reference=np.random.default_rng(20261124).choice(fit,1024,replace=False)
assert len(fit)==31744 and len(np.unique(hold))==1024 and not np.intersect1d(fit,hold).size
traces={}
for name,rows in [('fit31744',fit),('holdout1024',hold),('fit_reference1024',reference)]:
 p=D/(name+'.npz');np.savez_compressed(p,ids=ids[rows],source_rows=rows,query_ids=qid[rows]);traces[name]=dict(path=str(p),sha256=sha(p),row_indices=rows.tolist(),query_ids_sha256=hashlib.sha256(qid[rows].tobytes()).hexdigest())
manifest=dict(pid=os.getpid(),source_sha256=selfhash,input_hashes={str(p):h for p,h in expected.items()},seeds=dict(holdout=20261123,fit_reference=20261124),traces=traces,initial='base geometry only; no holdout-informed bank map',limits=dict(threads=1,address_space_bytes=8*1024**3,wall_seconds=900,output_bytes=2*1024**3),scope='One same-source ordinary bank fit diagnostic, no optimization selection or7952confirmation input')
atomic(D/'manifest.json',manifest);print('FROZEN',os.getpid(),str(D),flush=True)
out=D/'PCA_leave1024_trainedbank.npy'
command=['/usr/bin/time','-v','-o',str(D/'resource.log'),sys.executable,str(source),'--layout',str(initial),'--train',traces['fit31744']['path'],'--output',str(out)]
try:
 with (D/'fit.log').open('x') as log:
  proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits,start_new_session=True);fitstart=time.monotonic()
  atomic(D/'process.json',dict(timer_pid=proc.pid,process_group=proc.pid));print('FIT_STARTED',proc.pid,flush=True)
  while proc.poll() is None:
   if time.monotonic()-fitstart>900 or sum(p.stat().st_size for p in D.iterdir() if p.is_file())>2*1024**3:
    os.killpg(proc.pid,signal.SIGKILL);proc.wait();raise RuntimeError('resource limit')
   time.sleep(1)
  assert proc.returncode==0,proc.returncode
except Exception as e:
 atomic(D/'failed.json',dict(error=repr(e),scope='Preserved failure; no auto restart'));raise
check()
for t in traces.values():assert sha(t['path'])==t['sha256']
assert sum(p.stat().st_size for p in D.iterdir() if p.is_file())<=2*1024**3
mapping=np.load(out);assert mapping.shape==(10000000,) and mapping.min()==0 and mapping.max()==1999999 and np.all(np.bincount(mapping,minlength=2000000)==5)
report=json.loads(out.with_suffix('.json').read_text());assert report['train_queries']==31744 and report['train_sha256']==traces['fit31744']['sha256'] and report['layout_sha256']==expected[initial]
atomic(D/'map_frozen.json',dict(complete=True,manifest_sha256=sha(D/'manifest.json'),map_sha256=sha(out),mapper_report_sha256=sha(out.with_suffix('.json')),elapsed_seconds=time.monotonic()-start,heldout_evaluation_performed=False,public_test_evaluation_performed=False))
print('MAP_FROZEN',str(D/'map_frozen.json'),flush=True)
