"""Authorized remote GPU1 offline sequence with tiny persistence gate first."""
import os,json,hashlib,socket,subprocess,time,signal
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys01'
root=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203')
binroot=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03/native-bridge')
run=root/'native-build-001';run.mkdir(exist_ok=False)
manifest=json.loads((root/'dataset32m_manifest.json').read_text())
half=json.loads((root/'fp16_32m_roundtrip.json').read_text())
assert manifest['complete'] and half['complete'] and half['full_roundtrip_exact'] and half['source_sha256']==manifest['base_sha256']
assert manifest['rows']==half['rows']==32000000
site=root/'cuvs2610/lib/python3.13/site-packages'
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
env['LD_LIBRARY_PATH']=':'.join(str(site/p) for p in ['libcuvs/lib64','librmm/lib64','libkvikio/lib64','rapids_logger/lib64'])+':/usr/local/cuda/lib64'
uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
def foreign(allowed=None):
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 return [r for r in rows if r.split(',')[0].strip()==uuid and int(r.split(',')[1])!=allowed]
identity={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [binroot/'offline_builder',binroot/'reconstruct_tiny',binroot/'offline_builder.cpp',binroot/'reconstruct_tiny.cpp',root/'dataset32m_manifest.json',root/'fp16_32m_roundtrip.json']}
(run/'identity.json').write_text(json.dumps(identity,indent=2))
def step(name,args):
 for _ in range(30):
  assert not foreign(),('GPU1 busy before phase',name,foreign());time.sleep(2)
 log=run/(name+'.log');print('START',name,flush=True);start=time.time()
 with log.open('xb') as f:
  p=subprocess.Popen([str(x) for x in args],env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  (run/(name+'.pid')).write_text(str(p.pid))
  while p.poll() is None:
   time.sleep(2)
   if foreign(p.pid):
    os.killpg(p.pid,signal.SIGTERM);p.wait();raise RuntimeError(('foreign context interrupted own phase',name))
  result=dict(phase=name,exit_code=p.returncode,seconds=time.time()-start,args=[str(x) for x in args]);(run/(name+'.status.json')).write_text(json.dumps(result,indent=2));print('DONE',name,p.returncode,flush=True)
  assert p.returncode==0,(name,log)
def build(name,mode,n):
 step(name,[binroot/'offline_builder',mode,half['output'],run/name,n,32,64,4096,'authorized_offline'])
build('tiny_graph','graph',65536)
build('tiny_pq','pq',65536)
step('tiny_reconstruct',[binroot/'reconstruct_tiny',run/'tiny_graph',run/'tiny_pq',manifest['query_path'],'authorized_tiny'])
assert '"complete":true' in (run/'tiny_reconstruct.log').read_text()
(run/'tiny_gate.json').write_text(json.dumps(dict(complete=True,scope='byte-exact exported matrices and official native reconstruction/search; not quality eligibility'),indent=2))
build('graph32','graph',32000000)
build('pq64','pq',32000000)
(run/'complete.json').write_text(json.dumps(dict(complete=True,scope='offline construction only; serving budget and independent recall not yet validated'),indent=2))
