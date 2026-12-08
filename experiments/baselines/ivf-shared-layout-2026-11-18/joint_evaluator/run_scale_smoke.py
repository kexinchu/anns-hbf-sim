"""Authorized bounded infrastructure smoke. No optimization or held-out input."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import socket,json,hashlib,subprocess,sys,time,resource,signal
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys01')
resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3));signal.alarm(900)
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');F=R/'joint_evaluator_review_v1';D=R/'joint_scale_smoke_v1'
assert not D.exists();D.mkdir()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
header=F/'joint_score.hpp';test=F/'test_joint_score.cpp'
assert sha(header)=='7e8b2b1410df8e0ab16c0216fe53f07016b471142256abe41b280b912d47a5b6'
assert sha(test)=='9eb2e3e9f834893513b7972ef949404d66b56a9f42dcaba26d0609a49bd66f97'
tiny=json.loads((F/'result.json').read_text());assert tiny['pass'] and tiny['exact_trial_state_snapshot_pass'] and tiny['invalid_constructor_guards_pass'] and tiny['trial_cases']==7655
source=Path(__file__).parent/'scale_smoke.cpp';train=R/'t2i/gpu_t2i_train_p256_r1024.npz';layout=R/'t2i/base_pca_control/base_local_pca_trainedbank.npy'
expected={header:sha(header),test:sha(test),source:sha(source),Path(__file__):sha(__file__),train:'e92f6ee15265f26b6422b2b202ffbbd782ada9fa12d08e8dbc65cd10f5c9f033',layout:'813babd98779d10050940980b9748c5629dd2147af7be2be08a9dc832358c966'}
for p,h in expected.items():assert sha(p)==h
start=time.monotonic();manifest=dict(pid=os.getpid(),sources={str(p):h for p,h in expected.items()},tiny_gate_sha256=sha(F/'result.json'),parameters=dict(seed=3819,trials=1000,compound_commit_indices=[0,333,999],inverse_after_each=True),limits=dict(threads=1,maximum_threads=4,address_space_bytes=8*1024**3,wall_seconds=900,max_new_bytes=2*1024**3),scope='Full train initialization and deterministic correctness/cost smoke only; no gain-based acceptance, no fit, no holdout, no optimized layout output')
(D/'manifest.json').write_text(json.dumps(manifest,indent=2));print('START',os.getpid(),flush=True)
ids=np.load(train)['ids'];page=np.load(layout)
assert ids.shape==(32768,1024) and ids.min()>=0 and ids.max()<10000000
for lo in range(0,32768,128):
 s=np.sort(ids[lo:lo+128],axis=1);assert np.all(s[:,1:]!=s[:,:-1])
assert page.shape==(10000000,) and np.all(np.bincount(page,minlength=2000000)==5)
ids.astype('<u4').tofile(D/'queries.u32');page.astype('<u4').tofile(D/'map.u32');del ids,page
compile_cmd=['g++','-O2','-std=c++17','-I'+str(F),str(source),'-o',str(D/'scale_smoke')]
# Copy driver into fresh directory so quoted include resolves only frozen header.
(D/'scale_smoke.cpp').write_bytes(source.read_bytes());compile_cmd[4]=str(D/'scale_smoke.cpp')
with (D/'compile.log').open('x') as log:subprocess.run(compile_cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
with (D/'run.log').open('x') as log:subprocess.run([str(D/'scale_smoke'),str(D/'map.u32'),str(D/'queries.u32')],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=max(1,880-(time.monotonic()-start)))
lines=(D/'run.log').read_text().splitlines();result=json.loads(lines[-1]);assert result['complete'] and result['evaluations']==1006 and result['full_recompute_checks']==8 and result['final_original_map_restored']
for p,h in expected.items():assert sha(p)==h
size=sum(p.stat().st_size for p in D.iterdir() if p.is_file());assert size<=2*1024**3
result.update(manifest_sha256=sha(D/'manifest.json'),binary_sha256=sha(D/'scale_smoke'),export_query_sha256=sha(D/'queries.u32'),export_map_sha256=sha(D/'map.u32'),total_wrapper_seconds=time.monotonic()-start,total_output_bytes=size,wrapper_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope=manifest['scope'])
(D/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
