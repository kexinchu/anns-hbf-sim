"""One authorized ordinary bank refit, unchanged mapper, remote CPU only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import hashlib,json,socket,subprocess,sys,time
from pathlib import Path
assert socket.gethostname().startswith('cloudsys01')
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');D=R/'t2i/t_bank_refit_v1'
assert not D.exists();D.mkdir()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=R/'baseline/bank_one_layout.py';layout=R/'t2i/matched_optimizer_control_v1/T.npy';train=R/'t2i/gpu_t2i_train_p256_r1024.npz'
expected={source:'22e6f602e587a42ae0b372b36098bc1d2aa26608bc49573a5d054e6a1d27da20',layout:'943815119e35e6f88f4ca6e4cef7ac047342b84a6eabfad4dd9e11454cd170be',train:'e92f6ee15265f26b6422b2b202ffbbd782ada9fa12d08e8dbc65cd10f5c9f033'}
for p,h in expected.items():assert sha(p)==h
manifest=dict(pid=os.getpid(),start_unix=time.time(),source_sha256=sha(__file__),input_hashes={str(p):h for p,h in expected.items()},fit_scope='one unchanged ordinary train-only bank mapper on frozen T1024 page grouping; all32768train for bank placement; no test/freshconfirmation in fit',selection='none; preserve oldT and refit as diagnostic only')
(D/'manifest.json').write_text(json.dumps(manifest,indent=2));print('START',os.getpid(),flush=True)
out=D/'T_trainedbank.npy'
with (D/'fit.log').open('x') as log:subprocess.run([sys.executable,str(source),'--layout',str(layout),'--train',str(train),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,check=True)
for p,h in expected.items():assert sha(p)==h
assert sha(__file__)==manifest['source_sha256']
(D/'complete.json').write_text(json.dumps(dict(complete=True,manifest_sha256=sha(D/'manifest.json'),output_sha256=sha(out),mapper_report_sha256=sha(out.with_suffix('.json')),elapsed_seconds=time.time()-manifest['start_unix'],scope=manifest['fit_scope']),indent=2));print('COMPLETE',str(D),flush=True)
