"""Remote CPU ordinary-router auxiliary outputs; no GT or quality/model input."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import hashlib,json,socket,signal,resource,time
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,)*2);signal.alarm(120)
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');B=Path('/data/bigann1b-gate');O=R/'resident6'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
paths=[Path(__file__),R/'strong_policy_routed_features.py',O/'adaptive_policy_membership_v1/manifest.json',O/'adaptive_policy_routes_v1/routes.npz',B/'query.bin',B/'imi-centers.npz']
bindings={str(p):sha(p) for p in paths};m=json.loads(paths[2].read_text());route=np.load(paths[3]);ids=m['train_ids']+m['calibration_ids']+m['test_ids'];assert route['query_ids'].tolist()==ids
D=O/'adaptive_policy_routing_aux_v1';assert not D.exists();D.mkdir();start=time.monotonic()
centers=np.load(paths[-1])['centers'];norm=(centers**2).sum(2);q=np.memmap(B/'query.bin','u1','r',offset=8,shape=(10000,128));halves=[]
for i,qi in enumerate(ids):
 v=q[qi].astype('f4');ds=np.asarray([norm[h]-2*centers[h]@v[h*64:(h+1)*64] for h in (0,1)],dtype='f4')
 cells=np.argpartition((ds[0,:,None]+ds[1,None,:]).ravel(),316)[:317]
 assert np.array_equal(cells,route['probes'][i]);halves.append(ds)
with (D/'routing_aux.npz').open('xb') as f:
 np.savez(f,query_ids=np.asarray(ids),half_scores=np.asarray(halves));f.flush();os.fsync(f.fileno())
assert all(sha(p)==h for p,h in bindings.items())
result=dict(complete=True,query_units=len(ids),input_sha256=bindings,artifact_sha256=sha(D/'routing_aux.npz'),ordered_route_parity=len(ids),elapsed_seconds=time.monotonic()-start,scope='Deterministic ordinary routing output for frozen membership. No labels or policy fitting. Half-score generation is routing cost, not free end-to-end work.')
with (D/'complete.json').open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
print(json.dumps(result))
