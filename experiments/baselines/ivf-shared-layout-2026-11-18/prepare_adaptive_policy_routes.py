import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import socket,json,hashlib,time,resource
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,)*2)
R=Path('/home/kexin/ivf-shared-layout-2026-11-18'); B=Path('/data/bigann1b-gate');D=R/'resident6/adaptive_policy_routes_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
mp=R/'resident6/adaptive_policy_membership_v1/manifest.json';old=R/'resident6/validation2000_routes.npz'
paths=[Path(__file__),mp,old,B/'query.bin',B/'imi-centers.npz',B/'imi-layout.npz',R/'audit_routed_sizes.py'];bindings={str(p):sha(p) for p in paths}
m=json.loads(mp.read_text());qids=m['train_ids']+m['calibration_ids']+m['test_ids'];assert len(qids)==len(set(qids))==896
assert not D.exists();D.mkdir();(D/'frozen_inputs.json').write_text(json.dumps(bindings,indent=2))
coarse=np.load(B/'imi-centers.npz')['centers'];norm=(coarse**2).sum(2);counts=np.load(B/'imi-layout.npz')['counts'];q=np.memmap(B/'query.bin','u1','r',offset=8,shape=(10000,128));prior=np.load(old);t=time.monotonic()
def route(qi):
 v=q[qi].astype('f4');ds=[norm[h]-2*coarse[h]@v[h*64:(h+1)*64] for h in (0,1)];d=(ds[0][:,None]+ds[1][None,:]).ravel();return np.argpartition(d,316)[:317].astype('i4')
for i,qi in enumerate(prior['query_ids']):
 assert time.monotonic()-t<110
 assert np.array_equal(route(int(qi)),prior['probes'][i]),int(qi)
probes=np.array([route(i) for i in qids]);sizes=np.array([counts[c].sum() for c in probes],dtype='i8');p=D/'routes.npz';np.savez(p,query_ids=np.array(qids),probes=probes,sizes=sizes)
assert all(sha(p)==h for p,h in bindings.items())
z=dict(complete=True,query_units=896,old_ordered_route_parity=2000,routes_sha256=sha(p),input_sha256=bindings,elapsed_seconds=time.monotonic()-t,scope='Frozen legacy NumPy argpartition317 order; no GT or quality; cached artifact is not free online routing')
(D/'complete.json').write_text(json.dumps(z,indent=2));print(json.dumps(z))
