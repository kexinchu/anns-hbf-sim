"""CPU-only development feature correction; no test vectors or labels read."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import json,hashlib,socket,time,resource
from pathlib import Path
import numpy as np
from strong_policy_routed_features import geometry_features
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def main():
 assert socket.gethostname()=='kexin-server';resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,)*2)
 membership=O/'adaptive_policy_membership_v1/manifest.json';m=load(membership);assert sha(membership)=='eed39e9412a3d883017d6f8da817aaac338afb5a3e5cceae5b5e6f83868f952b'
 gpu=O/'strong_policy_development_extract_v1/complete.json';g=load(gpu);assert g['complete'];ids=m['train_ids']+m['calibration_ids'];assert ids==g['query_ids']
 old=gpu.parent/'features.npz';assert sha(old)==g['features_sha256'];aux=O/'adaptive_policy_routing_aux_v1/routing_aux.npz';routes=O/'adaptive_policy_routes_v1/routes.npz'
 paths=[Path(__file__),membership,gpu,old,aux,routes,B/'query.bin',R/'strong_policy_routed_features.py',R/'strong_policy_features.py'];bindings={str(p):sha(p) for p in paths}
 D=O/'adaptive_policy_routed_development_features_v1';assert not D.exists();D.mkdir();(D/'inputs.json').write_text(json.dumps(bindings,indent=2))
 z=np.load(old);assert z['query_ids'].tolist()==ids;X=z['X'].copy();assert X.shape==(384,143);original=X.copy();a=np.load(aux);routes=np.load(routes);ai={int(q):i for i,q in enumerate(a['query_ids'])};ri={int(q):i for i,q in enumerate(routes['query_ids'])};timings=[]
 with (B/'query.bin').open('rb') as f:
  for row,qi in enumerate(ids):
   f.seek(8+128*qi);q=np.frombuffer(f.read(128),'u1').astype('f4');assert np.array_equal(q,X[row,:128]);cells=routes['probes'][ri[qi]].astype('i8');half=a['half_scores'][ai[qi]]
   # Legal auxiliary scores must reconstruct the frozen ordered route.
   assert np.array_equal(np.argpartition((half[0,:,None]+half[1,None,:]).ravel(),316)[:317],cells)
   start=time.perf_counter_ns();X[row,128:139]=geometry_features(q,cells,half);timings.append((time.perf_counter_ns()-start)/1000)
 assert np.array_equal(X[:,:128],original[:,:128]) and np.array_equal(X[:,139:],original[:,139:])
 assert all(sha(p)==h for p,h in bindings.items())
 dest=D/'features.npz';np.savez(dest,query_ids=np.array(ids),X=X)
 out=dict(complete=True,query_ids=ids,features_path=str(dest),features_sha256=sha(dest),input_sha256=bindings,changed_columns=[128,139],unchanged_columns_exact=True,old_features_sha256=g['features_sha256'],scope='Development only; same GPU runtime features/candidates, router-reuse geometry correction',geometry_helper_diagnostic_us=timings)
 (D/'complete.json').write_text(json.dumps(out,indent=2));print(json.dumps(dict(complete=True,path=str(D/'complete.json'),sha256=sha(D/'complete.json'))))
if __name__=='__main__':main()
