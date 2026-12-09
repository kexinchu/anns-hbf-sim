import numpy as np,json,struct,hashlib,time
from pathlib import Path
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18/refine_inputs');O=Path('inputs');O.mkdir(exist_ok=True)
p=Path('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin');n,d=struct.unpack('<II',p.open('rb').read(8));x=np.memmap(p,dtype='<f4',offset=8,mode='r',shape=(n,d))
mx=0.;chunk=131072
for lo in range(0,n,chunk):mx=max(mx,float(np.square(x[lo:lo+chunk],dtype=np.float64).sum(axis=1).max()))
M2=mx+1e-5
with (O/'base_lift.fbin').open('wb') as f:
 f.write(struct.pack('<II',n,d+1))
 for lo in range(0,n,chunk):
  a=x[lo:lo+chunk];z=np.empty((len(a),d+1),np.float32);z[:,:d]=a;z[:,d]=np.sqrt(np.maximum(0,M2-np.square(a,dtype=np.float64).sum(axis=1)));z.tofile(f)
for name in ['validation','test']:
 z=np.load(R/(name+'_queries.npz'));q=z['queries'];assert q.shape==(1024,200)
 out=np.zeros((len(q),d+1),np.float32);out[:,:d]=q
 with (O/(name+'.fbin')).open('wb') as f:f.write(struct.pack('<II',len(q),d+1));out.tofile(f)
 np.load(R/(name+'_gt.npz'))['ids'][:,:10].astype('<i8').tofile(O/(name+'_gt.i64'))
# Verify L2 ranking transformation numerically on fixed, query-independent rows.
y=np.memmap(O/'base_lift.fbin',dtype='<f4',offset=8,mode='r',shape=(n,d+1));a=np.array(x[:4096],dtype=np.float64);b=np.array(y[:4096],dtype=np.float64);q=np.load(R/'validation_queries.npz')['queries'][0].astype(np.float64)
direct=-2*a@q;lift=((b-np.r_[q,0])**2).sum(axis=1)-(M2+(q*q).sum())
m=dict(base_rows=n,source_dimensions=d,lift_dimensions=d+1,max_norm2=mx,M2=M2,max_identity_error=float(np.max(np.abs(direct-lift))),formula='x -> [x,sqrt(M2-||x||2)], q -> [q,0]; exact real arithmetic preserves maximum inner product ranking',serving_gpu_budget_bytes=2*1024**3,host_budget_bytes=10*1024**3,quality_gate=dict(mean_recall=.95,good_fraction=.90),grid=dict(bits=[4,6],nprobe=[64,128,256,512,1024],mode=['LUT16','QUANT4','QUANT8']),selection='Choose fastest qualifying configuration on validation only; freeze before test; no raw refinement for RaBitQ.')
(O/'manifest.json').write_text(json.dumps(m,indent=2));print(json.dumps(m,indent=2))
