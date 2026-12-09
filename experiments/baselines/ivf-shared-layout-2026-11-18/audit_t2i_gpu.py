from pathlib import Path
import numpy as np,json,struct
D=Path(__file__).resolve().parent/'t2i';m=json.loads((D/'manifest.json').read_text());n,d=struct.unpack('<II',open(m['base'],'rb').read(8));x=np.array(np.memmap(m['base'],dtype='<f4',mode='r',offset=8,shape=(n,d)),copy=True);q=np.load(D/'validation_queries.npz')['queries'];gt=np.load(D/'validation_gt.npz')['ids'];th=np.einsum('qkd,qd->qk',x[gt].astype(np.float64),q.astype(np.float64)).min(axis=1);rows=[]
for f in sorted(D.glob('gpu_t2i_*_candidates.npz')):
 ids=np.load(f)['ids'];exact=np.empty(ids.shape)
 for lo in range(0,len(q),32):exact[lo:lo+32]=np.einsum('qkd,qd->qk',x[ids[lo:lo+32]].astype(np.float64),q[lo:lo+32].astype(np.float64))
 out=np.take_along_axis(ids,np.argsort(-exact,axis=1,kind='stable')[:,:10],axis=1);good=np.minimum(10,(exact>=th[:,None]).sum(axis=1))/10;strict=np.array([len(set(a)&set(b))/10 for a,b in zip(out,gt)])
 row=dict(file=f.name,strict_recall=float(strict.mean()),distance_threshold_recall=float(good.mean()),fraction_ge90=float((good>=.9).mean()),precision='FP64 IP',tolerance=0);rows.append(row);print(row,flush=True)
(D/'gpu_quality_audit.json').write_text(json.dumps(rows,indent=2))
