from pathlib import Path
import numpy as np,faiss,json,struct,time
D=Path(__file__).resolve().parent/'t2i';faiss.omp_set_num_threads(8);m=json.loads((D/'manifest.json').read_text());n,d=struct.unpack('<II',open(m['base'],'rb').read(8));x=np.array(np.memmap(m['base'],dtype='<f4',mode='r',offset=8,shape=(n,d)),copy=True);z=np.load(D/'test_queries.npz');q=z['queries'];labels=np.load(D/'base_labels.npy');idx=faiss.read_index(str(D/'ivf4096_pq40.faiss'))
flat=faiss.IndexFlatIP(d);flat.add(x);gd,gt=flat.search(q,10);np.savez_compressed(D/'test_gt.npz',ids=gt,distances=gd);del flat
th=np.einsum('qkd,qd->qk',x[gt].astype(np.float64),q.astype(np.float64)).min(1);rows=[]
for p,r in ((128,2048),(256,1024)):
 idx.nprobe=p;scores,ids=idx.search(q,r);exact=np.empty(ids.shape)
 for lo in range(0,len(q),32):exact[lo:lo+32]=np.einsum('qkd,qd->qk',x[ids[lo:lo+32]].astype(np.float64),q[lo:lo+32].astype(np.float64))
 out=np.take_along_axis(ids,np.argsort(-exact,axis=1,kind='stable')[:,:10],axis=1);pd,pr=idx.quantizer.search(q,p);name='test_trace.npz' if p==128 else 'test_p256_r1024_trace.npz';np.savez_compressed(D/name,queries=q,query_ids=z['query_ids'],ids=ids,scores=scores,exact=exact,results=out,probes=pr,probe_distances=pd,candidate_lists=labels[ids]);good=np.minimum(10,(exact>=th[:,None]).sum(1))/10;strict=[len(set(a)&set(b))/10 for a,b in zip(out,gt)];row=dict(nprobe=p,rerank=r,strict_recall=float(np.mean(strict)),distance_threshold_recall=float(good.mean()),fraction_ge90=float((good>=.9).mean()));rows.append(row);print(row,flush=True)
(D/'test_quality.json').write_text(json.dumps(rows,indent=2))
