"""Remote CPU calibration-only diagnostic; nearest-centroid assignment is inferred.
Must not call inferred nearest centers actual stored IVF list labels.
"""
import argparse,pathlib,json,socket,hashlib
assert socket.gethostname().split('.')[0]=='cloudsys01'
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--centers',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--queries',type=int,default=32);p.add_argument('--nprobe',type=int,default=256);a=p.parse_args();assert 1<=a.queries<=512
root=pathlib.Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');gtpath=root/'gt32m_cuvs/strict_gt_ids_8704.npy';assert hashlib.sha256(gtpath.read_bytes()).hexdigest()=='06c07a418828042c98906f2fcb21234e505c16ced271ee2fef2077dff6b71599'
base=np.memmap(root/'laion32m.fbin',mode='r',dtype='<f4',offset=8,shape=(32000000,512));qpath=pathlib.Path('/home/kec23008/docker-sys/OOD-ANNS/data/LAION10M/query.10k.fbin');assert hashlib.sha256(qpath.read_bytes()).hexdigest()=='03f309697b65be79f8bfd11433691ad5339d18f425ab3b06835101c98e70d16b';q=np.memmap(qpath,mode='r',dtype='<f4',offset=8,shape=(10000,512))[4096:4096+a.queries];gt=np.load(gtpath)[4096:4096+a.queries];c=np.load(a.centers);assert c.ndim==2 and c.shape[1] in [512,520] and np.all(np.isfinite(c));c=np.ascontiguousarray(c[:,:512],dtype='f4');cn=np.sum(c*c,axis=1);assert 0<a.nprobe<len(c)
def distances(x):return np.sum(x*x,axis=1)[:,None]+cn[None,:]-2*(x@c.T)
qd=distances(np.asarray(q));probes=np.argpartition(qd,a.nprobe-1,axis=1)[:,:a.nprobe];labels=[]
for ids in gt:labels.append(np.argmin(distances(np.asarray(base[ids])),axis=1))
hits=[sum(int(x) in set(map(int,pr)) for x in lab) for pr,lab in zip(probes,labels)]
# One sorted center order per query, reused across the full diagnostic grid.
center_order=np.argsort(qd,axis=1,kind='stable');ranks=np.empty_like(center_order);np.put_along_axis(ranks,center_order,np.arange(len(c))[None,:],axis=1)
gt_center_ranks=np.take_along_axis(ranks,np.asarray(labels),axis=1)+1
curve={str(k):float(np.mean(gt_center_ranks<=k)) for k in [256,512,1024,2048,4096,8192,16384,32768,65536] if k<=len(c)}
np.save(a.out.with_suffix('.gt_center_ranks.npy'),gt_center_ranks)
np.savez(a.out.with_suffix('.gt_labels.npz'),ids=gt,labels=np.asarray(labels),query_ids=np.arange(4096,4096+a.queries))

r={'scope':'calibration diagnostic, nearest-centroid inferred labels NOT actual index labels','query_rows':[4096,4096+a.queries],'nprobe':a.nprobe,'nlist':len(c),'inferred_GT_coarse_coverage':sum(hits)/(a.queries*10),'hits_per_query':hits,'centers_sha256':hashlib.sha256(a.centers.read_bytes()).hexdigest(),'finite_centers':True,'centroid_norm_range':[float(cn.min()),float(cn.max())],'inferred_coverage_curve':curve,'method':'CPU FP32 squaredL2 nearest center; padded tail excluded; no test queries'};a.out.write_text(json.dumps(r,indent=2));print(json.dumps(r))
