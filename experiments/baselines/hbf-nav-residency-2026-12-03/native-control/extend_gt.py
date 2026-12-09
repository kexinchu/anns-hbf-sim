"""Offline exact full-corpus L2 GT for held-out rows; no candidate evaluation."""
import os,socket,json,struct,time,subprocess,hashlib
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
import faiss
P=Path(__file__).resolve().parent

def guard():
 uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 foreign=[r for r in rows if r.split(',')[0].strip()==uuid and int(r.split(',')[1])!=os.getpid()]
 if foreign:raise RuntimeError('GPU1 foreign context: '+str(foreign))

def fbin(path):
 with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(path,mode='r',dtype='<f4',offset=8,shape=(n,d))

guard();base=fbin('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin');query=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin');old=np.load('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy');assert old.shape==(4608,10)
assert base.shape==(10004480,512);qq=np.ascontiguousarray(query[4608:8704]);best_s=np.full((len(qq),100),np.inf,'f4');best_i=np.full((len(qq),100),-1,'i8');res=faiss.StandardGpuResources();res.setTempMemory(256*1024**2);t=time.time();rows=[]
for lo in range(0,len(base),1000000):
 guard();hi=min(lo+1000000,len(base));idx=faiss.GpuIndexFlatL2(res,512);idx.add(np.ascontiguousarray(base[lo:hi]));s,i=idx.search(qq,100);i+=lo
 ss=np.concatenate([best_s,s],axis=1);ii=np.concatenate([best_i,i],axis=1);order=np.argsort(ss,axis=1,kind='stable')[:,:100];best_s=np.take_along_axis(ss,order,1);best_i=np.take_along_axis(ii,order,1);del idx
 rows.append(dict(end=hi,seconds=time.time()-t));print(rows[-1],flush=True)
# FP64 recheck exhaustive top100 to stabilize nearest-neighbor boundary ordering.
exact=np.empty_like(best_i[:,:10]);margins=[]
for lo in range(0,len(qq),64):
 ids=best_i[lo:lo+64];x=np.asarray(base[ids],dtype='f8');q=np.asarray(qq[lo:lo+64],dtype='f8');d=np.sum((x-q[:,None,:])**2,axis=2);order=np.argsort(d,axis=1,kind='stable');exact[lo:lo+64]=np.take_along_axis(ids,order[:,:10],axis=1);ds=np.take_along_axis(d,order,axis=1);margins.extend((ds[:,99]-ds[:,9]).tolist())
all_ids=np.concatenate([old,exact]);np.save(P/'exact_l2_ids_8704.npy',all_ids);np.savez_compressed(P/'test_gt_exhaustive_top100.npz',ids=best_i,fp32_distances=best_s)
z=dict(complete=True,N=len(base),D=512,query_range=[4608,8704],base_metric='raw squared L2',method='exhaustive Faiss FP32 GPU flat, FP64 rerank of exhaustive top100',old_rows_copied=[0,4608],test_candidate_quality_not_evaluated=True,top100_minus_top10_margin_min=min(margins),seconds=time.time()-t,blocks=rows,output_sha256=hashlib.file_digest((P/'exact_l2_ids_8704.npy').open('rb'),'sha256').hexdigest());(P/'gt_extension.json').write_text(json.dumps(z,indent=2));print(json.dumps(z),flush=True)
