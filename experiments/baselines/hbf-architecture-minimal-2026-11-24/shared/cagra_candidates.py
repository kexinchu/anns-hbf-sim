"""Tune native CAGRA VPQ candidate production; CPU FP64 checks quality only."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','8')
import argparse,json,time,gc,struct
from pathlib import Path
import numpy as np,cupy as cp,rmm
from cuvs.neighbors import cagra
from rmm.allocators.cupy import rmm_cupy_allocator

def fbin(path):
    with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
    return np.memmap(path,mode='r',dtype='<f4',offset=8,shape=(n,d))
def quality(ids,gt):
    rr=np.array([len(set(a)&set(b))/10 for a,b in zip(ids,gt)])
    return dict(recall=float(rr.mean()),lower95=float(rr.mean()-1.645*rr.std(ddof=1)/np.sqrt(len(rr))))
def main():
    p=argparse.ArgumentParser();p.add_argument('--index',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),8*1024**3));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
    idx=cagra.load(a.index);raw=fbin('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin');q=np.asarray(fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')[:512]).copy()
    gt=np.load('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy')[:512,:10];dq=cp.asarray(q);rows=[]
    for it in [256,512,1024]:
      for width in [1,4]:
       for algo in ['single_cta','multi_cta']:
        if algo=='single_cta' and it>512:
            continue # Native cuVS 26.02 explicitly rejects this configuration.
        sp=cagra.SearchParams(itopk_size=it,search_width=width,algo=algo)
        warm_d,warm_i=cagra.search(sp,idx,dq[:128],256)
        cp.cuda.runtime.deviceSynchronize();del warm_d,warm_i
        ids=np.empty((512,256),np.uint32);pd=np.empty((512,256),np.float32);gpu_ms=0.;t=time.perf_counter()
        for lo in range(0,512,128):
            e0=cp.cuda.Event();e1=cp.cuda.Event();e0.record();dd,ii=cagra.search(sp,idx,dq[lo:lo+128],256);e1.record();e1.synchronize()
            gpu_ms+=cp.cuda.get_elapsed_time(e0,e1);ids[lo:lo+128]=cp.asnumpy(ii);pd[lo:lo+128]=cp.asnumpy(dd)
        wall=time.perf_counter()-t
        assert np.all(ids<len(raw)) and all(len(set(r))==256 for r in ids)
        order=np.lexsort((ids,pd),axis=1);ids=np.take_along_axis(ids,order,axis=1);pd=np.take_along_axis(pd,order,axis=1)
        exact=np.empty_like(pd,np.float64)
        for lo in range(0,512,16):exact[lo:lo+16]=np.square(raw[ids[lo:lo+16]].astype('f8')-q[lo:lo+16,None,:].astype('f8')).sum(axis=2)
        name=f'i{it}-w{width}-{algo}';np.save(out/(name+'-ids.npy'),ids);np.save(out/(name+'-dist.npy'),pd)
        rr=[]
        for R in [10,16,32,64,128,256]:
            sel=np.lexsort((ids[:,:R],exact[:,:R]),axis=1)[:,:10];answer=np.take_along_axis(ids[:,:R],sel,axis=1)
            rr.append(dict(R=R,**quality(answer,gt)))
        row=dict(config=dict(itopk_size=it,search_width=width,algo=algo,batch=128),gpu_candidate_ms=gpu_ms,wall_candidate_seconds=wall,resident_top10_quality=quality(ids[:,:10],gt),refinement_quality=rr,index_and_workspace_peak_bytes=int(mr.allocation_counts.peak_bytes),candidate_file=name+'-ids.npy',scope='native CAGRA GPU candidate generation; CPU FP64 quality check is not refinement timing')
        rows.append(row);(out/'rows.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(row),flush=True)
        del dd,ii;gc.collect()
    options=[]
    for row in rows:
        for ql in row['refinement_quality']:
            if ql['lower95']>=.96:options.append((row['gpu_candidate_ms'],ql['R'],row,ql))
    if options:
        # Narrowest qualified refinement for each producer, then fastest producer.
        best=min(options,key=lambda z:(z[0],z[1]));row=best[2]
        selected=dict(config=row['config'],R=best[1],tune_quality=best[3],candidate_file=row['candidate_file'],selection='fastest native producer among quality-qualified settings; choose its smallest passing R; endpoint tuning still required',qualified=True)
    else:selected=dict(qualified=False,scope='No tested candidate configuration passed tune lower95>=.96')
    (out/'selected.json').write_text(json.dumps(selected,indent=2)+'\n')
if __name__=='__main__':main()
