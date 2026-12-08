"""Native cuVS CAGRA VPQ deployment control; build and serving are separate."""
import os
os.environ.setdefault('OMP_NUM_THREADS','8')
os.environ.setdefault('OPENBLAS_NUM_THREADS','8')
import argparse,gc,json,struct,time,hashlib
from pathlib import Path
import numpy as np
import cupy as cp
import rmm,cuvs
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import cagra

def mapped(path):
    with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
    return np.memmap(path,mode='r',dtype='<f4',offset=8,shape=(n,d))

def quality(ids,gt):
    rr=np.array([len(set(map(int,a))&set(map(int,b)))/10 for a,b in zip(ids,gt)])
    return dict(recall=float(rr.mean()),lower95_one_sided=float(rr.mean()-1.645*rr.std(ddof=1)/np.sqrt(len(rr))),queries=len(rr))

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['build','tune','test']);p.add_argument('--root',required=True);p.add_argument('--pq',type=int,default=256);p.add_argument('--build-algo',default='nn_descent');p.add_argument('--smoke',action='store_true')
    a=p.parse_args();root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
    limit=(44 if a.phase=='build' else 8)*1024**3
    mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),limit));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
    cp.cuda.runtime.free(0);initial_free,total=cp.cuda.runtime.memGetInfo()
    def stat():
        c=mr.allocation_counts
        return dict(current_bytes=int(c.current_bytes),peak_bytes=int(c.peak_bytes),physical_used_bytes=int(total-cp.cuda.runtime.memGetInfo()[0]),initial_context_bytes=int(total-initial_free),algorithm_limit_bytes=limit)
    raw=mapped('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin')
    index_path=root/'index.bin'
    if a.phase=='build':
        if index_path.exists():raise RuntimeError('Refusing to overwrite index')
        n=65536 if a.smoke else len(raw);x=cp.empty((n,512),cp.float32)
        for lo in range(0,n,131072):
            x[lo:lo+131072].set(np.asarray(raw[lo:min(n,lo+131072)]));cp.cuda.runtime.deviceSynchronize();cp.get_default_pinned_memory_pool().free_all_blocks()
        compression=cagra.CompressionParams(pq_bits=8,pq_dim=a.pq,vq_n_centers=4096 if not a.smoke else 128,kmeans_n_iters=20,vq_kmeans_trainset_fraction=0.02,pq_kmeans_trainset_fraction=0.02)
        ip=cagra.IndexParams(metric='sqeuclidean',intermediate_graph_degree=128,graph_degree=64,build_algo=a.build_algo,compression=compression)
        t=time.perf_counter();idx=cagra.build(ip,x);cp.cuda.runtime.deviceSynchronize();elapsed=time.perf_counter()-t
        build_stat=stat();del x;gc.collect();cp.get_default_pinned_memory_pool().free_all_blocks()
        cagra.save(str(index_path),idx);cp.cuda.runtime.deviceSynchronize()
        j=dict(complete=True,N=n,D=512,pq_dim=a.pq,pq_bits=8,graph_degree=64,build_algo=a.build_algo,build_seconds=elapsed,build_memory=build_stat,after_dropping_raw=stat(),cuvs=cuvs.__version__,index_bytes=index_path.stat().st_size,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (root/'build.json').write_text(json.dumps(j,indent=2)+'\n');print(json.dumps(j),flush=True);return
    idx=cagra.load(str(index_path));cp.cuda.runtime.deviceSynchronize()
    start,count=(0,512) if a.phase=='tune' else (512,4096)
    queries=mapped('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')[start:start+count]
    gt=np.load('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy')[start:start+count,:10]
    if a.phase=='tune':configs=[dict(itopk_size=it,search_width=w,algo=algo,batch=128) for it in [64,128,256,512,1024] for w in [1,4] for algo in ['single_cta','multi_cta']]
    else:configs=[json.loads((root/'selected.json').read_text())['config']]
    rows=[]
    for ci,config in enumerate(configs):
        B=config['batch'];sp=cagra.SearchParams(**{k:v for k,v in config.items() if k!='batch'})
        q=cp.asarray(np.ascontiguousarray(queries));ids=np.empty((count,10),np.uint32);times=[];events=[]
        for rep in range(4):
            cp.cuda.runtime.deviceSynchronize();t=time.perf_counter();dev_ms=0.
            for lo in range(0,count,B):
                e0=cp.cuda.Event();e1=cp.cuda.Event();e0.record();dd,ii=cagra.search(sp,idx,q[lo:lo+B],10);e1.record();e1.synchronize()
                dev_ms+=cp.cuda.get_elapsed_time(e0,e1);ids[lo:lo+B]=cp.asnumpy(ii)
            wall=time.perf_counter()-t
            if rep:times.append(wall);events.append(dev_ms/1000)
        row=dict(config=config,quality=quality(ids,gt),wall_seconds=times,gpu_search_seconds=events,memory=stat())
        rows.append(row);np.save(root/f'{a.phase}_{ci}.ids.npy',ids);print(json.dumps(row),flush=True)
        (root/f'{a.phase}.json').write_text(json.dumps(rows,indent=2)+'\n')
        del q,ii,dd;gc.collect()
    if a.phase=='tune':
        good=[r for r in rows if r['quality']['lower95_one_sided']>=.96]
        selected=min(good,key=lambda r:np.median(r['wall_seconds'])) if good else max(rows,key=lambda r:r['quality']['recall'])
        (root/'selected.json').write_text(json.dumps(dict(config=selected['config'],tune_quality=selected['quality'],qualified_on_tune=bool(good),criterion='fastest median wall among lower95>=0.96; otherwise highest recall diagnostic only'),indent=2)+'\n')

if __name__=='__main__':main()
