"""Native cuVS CAGRA VPQ deployment control; build and serving are separate."""
import os
os.environ.setdefault('OMP_NUM_THREADS','8')
os.environ.setdefault('OPENBLAS_NUM_THREADS','8')
import argparse,gc,json,struct,time,hashlib,socket,subprocess,threading
from pathlib import Path
import numpy as np
import cupy as cp
import rmm,cuvs
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import cagra
from cuvs.common import Resources

assert socket.gethostname().split('.')[0]=='cloudsys02','Remote experiments only'
def guard(root):
    uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader'],text=True).splitlines()
    foreign=[r for r in rows if r.split(',')[0].strip()==uuid and int(r.split(',')[1])!=os.getpid()]
    with (root/'gpu_guard.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),pid=os.getpid(),rows=rows,foreign=foreign))+'\n')
    if foreign:raise RuntimeError('GPU1 foreign context: '+str(foreign))

def monitor(root,stop):
    while not stop.wait(2):
        try:guard(root)
        except Exception as e:
            (root/'interrupted.json').write_text(json.dumps(dict(reason=str(e),time=time.time())))
            os._exit(72)

def mapped(path):
    with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
    return np.memmap(path,mode='r',dtype='<f4',offset=8,shape=(n,d))

def quality(ids,gt):
    rr=np.array([len(set(map(int,a))&set(map(int,b)))/10 for a,b in zip(ids,gt)])
    return dict(recall=float(rr.mean()),lower95_one_sided=float(rr.mean()-1.645*rr.std(ddof=1)/np.sqrt(len(rr))),queries=len(rr))

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['build','calibrate']);p.add_argument('--root',required=True);p.add_argument('--pq',type=int,default=128);p.add_argument('--build-algo',default='nn_descent');p.add_argument('--smoke',action='store_true');p.add_argument('--batch',type=int,default=128)
    a=p.parse_args();root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
    guard(root);stop=threading.Event();threading.Thread(target=monitor,args=(root,stop),daemon=True).start()
    limit=(44 if a.phase=='build' else 4)*1024**3
    mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),limit));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
    cp.cuda.runtime.free(0);initial_free,total=cp.cuda.runtime.memGetInfo()
    physical_peak=total-initial_free
    def stat():
        nonlocal physical_peak
        c=mr.allocation_counts
        physical_used=total-cp.cuda.runtime.memGetInfo()[0];physical_peak=max(physical_peak,physical_used)
        observed_algorithm_peak=physical_peak-(total-initial_free)
        if a.phase!='build' and observed_algorithm_peak>limit:raise MemoryError('Observed physical algorithm bytes exceed 4GiB')
        return dict(current_bytes=int(c.current_bytes),peak_bytes=int(c.peak_bytes),physical_used_bytes=int(physical_used),observed_physical_peak_bytes=int(physical_peak),observed_algorithm_peak_bytes=int(observed_algorithm_peak),initial_context_bytes=int(total-initial_free),algorithm_limit_bytes=limit)
    raw=mapped('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin')
    index_path=Path('/home/kec23008/hbf-nav-residency-2026-12-03/native-control/pq128/index.bin')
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
        (root/'build.json').write_text(json.dumps(j,indent=2)+'\n');print(json.dumps(j),flush=True);stop.set();return
    idx=cagra.load(str(index_path));cp.cuda.runtime.deviceSynchronize();stat()
    start,count=4096,512
    queries=mapped('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')[start:start+count]
    gt=np.load('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy')[start:start+count,:10]
    configs=[dict(itopk_size=it,search_width=w,algo=algo,batch=a.batch,R=1024) for it in [1024,2048] for w in [1,4] for algo in ['multi_cta']]
    resources=Resources(stream=cp.cuda.get_current_stream().ptr)
    score=cp.RawKernel(r'''extern "C" __global__ void score(const float*x,const float*q,float*out,int n,int R){int w=(blockIdx.x*256+threadIdx.x)/32,l=threadIdx.x%32;if(w>=n)return;float s=0;for(int d=l;d<512;d+=32){float v=x[(long long)w*512+d]-q[(long long)(w/R)*512+d];s=fmaf(v,v,s);}for(int z=16;z;z/=2)s+=__shfl_down_sync(0xffffffff,s,z);if(l==0)out[w]=s;}''','score')
    def ev(fn):
        e0=cp.cuda.Event();e1=cp.cuda.Event();e0.record();out=fn();e1.record();e1.synchronize();return float(cp.cuda.get_elapsed_time(e0,e1)),out
    rows=[]
    for ci,config in enumerate(configs):
        try:
            B=config['batch'];R=config['R'];sp=cagra.SearchParams(**{k:v for k,v in config.items() if k not in ('batch','R')})
            outputs={r:[] for r in [512,1024]};times=[];events=[];feeds=[];gpu_rerank=[];gpu_select=[]
            for rep in range(2):
                times0=time.perf_counter();dev_ms=feed_ms=rerank_ms=select_ms=0.;answers={r:[] for r in outputs}
                for lo in range(0,count,B):
                    q=cp.asarray(np.ascontiguousarray(queries[lo:lo+B]));ms,ret=ev(lambda:cagra.search(sp,idx,q,R,resources=resources));dd,ii=ret;ids=cp.asarray(ii).get();approx=cp.asarray(dd).get();dev_ms+=ms
                    assert np.isfinite(approx).all() and np.all(ids<len(raw)), 'Invalid CAGRA candidate payload'
                    # Freeze explicit ordering; do not assume the API returns sorted candidates.
                    candidate_order=np.lexsort((ids,approx),axis=1)
                    ids=np.take_along_axis(ids,candidate_order,axis=1);di=cp.asarray(ids)
                    ft=time.perf_counter();x=cp.asarray(np.ascontiguousarray(raw[ids.ravel()]));cp.cuda.get_current_stream().synchronize();feed_ms+=(time.perf_counter()-ft)*1000
                    scores=cp.empty(ids.shape,'f4');ms,_=ev(lambda:score(((scores.size+7)//8,),(256,),(x,q,scores,scores.size,R)));rerank_ms+=ms
                    stat()
                    for keep in outputs:
                        ms,order=ev(lambda:cp.argsort(scores[:,:keep],axis=1)[:,:10]);select_ms+=ms;answers[keep].append(cp.take_along_axis(di[:,:keep],order,axis=1).get());stat()
                    del q,x,scores,ii,dd,di,order;gc.collect()
                if rep:
                    times.append(time.perf_counter()-times0);events.append(dev_ms);feeds.append(feed_ms);gpu_rerank.append(rerank_ms);gpu_select.append(select_ms)
                    outputs={r:np.concatenate(answers[r]) for r in answers}
            row=dict(config=config,calibration_rows=[start,start+count],candidate_order='CAGRA search k=1024; explicit ascending approximate distance, then vector ID; prefix R=512/1024 before exact refinement',qualities={str(k):quality(v,gt) for k,v in outputs.items()},wall_seconds=times,gpu_search_ms=events,host_supply_ms=feeds,gpu_distance_ms=gpu_rerank,gpu_selection_two_prefixes_ms=gpu_select,memory=stat(),timing_scope='R1024 candidates and distance; evaluates two top-k prefixes; calibration only, not final endpoint latency')
            for k,v in outputs.items():np.save(root/f'calibration_{ci}_R{k}.ids.npy',v)
        except Exception as e:
            row=dict(config=config,error=repr(e),memory=stat());gc.collect()
        rows.append(row);print(json.dumps(row),flush=True);(root/'calibration.json').write_text(json.dumps(rows,indent=2)+'\n')
    good=[dict(config=r['config'],refine_R=int(k),quality=v,memory=r['memory']) for r in rows if 'qualities' in r for k,v in r['qualities'].items() if v['recall']>=.965]
    (root/'qualified.json').write_text(json.dumps(dict(calibration_rows=[4096,4608],test_rows_not_evaluated=[4608,8704],qualified=good,scope='Candidates for freeze; final native timing/quality still required'),indent=2)+'\n');stop.set()

if __name__=='__main__':main()
