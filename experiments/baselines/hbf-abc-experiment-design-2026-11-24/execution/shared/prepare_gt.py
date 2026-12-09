"""Offline exhaustive LAION squared-L2 GT; never a serving measurement."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '8')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
import argparse, hashlib, json, struct, time, subprocess
from pathlib import Path
import numpy as np

def fbin(p):
    with open(p, 'rb') as f:
        n, d = struct.unpack('<II', f.read(8))
    assert Path(p).stat().st_size == 8+n*d*4
    return np.memmap(p, dtype='<f4', mode='r', offset=8, shape=(n,d))

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(16<<20), b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--count',type=int,default=8704);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    before=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout
    gpu_index=os.environ.get('CUDA_VISIBLE_DEVICES','0')
    gpu_uuid=subprocess.run(['nvidia-smi','-i',gpu_index,'--query-gpu=uuid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip()
    assert gpu_uuid not in before, 'GT preparation requires an idle selected GPU'
    (a.out/'gpu_before.txt').write_text(before)
    import cupy as cp
    from cuvs.neighbors import brute_force
    root=Path('/home/kec23008/ANNS-Data/LAION10M')
    x=fbin(root/'base.10M.fbin');q=fbin(root/'query.10k.fbin')
    started=time.perf_counter();dx=cp.asarray(x);cp.cuda.runtime.deviceSynchronize()
    idx=brute_force.build(dx,metric='sqeuclidean')
    ids=[];dist=[]
    for lo in range(0,a.count,128):
        dq=cp.asarray(np.ascontiguousarray(q[lo:min(a.count,lo+128)]))
        dd,ii=brute_force.search(idx,dq,100)
        ids.append(cp.asnumpy(ii));dist.append(cp.asnumpy(dd))
        if lo%1024==0: print(json.dumps({'query_start':lo,'elapsed_s':time.perf_counter()-started}),flush=True)
    shortlist=np.concatenate(ids);approx=np.concatenate(dist)
    np.save(a.out/'exhaustive_fp32_top100.npy',shortlist)
    ans=np.empty((a.count,10),np.int64);ds=np.empty((a.count,10),np.float64)
    for lo in range(0,a.count,32):
        ii=shortlist[lo:lo+32];xx=x[ii].astype(np.float64);qq=q[lo:lo+32].astype(np.float64)
        exact=np.square(xx-qq[:,None,:]).sum(axis=2)
        order=np.lexsort((ii,exact),axis=1)[:,:10]
        ans[lo:lo+len(ii)]=np.take_along_axis(ii,order,axis=1)
        ds[lo:lo+len(ii)]=np.take_along_axis(exact,order,axis=1)
    np.save(a.out/'exact_l2_ids.npy',ans);np.save(a.out/'exact_l2_dist.npy',ds)
    old=np.load('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy')
    common=min(len(old),len(ans))
    matches=[set(v)==set(w) for v,w in zip(ans[:common],old[:common])]
    del idx,dx,dq,dd,ii;cp.get_default_memory_pool().free_all_blocks()
    # Independent FP64 checks, including the newly added evaluation interval.
    qi=np.unique(np.r_[np.flatnonzero(np.logical_not(matches)),[0,511,4608,5119,6143,7167,8191,8703]])
    qi=qi[qi<a.count]
    qq=np.asarray(q[qi],dtype=np.float64);qn=(qq*qq).sum(axis=1)
    best=np.full((len(qi),100),np.inf);bi=np.full((len(qi),100),-1,np.int64)
    for lo in range(0,len(x),65536):
        xb=np.asarray(x[lo:lo+65536],dtype=np.float64)
        dd=qn[:,None]+(xb*xb).sum(axis=1)[None,:]-2*(qq@xb.T)
        jj=np.argpartition(dd,99,axis=1)[:,:100]
        vv=np.take_along_axis(dd,jj,axis=1)
        vv=np.concatenate([best,vv],axis=1);ii=np.concatenate([bi,jj+lo],axis=1)
        kk=np.argsort(vv,axis=1,kind='stable')[:,:100]
        best=np.take_along_axis(vv,kk,axis=1);bi=np.take_along_axis(ii,kk,axis=1)
    exact=np.square(x[bi].astype(np.float64)-q[qi,None,:].astype(np.float64)).sum(axis=2)
    order=np.lexsort((bi,exact),axis=1)[:,:10];bi=np.take_along_axis(bi,order,axis=1)
    checks=[dict(query=int(i),top10_set_equal=set(v)==set(w),ordered_equal=bool(np.array_equal(v,w)),fp64_ids=v.tolist(),gpu_ids=w.tolist()) for i,v,w in zip(qi,bi,ans[qi])]
    result=dict(scope='offline exhaustive GT, no serving budget or performance claim',shape=list(x.shape),query_count=a.count,metric='squared_l2',existing_common_count=common,existing_set_matches=sum(matches),fp64_checks=checks,elapsed_seconds=time.perf_counter()-started,input_sha256={n:sha(root/n) for n in ['base.10M.fbin','query.10k.fbin']},output_sha256=sha(a.out/'exact_l2_ids.npy'),source_sha256=sha(__file__),gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    result['method']='GPU exhaustive FP32 top100; CPU FP64 direct squared-L2 rerank with ID tie-break; independent CPU FP64 corpus checks on every old/new disagreement plus fixed sentinels'
    result['existing_mismatch_queries']=np.flatnonzero(np.logical_not(matches)).tolist()
    result['pass']=all(c['top10_set_equal'] for c in checks)
    (a.out/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    if not result['pass']: raise SystemExit(2)

if __name__=='__main__':main()
