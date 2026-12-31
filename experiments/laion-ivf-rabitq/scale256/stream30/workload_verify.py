"""Check that visible final shortlist IDs yield the original GPU DP4A rerank result."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from workload import OUT,STRICT

DATA=Path('build/laion-ivf/scale/data')
BASE=Path('build/laion-ivf')
HERE=Path(__file__).resolve().parent
ROWS=30_000_000
B=4


def selected_records(path,dtype,ids):
    # Reads are host-fixture construction, excluded from all service timing.
    uq,inv=np.unique(ids,return_inverse=True)
    elem=np.dtype(dtype).itemsize
    cache=OUT/f"records.{path.name}.{path.stat().st_mtime_ns}"
    idpath=Path(str(cache)+".ids.npy")
    recordpath=Path(str(cache)+".bytes.npy")
    if idpath.exists() and recordpath.exists():
        stored=np.load(idpath,mmap_mode="r")
        data=np.load(recordpath,mmap_mode="r")
        pos=np.searchsorted(stored,uq)
        found=(pos<len(stored)) & (stored[np.minimum(pos,len(stored)-1)]==uq)
        if found.all():
            return data[pos[inv.ravel()]].reshape(*ids.shape,512)
        records=np.empty((len(uq),512),dtype=dtype)
        records[found]=data[pos[found]]
        missing=uq[~found]
    else:
        missing=uq
        found=None
    pg=np.unique(missing//(4096//(elem*512)))
    with path.open('rb') as fd:
        for idx in pg:
            os.posix_fadvise(fd.fileno(),int(idx)*4096,4096,os.POSIX_FADV_WILLNEED)
    src=np.memmap(path,dtype,mode='r',shape=(ROWS,512))
    if found is None:
        records=src[missing]
        if len(uq)>100_000:
            tmp_bytes=Path(str(cache)+f".{os.getpid()}.bytes.npy")
            tmp_ids=Path(str(cache)+f".{os.getpid()}.ids.npy")
            np.save(tmp_bytes,records)
            np.save(tmp_ids,uq)
            tmp_bytes.replace(recordpath)
            tmp_ids.replace(idpath)
    else:
        records[~found]=src[missing]
    return records[inv.ravel()].reshape(*ids.shape,512)


def fingerprint(ids):
    return hashlib.sha256(np.ascontiguousarray(ids).tobytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prefix',type=Path)
    opts=parser.parse_args()
    frozen_short=np.load(STRICT/'30m.p480.k512.short.npy')[256:]
    if opts.prefix is None:
        short=frozen_short
        tag='canonical'
    else:
        with np.load(opts.prefix) as f:short=f['prefix_ids'][:,-1].reshape(-1,512)
        short=np.ascontiguousarray(short,dtype=frozen_short.dtype)
        tag=opts.prefix.stem
    with np.load(STRICT/'30m.p480.k512.final.npz') as f:
        final=f['ids'][256:]
    gold=np.load(STRICT/'30m.strict.answers.npy')
    truth=np.load(DATA/'30m.gt.npy')[256:]
    q=np.load(BASE/'graph-v1/query.npy')[:1024]
    print('gathering real compact host verification fixture',tag,flush=True)
    records=selected_records(DATA/'30m.refine.pages','u1',short)
    raw=selected_records(DATA/'30m.f16','f2',final)
    print('host verification fixture ready; waiting for GPU lock',tag,flush=True)
    with (DATA/'30m.gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        import cupy as cp
        from graph_hbf_ab import ivf_file_arrays
        rotate=cp.asarray(ivf_file_arrays(BASE/'data/ivf1024-rabitq7.bin')[2])
        cent=cp.asarray(np.load(DATA/'30m.centers.npy'))
        cnorm=cp.sum(cent*cent,axis=1)
        kernel=cp.RawKernel((HERE.parent/'refine.cu').read_text(),'refine',options=('-std=c++11',))
        exact=cp.RawKernel(r"""
        #include <cuda_fp16.h>
        extern "C" __global__ void exact(const half *v,const float *q,float *dist){
            int col=blockIdx.x,row=blockIdx.y,tid=threadIdx.x;
            float s=0;
            for(int i=tid;i<512;i+=32){
                float x=__half2float(v[((long long)row*256+col)*512+i])-q[row*512+i];
                s=fmaf(x,x,s);
            }
            for(int n=16;n;n/=2)s+=__shfl_down_sync(0xffffffff,s,n);
            if(tid==0)dist[row*256+col]=s;
        }""","exact")
        loc=cp.arange(B*512,dtype=cp.int32)
        computed=[]
        answers=[]
        for start in range(0,len(q),B):
            sl=slice(start,start+B)
            ids=cp.asarray(short[sl],dtype=cp.int64)
            orig=cp.asarray(q[sl],dtype=cp.float32)
            rotated=orig@rotate
            sc=cp.maximum(cp.max(cp.abs(rotated),axis=1)/cp.float32(127.),cp.float32(1e-12))
            packed=cp.rint(rotated/sc[:,None]).astype('i1').view('i4')
            dc=cnorm[None,:]-2*(rotated@cent.T)
            scores=cp.empty((B,512),'f4')
            cold=cp.asarray(records[sl])
            # Compact host record copy is lossless. Treat every requested record as staged:
            # the original decoder's arithmetic is identical for hot and staged pointers.
            kernel((128,B),(128,),(ids,loc,cold,cold,rotated,packed,sc,dc,np.int32(len(cent)),
                                    cp.sum(rotated,axis=1),cp.sum(orig**2,axis=1),np.int32(512),
                                    np.int32(0),scores))
            ix=cp.argsort(scores,axis=1)[:,:256]
            observed=cp.take_along_axis(ids,ix,axis=1).get()
            computed.append(observed)
            # Use the actual decoded IDs. Reorder bytes by ID in the per-batch fixture.
            if np.array_equal(observed,final[sl]):
                bytevec=raw[sl]
            elif np.array_equal(np.sort(observed,axis=1),np.sort(final[sl],axis=1)):
                idx=np.argsort(final[sl],axis=1)
                maps=np.array([idx[j,np.searchsorted(final[start+j,idx[j]],row)] for j,row in enumerate(observed)])
                bytevec=np.take_along_axis(raw[sl],maps[:,:,None],axis=1)
            else:
                bytevec=selected_records(DATA/'30m.f16','f2',observed)
            d=cp.empty((B,256),'f4')
            exact((256,B),(32,),(cp.asarray(bytevec),orig,d))
            order=cp.argsort(d,axis=1)[:,:10].get()
            answers.append(np.take_along_axis(observed,order,axis=1))
        actual=np.concatenate(computed)
        top=np.concatenate(answers)
        rec=float((top[:,:,None]==truth[:,None,:]).any(1).mean())
        rowdiff=(np.sort(actual,axis=1)!=np.sort(final,axis=1)).any(axis=1)
        qflags=dict(short_set=(np.sort(short,axis=1)==np.sort(frozen_short,axis=1)).all(1),
                    final_set=~rowdiff, top10_order=(top==gold).all(1),
                    top10_set=(np.sort(top,axis=1)==np.sort(gold,axis=1)).all(1),
                    hits=(top[:,:,None]==truth[:,None,:]).any(1).sum(1))
        np.savez(OUT/f'{tag}.verification_rows.npz',**qflags)
        info=dict(source=tag,ordered_short_rows=int((short==frozen_short).all(1).sum()),
                  equal_short_set_rows=int((np.sort(short,1)==np.sort(frozen_short,1)).all(1).sum()),
                  exact_256_ordered=int((actual==final).all(1).sum()),exact_256_set=int((~rowdiff).sum()),
                  raw_top10_ordered=int((top==gold).all(1).sum()),recall=rec,
                  raw_top10_set=int(qflags["top10_set"].sum()),
                  actual_final_sha256=fingerprint(actual),frozen_final_sha256=fingerprint(final),
                  mismatch_final_rows=np.flatnonzero(rowdiff).tolist(),computed_final_shape=list(actual.shape))
        (OUT/f'{tag}.verification.json').write_text(json.dumps(info,indent=2))
        if bool(rowdiff.any()):np.save(OUT/f'{tag}.computed.final.npy',actual)
        print(json.dumps({k:v for k,v in info.items() if k!='mismatch_final_rows'}),flush=True)

if __name__=='__main__':main()
