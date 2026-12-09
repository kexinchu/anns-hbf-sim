"""Explicitly scheduled GPU correctness, not a performance benchmark.
Covers u8 D128 extrema/ties/tails, direct/DP4A/fused/FP32/FP16-exact paths.
Default invocation prints scope only; --run is required to execute GPU work.
"""
import os
os.environ['NVIDIA_TF32_OVERRIDE']='0'
import argparse,hashlib,json,socket,time
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',action='store_true')
    ap.add_argument('--output',type=Path,default=Path('/dev/shm/kec23008-anns-distance-shapes-20261119/bigann_edge_correctness.json'))
    args=ap.parse_args()
    if not args.run:
        print('Prepared only. Use --run in the main-agent-assigned A6000 window. No GPU work executed.');return
    assert socket.gethostname().split('.')[0]=='cloudsys02'
    from grouped_blas import GroupedBlas
    import numpy as np,cupy as cp
    for name in ('TMPDIR','CUPY_CACHE_DIR','CUDA_CACHE_PATH','XDG_CACHE_HOME'):
        path=Path(os.environ[name]);assert str(path).startswith('/dev/shm/');path.mkdir(parents=True,exist_ok=True)
    path=Path(__file__).with_name('bigann_kernels.cu');source=path.read_text()
    mod=cp.RawModule(code=source,options=('--std=c++17','-I/usr/local/cuda/include',
        '-DCCCL_DISABLE_NVFP8_SUPPORT','-DCCCL_DISABLE_NVFP6_SUPPORT','-DCCCL_DISABLE_NVFP4_SUPPORT'))
    names=['warp_u8','warp_dp','soa_u8','select256','merge1024','make_keys','convert_f32','convert_f16']
    names += [f'{p}{tile}' for p in ('fused','fuseddp') for tile in (64,128,256)]
    fn={name:mod.get_function(name) for name in names}
    stream=cp.cuda.Stream(non_blocking=True);stream.use()
    g32=GroupedBlas(stream);g16=GroupedBlas(stream,precision='fp16_fp32')
    sizes=[1,7,9,10,11,63,64,65,127,128,129,255,256,257,1023,1024,1025,20003]
    rng=np.random.default_rng(20261119);records=[];current={};start=time.monotonic_ns()
    def reduce_top10(partial):
        n=partial.shape[1];levels=[]
        while n>10:
            nxt=((n+1023)//1024)*10;target=cp.empty((partial.shape[0],nxt),'u8')
            fn['merge1024'](((n+1023)//1024,partial.shape[0]),(256,),(partial,target,n))
            levels.append([n,nxt]);partial=target;n=nxt
        assert n==10
        return partial,levels
    try:
        for R in sizes:
            B=3;current=dict(R=R,variant='input')
            x=rng.integers(0,256,(B,R,128),dtype='u1');q=rng.integers(0,256,(B,128),dtype='u1')
            x[0]=0;q[0]=0                  # all equal distance zero, high uint32 ID ties
            x[1]=0;q[1]=255                # max L2 = 8,323,200, all distance ties
            x[2,0]=q[2]                    # exact zero amid random nonzero distances
            if R>1:x[2,1]=255
            ids=np.stack([rng.permutation(np.arange(R,dtype='u4'))+np.uint32(2**32-R) for _ in range(B)])
            delta=x.astype('i4')-q[:,None,:].astype('i4')
            distances=np.sum(delta*delta,axis=2,dtype='u8')
            reference_keys=(distances<<np.uint64(32))|ids.astype('u8')
            reference_top=np.full((B,10),np.uint64(2**64-1),dtype='u8')
            reference_top[:,:min(R,10)]=np.sort(reference_keys,axis=1)[:,:min(R,10)]
            dx=cp.asarray(x);dq=cp.asarray(q);di=cp.asarray(ids)
            soa=cp.ascontiguousarray(dx.transpose(0,2,1));keys=cp.empty((B,R),'u8')
            checked=[]
            for name in ('warp_u8','warp_dp','soa_u8'):
                current=dict(R=R,variant=name)
                tile=256 if name=='soa_u8' else 8
                fn[name](((R+tile-1)//tile,B),(256,),((soa if name=='soa_u8' else dx),dq,di,keys,R))
                np.testing.assert_array_equal(cp.asnumpy(keys),reference_keys)
                part=cp.empty((B,((R+255)//256)*10),'u8')
                fn['select256'](((R+255)//256,B),(128,),(keys,part,R))
                out,levels=reduce_top10(part);np.testing.assert_array_equal(cp.asnumpy(out),reference_top)
                checked.append(dict(variant=name,all_candidate_keys_exact=True,top10_exact=True,merge_levels=levels))
            for prefix in ('fused','fuseddp'):
                for tile in (64,128,256):
                    name=f'{prefix}{tile}';current=dict(R=R,variant=name)
                    part=cp.empty((B,((R+tile-1)//tile)*10),'u8')
                    fn[name](((R+tile-1)//tile,B),(128,),(dx,dq,di,part,R))
                    out,levels=reduce_top10(part);np.testing.assert_array_equal(cp.asnumpy(out),reference_top)
                    checked.append(dict(variant=name,top10_exact=True,merge_levels=levels))
            for dtype,blas in ((cp.float32,g32),(cp.float16,g16)):
                half=dtype==cp.float16;name='fp16_fp32' if half else 'fp32';current=dict(R=R,variant=name)
                xf=cp.empty((B,R,128),dtype);qf=cp.empty((B,128),dtype);norms=cp.empty((B,R),'u4')
                fn['convert_f16' if half else 'convert_f32'](((R+7)//8,B),(256,),(dx,dq,xf,qf,norms,R))
                np.testing.assert_array_equal(cp.asnumpy(norms),np.sum(x.astype('u8')**2,axis=2))
                np.testing.assert_array_equal(cp.asnumpy(qf),q)
                # Separate outputs keep FP16-TC bases 16B aligned even for odd R.
                cs=[cp.empty((R,1),'f4',order='F') for _ in range(B)]
                plan=blas.prepare([(xf[r],qf[r].reshape(128,1),cs[r]) for r in range(B)])
                for mode in (('bucketed',) if half else ('grouped','bucketed')):
                    current=dict(R=R,variant=name+'_'+mode);blas.execute(plan,mode)
                    dots=cp.stack([c[:,0] for c in cs])
                    dotref=np.sum(x.astype('u8')*q[:,None,:].astype('u8'),axis=2)
                    np.testing.assert_array_equal(cp.asnumpy(dots),dotref)
                    fn['make_keys'](((R+255)//256,B),(256,),(dots,norms,dq,di,keys,R))
                    np.testing.assert_array_equal(cp.asnumpy(keys),reference_keys)
                    part=cp.empty((B,((R+255)//256)*10),'u8')
                    fn['select256'](((R+255)//256,B),(128,),(keys,part,R))
                    out,levels=reduce_top10(part);np.testing.assert_array_equal(cp.asnumpy(out),reference_top)
                    checked.append(dict(variant=name+'_'+mode,all_dots_exact=True,all_candidate_keys_exact=True,top10_exact=True,merge_levels=levels))
            records.append(dict(R=R,batch=B,checks=checked));print('EDGE_PASS',R,flush=True)
        result=dict(complete=True,cases=records,kernel_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            wrapper_sha256=hashlib.sha256(path.with_name('grouped_blas.py').read_bytes()).hexdigest(),
            blas_fp32=g32.info,blas_fp16=g16.info,elapsed_ns=time.monotonic_ns()-start,
            scope='Tiny synthetic correctness only, no throughput claim. uint8 D128 extremes, UINT32_MAX IDs, ties and ragged tails; CPU uint64 reference. No original dataset reference in this script.')
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    except BaseException as ex:
        args.output.write_text(json.dumps(dict(complete=False,error=repr(ex),current=current,completed_cases=records),indent=2)+'\n');raise
    finally:g32.close();g16.close()

if __name__=='__main__':main()
