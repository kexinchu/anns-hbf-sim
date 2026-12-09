"""Build-only CUDA geometry ranking. Search never receives the full GPU raw array.

R32 arms share the original R64 edge universe and exactly the same per-node degree.
No graph connectivity guarantee is inferred from the local selection heuristic.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import argparse, hashlib, json, struct, time
from pathlib import Path
import numpy as np
import cupy as cp

SOURCE=r'''
extern "C" __global__ void edge_distance(const float* x,const unsigned* e,
 float* dist,int start,int count,int n){
 int row=blockIdx.x,lane=threadIdx.x&31,warp=threadIdx.x>>5;
 if(row>=count)return;
 __shared__ float q[512];
 for(int d=threadIdx.x;d<512;d+=256)q[d]=x[((long long)start+row)*512+d];
 __syncthreads();
 int degree=e[row*65];
 for(int j=warp;j<64;j+=8){
  unsigned id=e[row*65+1+j];float s=0;
  if(j<degree && id<(unsigned)n){
   for(int d=lane;d<512;d+=32){float z=q[d]-x[(long long)id*512+d];s=fmaf(z,z,s);}
   for(int o=16;o;o>>=1)s+=__shfl_down_sync(0xffffffff,s,o);
  }else{s=__int_as_float(0x7f800000);}
  if(lane==0)dist[row*64+j]=s;
 }
}
'''

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(16<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--labels',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    for name in ['geometry32.u32','local32.u32']:
        if (out/name).exists(): raise RuntimeError('Refusing to overwrite existing overlay')
    rawpath=Path('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin')
    packed=Path('/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.bin')
    with rawpath.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
    assert d==512 and packed.stat().st_size==n*2308
    raw=np.memmap(rawpath,mode='r',dtype=np.float32,offset=8,shape=(n,d))
    record=np.dtype([('raw','<f4',(512,)),('edges','<u4',(65,))]);assert record.itemsize==2308
    graph=np.memmap(packed,mode='r',dtype=record,shape=(n,))
    labels=np.load(a.labels,mmap_mode='r');assert labels.shape==(n,)
    outputs=[np.memmap(out/name,mode='w+',dtype=np.uint32,shape=(n,65)) for name in ['geometry32.u32','local32.u32']]
    cp.cuda.runtime.free(0);free0,total=cp.cuda.runtime.memGetInfo();started=time.perf_counter();peak=0
    x=cp.empty((n,d),cp.float32)
    for lo in range(0,n,131072):
        x[lo:lo+131072].set(np.asarray(raw[lo:lo+131072]));cp.cuda.runtime.deviceSynchronize()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    kernel=cp.RawKernel(SOURCE,'edge_distance',options=('--std=c++17',))
    changed=0;edge_count=0;local_geo=0;local_biased=0;max_distance_error=0.0
    sample_ids=np.unique(np.linspace(0,n-1,2048,dtype=np.int64));sample_rows=[]
    for lo in range(0,n,32768):
        hi=min(n,lo+32768);nr=hi-lo;e=np.ascontiguousarray(graph['edges'][lo:hi]);degree=e[:,0].astype(np.int64)
        assert np.all(degree<=64)
        valid=np.arange(64)[None,:]<degree[:,None]
        assert np.all(e[:,1:][valid]<n)
        dev_e=cp.asarray(e);dev_dist=cp.empty((nr,64),cp.float32)
        kernel((nr,),(256,),(x,dev_e,dev_dist,np.int32(lo),np.int32(nr),np.int32(n)))
        dist=cp.asnumpy(dev_dist);rank=np.lexsort((e[:,1:],dist),axis=1)
        ids=np.take_along_axis(e[:,1:],rank,axis=1)
        target=np.minimum(degree,32);pos=np.arange(64)[None,:];ordered_valid=pos<degree[:,None]
        same=labels[ids]==labels[lo:hi,None]
        geo=pos<target[:,None]
        local=pos<np.minimum(target,8)[:,None]
        cross=ordered_valid & ~same & ~local
        local |= cross & (np.cumsum(cross,axis=1)<=np.minimum(8,target-local.sum(axis=1))[:,None])
        nearby=ordered_valid & same & ~local
        local |= nearby & (np.cumsum(nearby,axis=1)<=(target-local.sum(axis=1))[:,None])
        remaining=ordered_valid & ~local
        local |= remaining & (np.cumsum(remaining,axis=1)<=(target-local.sum(axis=1))[:,None])
        assert np.array_equal(local.sum(axis=1),target)
        changed+=int(np.any(local!=geo,axis=1).sum());edge_count+=int(target.sum())
        local_geo+=int((same&geo).sum());local_biased+=int((same&local).sum())
        for dst,mask in zip(outputs,[geo,local]):
            block=np.zeros((nr,65),np.uint32);block[:,0]=target
            rows,cols=np.where(mask);slots=np.cumsum(mask,axis=1)[rows,cols]
            block[rows,slots]=ids[rows,cols];dst[lo:hi]=block
        for g in sample_ids[(sample_ids>=lo)&(sample_ids<hi)]:
            i=g-lo;orig=e[i,1:1+degree[i]]
            if len(orig):
                delta=np.asarray(raw[orig],dtype=np.float64)-np.asarray(raw[g],dtype=np.float64)
                exact=np.einsum('ij,ij->i',delta,delta)
                err=float(np.max(np.abs(exact-dist[i,:len(orig)])));max_distance_error=max(max_distance_error,err)
            for dst in outputs:
                selected=np.array(dst[g,1:1+target[i]])
                assert len(np.unique(selected))==target[i]
                assert set(map(int,selected))<=set(map(int,orig))
            sample_rows.append(int(g))
        peak=max(peak,total-cp.cuda.runtime.memGetInfo()[0])
        del dev_e,dev_dist;cp.get_default_memory_pool().free_all_blocks()
        if lo//32768%32==0:print(json.dumps(dict(done=hi,total=n,elapsed_s=time.perf_counter()-started)),flush=True)
    for dst in outputs:dst.flush()
    j=dict(complete=True,kind='GPU index construction only; not search timing',N=n,D=d,metric='raw squared L2',selection='geometry32: nearest 32; local32: nearest 8 overall, up to 8 additional cross-cluster, fill local then nearest remaining',same_degree=True,source_degree='min(canonical original degree,32)',same_original_edge_universe=True,new_edges=0,connectivity_repairs=0,connectivity_guaranteed=False,changed_nodes=changed,total_selected_edges=edge_count,same_cluster_edges_geometry=local_geo,same_cluster_edges_local=local_biased,independent_cpu_membership_checks=len(sample_rows),fp64_sample_max_distance_abs_error=max_distance_error,build_device_peak_total_used=peak,initial_device_total_used=total-free0,elapsed_s=time.perf_counter()-started,labels_sha256=sha(a.labels),packed_path=str(packed),packed_bytes=packed.stat().st_size,overlay_sha256={name:sha(out/name) for name in ['geometry32.u32','local32.u32']},script_sha256=sha(__file__))
    (out/'edge_audit.json').write_text(json.dumps(j,indent=2)+'\n');print(json.dumps(j),flush=True)

if __name__=='__main__':main()
