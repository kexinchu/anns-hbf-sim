"""Measure resident PQ candidate filtering plus direct-IO raw reranking."""
import sys
sys.argv=['service.py','gpu','load',sys.argv[1]]
import service as s
import cupy as cp
import numpy as np
import json,time
from pathlib import Path
folders=[s.root/'imi-runs',Path.home()/'bigann1b-imi-runs']
codes=[cp.asarray(np.memmap(p/'residual-filter.bin','u1','r').reshape(-1,4)) for p in folders]
starts=[np.cumsum(s.counts[d::2])-s.counts[d::2] for d in range(2)]
centers=cp.asarray(np.load(s.root/'residual-filter-subcenters.npy'))
record=s.record
import ctypes
native=ctypes.CDLL(str(s.root/'gather_records.so'))
native.gather_records.argtypes=[ctypes.c_void_p]*4+[ctypes.c_size_t]
native.gather_records.restype=None
def search(i,k):
    z=cp.asarray(s.q[i],dtype='f4')
    d=[s.norm[j]-2*s.centers[j]@z[j*64:j*64+64] for j in (0,1)]
    score=(d[0][:,None]+d[1][None,:]).ravel()
    cut=cp.partition(score,s.probes-1)[s.probes-1]
    cells=cp.concatenate([cp.flatnonzero(score<cut),cp.flatnonzero(score==cut)])[:s.probes].get()
    chunks=[]; cell_ids=[]; local_ids=[]
    for c in cells:
        n=int(s.counts[c]); start=int(starts[c%2][c//2])
        chunks.append(codes[c%2][start:start+n])
        cell_ids.append(np.full(n,c,dtype='u4')); local_ids.append(np.arange(n,dtype='u4'))
    code=cp.concatenate(chunks)
    route_centers=cp.concatenate((s.centers[0,cp.asarray(cells//1024)],s.centers[1,cp.asarray(cells%1024)]),axis=1)
    residual_query=(z-route_centers).reshape(-1,8,1,16)
    table=((centers[None]-residual_query)**2).sum(3)
    route_ids=cp.repeat(cp.arange(len(cells)),cp.asarray(s.counts[cells]))
    dist=cp.zeros(len(code),'f4')
    for j in range(8):
        label=(code[:,j//2] >> (4*(j%2)))&15
        dist+=table[route_ids,j,label]
    selected=cp.argpartition(dist,min(k,len(dist))-1)[:min(k,len(dist))].get()
    cs=np.concatenate(cell_ids)[selected]; ids=np.concatenate(local_ids)[selected]
    disk_stride=1<<40
    byte_offsets=s.offsets[cs]*4096+ids.astype('i8')*132
    page_numbers=byte_offsets//4096
    within=byte_offsets%4096
    keys=(cs.astype('i8')%2)*disk_stride+page_numbers
    crossing=within+132>4096
    page_keys=np.unique(np.concatenate((keys,keys[crossing]+1)))
    extents=[]
    for key in page_keys:
        disk,page=divmod(int(key),disk_stride)
        if extents and extents[-1][0]==disk and page-(extents[-1][1]+extents[-1][2])<=8 and page-extents[-1][1]<256:
            extents[-1]=(disk,extents[-1][1],page-extents[-1][1]+1)
        else:
            extents.append((disk,page,1))
    def read_extent(extent):
        disk,first,length=extent
        import mmap,os
        size=length*4096
        with mmap.mmap(-1,size) as buffer:
            assert os.preadv(s.fds[disk],[buffer],first*4096)==size
            return disk,first,bytes(buffer)
    page_data=np.empty((len(page_keys),4096),dtype='u1')
    for disk,first,data in s.io.map(read_extent,extents):
        low=np.searchsorted(page_keys,disk*disk_stride+first)
        high=np.searchsorted(page_keys,disk*disk_stride+first+len(data)//4096)
        positions=page_keys[low:high]-(disk*disk_stride+first)
        page_data[low:high]=np.frombuffer(data,dtype='u1').reshape(-1,4096)[positions]
    page_indices=np.ascontiguousarray(np.searchsorted(page_keys,keys),dtype='i8')
    within=np.ascontiguousarray(within,dtype='i8')
    raw=np.empty((len(keys),132),dtype='u1')
    native.gather_records(page_data.ctypes.data,page_indices.ctypes.data,within.ctypes.data,raw.ctypes.data,len(keys))
    records=raw.reshape(-1).view(record)
    pages=page_keys
    v=cp.asarray(np.ascontiguousarray(records['v']),dtype='f4')
    exact=((v-cp.asarray(s.q[i],dtype='f4'))**2).sum(1)
    selected=cp.argpartition(exact,9)[:10]
    chosen=selected.get()
    distances=exact[selected].get()
    return records['id'][chosen[np.lexsort((records['id'][chosen],distances))]],len(pages)

if __name__ == '__main__':
    predictions=np.lib.format.open_memmap(s.root/'gpu-native-50k-quality.partial.npy',mode='w+',dtype='u4',shape=(10000,10))
    hits=[]; durations=[]
    for i in range(10000):
        begin=time.monotonic()
        predictions[i]=search(i,50000)[0]
        durations.append(time.monotonic()-begin)
        hits.append(int(np.isin(predictions[i],s.gt[i,:10]).sum()))
        if i%200==199:
            predictions.flush()
            print(i+1,np.mean(hits)/10,flush=True)
    predictions.flush()
    import os
    os.replace(s.root/'gpu-native-50k-quality.partial.npy',s.root/'gpu-native-50k-quality.npy')
    np.savez(s.root/'gpu-native-50k-quality.npz',hits=hits,service_s=durations)
