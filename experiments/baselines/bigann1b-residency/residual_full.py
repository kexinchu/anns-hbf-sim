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
    # Read only the pages covering selected raw records; merge duplicate page reads.
    pages={}
    for c,p in zip(cs,ids):
        offset=int(s.offsets[c])*4096+int(p)*132
        for page in range(offset//4096,(offset+131)//4096+1):
            pages[(int(c%2),page)]=None
    def read(key):
        disk,page=key
        import mmap,os
        buf=mmap.mmap(-1,4096)
        assert os.preadv(s.fds[disk],[buf],page*4096)==4096
        return key,bytes(buf)
    pages=dict(s.io.map(read,pages))
    raw=[]
    for c,p in zip(cs,ids):
        offset=int(s.offsets[c])*4096+int(p)*132
        page,within=divmod(offset,4096)
        b=pages[(int(c%2),page)][within:within+132]
        if len(b)<132:b+=pages[(int(c%2),page+1)][:132-len(b)]
        raw.append(b)
    records=np.frombuffer(b''.join(raw),dtype=record)
    v=records['v'].astype('i4')
    exact=((v-s.q[i])**2).sum(1)
    return records['id'][np.lexsort((records['id'],exact))[:10]],len(pages)
for k in (100000,):
    hits=[];elapsed=[];pages=[];predictions=[]
    for i in range(10000):
        start=time.monotonic()
        pred,n=search(i,k)
        predictions.append(pred)
        elapsed.append(time.monotonic()-start);pages.append(n)
        hits.append(int(np.isin(pred,s.gt[i,:10]).sum()))
        if i%200==199:print(k,i+1,np.mean(hits)/10,flush=True)
    np.savez(s.root/f'residual-filtered-full-{s.probes}-{k}.npz',hits=hits,latency=elapsed,pages=pages,predictions=predictions)
