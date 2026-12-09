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
    # Hypothetical striped mapping for model sensitivity, not measured HBF placement.
    return np.bincount(page_keys % 1024,minlength=1024),len(page_keys)
if __name__ == '__main__':
    for budget in (50000,100000):
        hist=np.empty((10000,1024),dtype='u4');counts=np.empty(10000,dtype='u4')
        for i in range(10000):
            hist[i],counts[i]=search(i,budget)
            if i%1000==999:print(budget,i+1,flush=True)
        np.savez_compressed(s.root/f'candidate-bank-sensitivity-{budget}.npz',striped_1024_counts=hist,page_counts=counts,mapping='page_key modulo 1024, hypothetical only')
