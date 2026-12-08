"""Dual-NVMe exact reranking of routed IMI cells. Direct I/O with page-aligned buffers."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, math, mmap, os, sys, time
import numpy as np

root = Path('/data/bigann1b-gate')
mode, phase = sys.argv[1:3]
probes = int(sys.argv[3])
if mode=='gpu':
    import cupy as xp
else:
    xp=np
layout=np.load(root/'imi-layout.npz')
counts,offsets=layout['counts'],layout['offsets']
centers=xp.asarray(np.load(root/'imi-centers.npz')['centers'])
norm=(centers**2).sum(2)
q=np.memmap(root/'query.bin','u1','r',offset=8,shape=(10000,128))
gt=np.memmap(root/'gt.bin','<u4','r',offset=8,shape=(10000,100))
paths=[root/'imi-runs/cells.bin',Path.home()/'bigann1b-imi-runs/cells.bin']
fds=[os.open(path,os.O_RDONLY|os.O_DIRECT) for path in paths]
record=np.dtype([('id','<u4'),('v','u1',128)])
io=ThreadPoolExecutor(16)

def read_cell(cell):
    n=int(counts[cell])
    size=((n*132+4095)//4096)*4096
    buffer=mmap.mmap(-1,size)
    got=os.preadv(fds[cell%2],[buffer],int(offsets[cell])*4096)
    assert got==size
    return np.frombuffer(buffer,dtype=record,count=n)

def search(i):
    z=xp.asarray(q[i],dtype='f4')
    d=[norm[j]-2*(centers[j]@z[j*64:j*64+64]) for j in (0,1)]
    score=(d[0][:,None]+d[1][None,:]).ravel()
    cutoff=xp.partition(score,probes-1)[probes-1]
    cells=xp.concatenate((xp.flatnonzero(score<cutoff),xp.flatnonzero(score==cutoff)))[:probes]
    if mode=='gpu':
        cells=cells.get()
    best_ids=[]; best_dist=[]
    for group in np.array_split(cells,math.ceil(probes/24)):
        blocks=list(io.map(read_cell,[int(c) for c in group if counts[c]]))
        if not blocks:continue
        batch=np.concatenate(blocks)
        v=xp.asarray(np.ascontiguousarray(batch['v']),dtype='f4')
        dist=xp.square(v-z).sum(axis=1)
        if mode=='gpu':dist=dist.get()
        # Include tied distances at each local cutoff for consistent ID-order ties.
        cut=np.partition(dist,min(9,len(dist)-1))[min(9,len(dist)-1)]
        keep=dist<=cut
        best_ids.extend(batch['id'][keep]);best_dist.extend(dist[keep])
    top=np.lexsort((best_ids,best_dist))[:10]
    return np.asarray(best_ids,dtype='u4')[top]

if phase=='quality':
    result=root/f'service-{mode}-{probes}-quality'
    predictions=np.lib.format.open_memmap(str(result)+'.partial.npy',mode='w+',dtype='u4',shape=(10000,10))
    start=time.monotonic()
    for i in range(10000):
        predictions[i]=search(i)
        if i%200==199:print(i+1,time.monotonic()-start,flush=True)
    predictions.flush()
    hits=np.array([np.isin(row,g[:10]).sum() for row,g in zip(predictions,gt)])
    os.replace(str(result)+'.partial.npy',str(result)+'.npy')
    print(json.dumps(dict(recall=hits.mean()/10,heldout=hits[2000:].mean()/10)),flush=True)
elif phase=='timing':
    rate,seed=int(sys.argv[4]),int(sys.argv[5])
    rng=np.random.default_rng(seed)
    def replay(duration, minimum):
        times=[]; due=0.
        while due<duration or len(times)<minimum:
            due+=rng.exponential(1/rate)
            times.append(due)
        ids=rng.permutation(np.arange(2000,10000))
        def job(i,arrival):
            pred=search(i)
            return time.monotonic()-arrival,int(np.isin(pred,gt[i,:10]).sum())
        t0=time.monotonic(); futures=[]
        with ThreadPoolExecutor(2) as pool:
            for j,t in enumerate(times):
                arrival=t0+t
                time.sleep(max(0,arrival-time.monotonic()))
                futures.append(pool.submit(job,int(ids[j%len(ids)]),arrival))
            values=[f.result() for f in futures]
        return values,len(values)/(time.monotonic()-t0)
    replay(60,1)
    values,throughput=replay(120,1000)
    name=root/f'timing-{mode}-{probes}-{rate}-{seed}.npz'
    np.savez(name,latency_s=[a for a,b in values],hits=[b for a,b in values],qps=throughput)
