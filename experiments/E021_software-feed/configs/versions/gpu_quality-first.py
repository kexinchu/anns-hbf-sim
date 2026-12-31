"""Score real live routing. Reading the replicated fixture here is for answers only."""
from pathlib import Path
import sys,os,gc,json
import numpy as np
import cupy as cp
E=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(E.parent/'E016_batch-flow/code'))
from bench import sq,q,BASE,physical_index,answers,truth,mem,sync
out=Path(sys.argv[1])
z=np.load(E/'results'/sys.argv[2]/'raw/checks.npz')
for k in ('rank','active','seed','n'):
    v=z['live_'+k]
    assert np.array_equal(v[:16],v[16:])
rank=z['live_rank'][:16].reshape(1024,35)
keep=z['live_active'][:16].reshape(1024,35)
seeds=z['live_seed'][:16].reshape(1024,10)
sq.B=4
s=sq.Search(BASE,resident_fixture=True)
offsets=np.load(BASE/'directory.npz')['record_offsets'].astype('i4')
pos,_=physical_index(offsets)
result=[];peak=mem()
data=[]
for j in range(16):
    start=j*64
    h=rank[start:start+64][keep[start:start+64]]
    positions=np.concatenate([pos[offsets[x]:offsets[x+1]] for x in h])
    unique=np.unique(positions)
    pages,counts=np.unique(positions>>2,return_counts=True)
    assert len(pages)==z['live_n'][j] and counts.sum()==s.counts[h].sum()
    masks=np.zeros(len(pages),'u1')
    np.bitwise_or.at(masks,np.searchsorted(pages,unique>>2),(1<<(unique&3)).astype('u1'))
    assert np.bitwise_count(masks).sum()==len(unique)
    for field,buf in [('pages.i32',pages.astype('i4')),('refs.i32',counts.astype('i4')),('mask.u8',masks)]:
        buf.tofile(out/f'{j}.{field}')
    for lo in range(start,start+64,4):
        sl=slice(lo,lo+4)
        active=keep[sl]
        heads=rank[sl][active]
        unique_heads,inverse=np.unique(heads,return_inverse=True)
        lengths=s.counts[heads]
        plan=dict(unique=unique_heads,inverse=inverse,counts=lengths,owner=np.where(active)[0].astype('i4'),
            ends=np.cumsum((lengths+63)//64,dtype='i4'),per_query=np.cumsum(active.sum(1),dtype='i4'),headkeys=seeds[sl])
        s.q.set(q[sl])
        u,d=s.fill([plan])
        got,_=s.score(plan,u,d)
        assert np.all(np.diff(np.sort(got,axis=1),axis=1)>0)
        result.extend(got);peak=max(peak,mem())
    data.append([j,len(pages),len(positions),len(unique),len(h)])
    print(*data[-1],peak,flush=True)
result=np.array(result)
hits=(result[:,:,None]==truth[:,None,:]).any(2).sum(1)
old=(answers[:1024,:,None]==truth[:,None,:]).any(2).sum(1)
same=(result==answers[:1024]).all(1)
assert old.sum()==9735
np.savez_compressed(out/'online.npz',answers=result,hits=hits,old=old,same=same,peak=peak,counts=np.array(data))
print('hits',hits.sum(),old.sum(),'same ordered',same.sum(),'lost',(hits<old).sum(),'improved',(hits>old).sum(),flush=True)
sync();os.close(s.fd);del s;gc.collect()
