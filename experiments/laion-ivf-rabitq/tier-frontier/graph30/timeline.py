"""Construct the same HBF-controller trace from native BANG phase boundaries."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scale256/stream30'))
import media


def replay(spans, cuts):
    edges=np.searchsorted(cuts[:,0],spans[:,1],side='left')
    counts=np.diff(edges,prepend=0)
    assert edges[-1]==len(cuts) and counts.min()>0
    batches=len(spans)
    nstages=2*counts.max()+1
    gpu=np.zeros((batches,nstages),'f8')
    publish=np.full((batches,nstages,2),-1,'i8')
    demand=np.zeros((batches,nstages,2),'i8')
    node_rows=[]; physical=[]; local=[]; fixture=[]
    prev_cut=page_index=0
    for b,(end_cut,(begin,end)) in enumerate(zip(edges,spans)):
        row=cuts[prev_cut:end_cut]
        prev_cut=end_cut
        n=len(row)
        ready,sort_end,resume=row[:,:3].T
        assert ready[0]>=begin and resume[-1]<=end and np.all(sort_end>=ready) and np.all(resume>=sort_end)
        assert np.all(ready[1:]>=resume[:-1])
        gpu[b,:2*n:2]=(ready-np.r_[begin,resume[:-1]])/1.e6
        gpu[b,1:2*n:2]=(sort_end-ready)/1.e6
        gpu[b,2*n]=(end-resume[-1])/1.e6
        fixture.append(np.sum(resume-sort_end)/1.e6)

        nodes=row[:,3:]
        node_rows.append(np.where(nodes<0,0xffffffff,nodes))
        pages=np.sort(np.where(nodes<0,-1,nodes//3),axis=1)
        unique=pages>=0
        unique[:,1:] &= (pages[:,1:]!=pages[:,:-1])
        phys,idx=np.unique(pages[unique],return_inverse=True)
        lengths=unique.sum(1)
        ends=page_index+np.cumsum(lengths)
        pair=np.column_stack((ends-lengths,ends))
        publish[b,:2*n:2]=pair
        demand[b,1:2*n:2]=pair
        physical.append(phys.astype('i4'))
        local.append(idx.astype('i4'))
        page_index+=len(idx)
    page_counts=np.array([len(p) for p in physical],dtype='i8')
    flat=np.concatenate(local)
    packed=media.packed_trace(gpu,np.concatenate(physical),np.r_[0,np.cumsum(page_counts)],
            flat,publish,flat,demand,incremental=True)
    out=media.isolate(packed)
    assert out['no_tail']
    issues=np.asarray([s.returns for s in packed.single[(True,2**30)][2]])
    np.testing.assert_array_equal(issues,page_counts)
    return out['service_ms'],gpu.sum(1),issues,np.asarray(fixture),node_rows
