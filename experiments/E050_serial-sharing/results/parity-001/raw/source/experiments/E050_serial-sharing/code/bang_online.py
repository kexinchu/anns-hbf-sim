"""T180. Real CUDA lookup, issue list and owner map for each frozen graph wave."""
import csv,ctypes as ct,json,sys
from pathlib import Path
import numpy as np
X=Path('experiments/E050_serial-sharing')
A=X.parent/'E049_original-serial'
E=X.parent/'E047_h200-comparison'
sys.path.insert(0,str(E/'code'))
from graph_trace import FROZEN, DATA, field, windows, sha, recall, PER_LANE
N=1024
ITER=5
seen_hashes={}

def verify(p):
    run=json.loads((p.parent.parent/'run.json').read_text())
    assert run['status']=='completed' and run['raw_sha256'][str(p)]==sha(p)
    seen_hashes[str(p)]=sha(p)
    return p

def load(libpath):
    f=ct.CDLL(str(verify(libpath))).measure
    f.argtypes=[ct.c_int]*4+[ct.c_void_p]*10
    f.restype=ct.c_int
    return f

def measure(f,x,width,edges,l1,iterations=ITER):
    b=x.shape[1]
    assert x.dtype==np.int32 and x.flags.c_contiguous and x.shape[0]==edges[-1]
    assert width.dtype==edges.dtype==np.int32 and len(width)+1==len(edges)
    pages=np.empty_like(x,dtype='u4')
    owners=np.empty_like(pages)
    counts=np.empty(len(x),dtype='u4')
    times=np.empty((iterations,2,len(width)),dtype='f8')
    wall=np.empty((iterations,2),dtype='f8')
    total=np.empty_like(wall)
    alloc=np.zeros(1,dtype='u8')
    arrays=[width,edges,x,pages,owners,counts,times,wall,total,alloc]
    assert all(u.flags.c_contiguous for u in arrays)
    err=f(b,len(width),iterations,int(l1),*(a.ctypes.data for a in arrays))
    assert err==0,err
    assert np.all(counts<=b) and np.all(times>0) and np.all(wall>0)
    return pages,owners,counts,times,wall,total,int(alloc[0])

def verify_slots(x,width,edges,l1,pages,owners,counts):
    # Per-batch global slot indices, row-local issue order. Verify same-wave
    # sharing, earlier-wave hits, historical visibility and every parent offset.
    flat_pages=pages[np.arange(x.shape[1])[None,:]<counts[:,None]]
    row_batch=np.repeat(np.arange(len(width),dtype='i4'),np.diff(edges))
    starts=np.r_[np.int64(0),np.cumsum(counts,dtype='i8')]
    first=starts[edges[:-1]]
    end=starts[edges[1:]]
    row,q=np.nonzero(x>=0)
    parent=x[row,q].astype('i8')
    slots=owners[row,q].astype('i8')
    absolute=slots//3+first[row_batch[row]]
    assert (absolute<starts[row+1]).all()
    assert np.all(owners[x<0]==0xffffffff)
    np.testing.assert_array_equal(parent,flat_pages[absolute].astype('i8')*3+slots%3)
    address=row_batch[row].astype('i8')
    if not l1:address=address*1024+q
    request=address*10000000+(parent//3)
    _,index,inv=np.unique(request,return_index=True,return_inverse=True)
    inv=inv.ravel()
    assert len(index)==len(flat_pages)
    np.testing.assert_array_equal(np.sort(absolute[index]),np.arange(len(index)))
    np.testing.assert_array_equal(absolute,absolute[index][inv])
    assert np.all(starts[row[index]]<=absolute[index])
    np.testing.assert_array_equal(np.bincount(row[index],minlength=len(x)),counts)
    return flat_pages,row_batch,starts,int((end-first).max())

def smoke(f):
    for b in [1,3,31,32,33,96,320,384,448,1024]:
        rng=np.random.default_rng(171+b)
        x=rng.integers(0,30000000,size=(11,b),dtype=np.int32)
        x[:3,:]=np.array([29999999,29999998,29999997],dtype='i4')[:,None]
        x[5,:]=x[4,:]
        x[6,::3]=-1
        x[9:,b//2+1:]=-1
        width=np.asarray([b,b//2+1],dtype='i4')
        edges=np.asarray([0,9,11],dtype='i4')
        for l1 in [False,True]:
            vals=measure(f,x,width,edges,l1,iterations=1)
            verify_slots(x,width,edges,l1,*vals[:3])
    print('pass: synthetic repeated page, ragged tail, partial warp, max parent ID, inactive owners',flush=True)

def shape(nodes,b):
    width=np.array([min(b,N-i) for i in range(0,N,b)],dtype='i4')
    edges=[0]
    parts=[]
    for i in range(0,N,b):
        x=nodes[i:i+b].T
        x=x[(x>=0).any(axis=1)]
        parts.append(np.pad(x,((0,0),(0,b-x.shape[1])),constant_values=-1))
        edges.append(edges[-1]+len(x))
    return np.ascontiguousarray(np.vstack(parts),dtype='i4'),width,np.array(edges,dtype='i4')

def get_prior(b,r):
    hfile=verify(E/'results'/r['parent_run']/'raw'/f'bang_b{b}.json')
    h=json.loads(hfile.read_text())
    src=Path(h['source'])
    assert sha(src)==h['source_sha']
    seen_hashes[str(src)]=sha(src)
    with np.load(src) as z: old=dict(z)
    assert int(old['B'])==b and len(old['pages'])==h['npages']
    assert h['recall']==float(old['recall'])==float(r['recall'])
    return old

def save_csv(file,log):
    with file.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(log[0]))
        w.writeheader();w.writerows(log)

def main(out,build):
    lib=load(build/'planner.so')
    smoke(lib)
    nodes,ids,_=windows(FROZEN,4)
    gt=np.load(DATA/'scale/data/30m.gt.npy',mmap_mode='r')[256:1280]
    assert recall(ids,gt)==9737/10240 and (nodes>=0).sum()==90160
    grid=A/'analysis/grid.csv'
    for p in [*map(lambda s:field(FROZEN,s),('cuts','spans','ids')),grid,DATA/'scale/data/30m.gt.npy',
              E/'code/graph_trace.py',E/'code/graph_native.py']:
        seen_hashes[str(p)]=sha(p)
    selection={int(r['B']):r for r in csv.DictReader(grid.open()) if r['method']=='bang'}
    order=[384,448,256,512,320,1024,128,64,32,16,8,4,2,1]
    assert sorted(order)==sorted(selection)
    traces=out/'traces';traces.mkdir()
    audit=out/'owners';audit.mkdir()
    log=[];detail=[];batch_log=[]
    for bi,b in enumerate(order):
        old=get_prior(b,selection[b])
        x,width,edges=shape(nodes,b);nb=len(width)
        # E047 applied the bandwidth floor separately to each phase.
        def original(k):
            return np.maximum(old[k+'_us'],old[k+'_host_us']+old[k+'_bytes']/4.8e6)
        pre=original('pre');post=original('post')+original('overlap')
        old_peak=int(np.diff(old['cuts'][np.r_[0,np.cumsum(np.bincount(old['batch']))]]).max())
        assert old['private_bytes']==b*PER_LANE+5+old_peak*4112
        for l1 in ([True,False] if bi%2==0 else [False,True]):
            level='L1' if l1 else 'L0'
            name=f'bang_b{b}_{level}'
            page,owner,counts,meas,wall,event,alloc=measure(lib,x,width,edges,l1)
            pages,batch,starts,peak=verify_slots(x,width,edges,l1,page,owner,counts)
            # Events include the batch reset. If host time is higher than the
            # device interval, proportionally distribute the measured residual.
            paid=meas*np.maximum(1,wall/meas.sum(axis=2))[:,:,None]
            planner,sync=np.median(paid,axis=0)
            for it in range(ITER):
                for mode in (0,1):
                    detail.append(dict(B=b,level=level,repeat=it,fence=mode,
                        event_us=event[it,mode],wall_us=wall[it,mode],billed_us=paid[it,mode].sum()))
            for j in range(nb):
                batch_log.append(dict(B=b,level=level,batch=j,size=width[j],waves=edges[j+1]-edges[j],
                                      planner_us=planner[j],sync_us=sync[j]))
            keep=counts>0
            cuts=np.r_[np.int64(0),np.cumsum(counts[keep],dtype='i8')]
            if l1:
                np.testing.assert_array_equal(counts[keep],np.diff(old['cuts']))
                np.testing.assert_array_equal(batch[keep],old['batch'])
                np.testing.assert_array_equal(pages,old['pages'])
                p,q=pre.copy(),post.copy()
            else:
                assert len(pages)==90160 and np.all(keep)
                # There are two all-hit sharing waves in the 14 shapes. In L0
                # they also issue pages. E047 already placed their unchanged
                # application work in the preceding round of the same batch.
                l1_counts=np.load(audit/f'bang_b{b}_L1.npz')['counts'] if (audit/f'bang_b{b}_L1.npz').exists() else None
                if l1_counts is None:
                    rows,cols=np.nonzero(x>=0)
                    keys=batch[rows].astype('i8')*10000000+x[rows,cols]//3
                    _,ix=np.unique(keys,return_index=True)
                    l1_counts=np.bincount(rows[ix],minlength=len(x))
                ok=l1_counts>0
                np.testing.assert_array_equal(batch[ok],old['batch'])
                np.testing.assert_array_equal(l1_counts[ok],np.diff(old['cuts']))
                p=np.zeros(len(batch));q=p.copy()
                p[ok]=pre;q[ok]=post
            active=batch[keep]
            waves=np.diff(edges)
            # W1 is strictly additive. Use each batch's measured total, spread
            # over its waves. Charge any directory-only wave in the prior post.
            base=planner[batch]/waves[batch];extra=base[keep]
            assert keep[edges[:-1]].all()
            for j in np.flatnonzero(~keep):
                extra[np.searchsorted(np.flatnonzero(keep),j)-1]+=base[j]
            np.testing.assert_allclose(np.bincount(active,extra),planner)
            np.testing.assert_allclose(np.bincount(active,p+q),np.bincount(old['batch'],pre+post))
            d=dict(method='bang',B=b,level=level,recall=float(old['recall']),pages=pages,cuts=cuts,
                batch=active,useful_bytes=old['useful_bytes'],shared_bytes=old['shared_bytes'],
                private_bytes=int(b*PER_LANE+5+peak*4112+alloc),pre_us=p+extra,post_us=q,
                planner_us=extra,sync_batch_us=sync,planner_bytes=alloc,
                raw_batch_us=np.bincount(old['batch'],pre+post))
            assert d['private_bytes']+d['shared_bytes']+int(counts.max())*32<=7*2**30
            np.savez(traces/(name+'.npz'),**d)
            np.savez(audit/(name+'.npz'),owner=owner,counts=counts,edges=edges,width=width,
                     events=meas,wall=wall,total=event,paid=paid)
            log.append(dict(B=b,level=level,batches=nb,waves=len(x),issued_rounds=len(active),pages=len(pages),
                peak_pages=peak,planner_bytes=alloc,planner_us=planner.sum(),sync_us=sync.sum(),
                planner_per_batch=planner.mean(),planner_per_wave=planner.sum()/len(x),
                sync_per_wave=sync.sum()/len(x),app_without_planner_us=(p+q).sum(),
                app_with_planner_us=(p+q).sum()+planner.sum()))
            print(name,log[-1],flush=True)
    save_csv(out/'summary.csv',log);save_csv(out/'batches.csv',batch_log);save_csv(out/'repeats.csv',detail)
    (out/'inputs.json').write_text(json.dumps(seen_hashes,indent=2)+'\n')

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
