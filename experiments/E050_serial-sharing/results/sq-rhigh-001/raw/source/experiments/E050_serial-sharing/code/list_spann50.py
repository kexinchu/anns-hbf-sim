"""T181. Measure the changed part of original SPANN's route() and preserve the
same calibrated query/list score operations. No cross-owner sharing in L0.
"""
from list_shapes import *
import os
from time import perf_counter_ns
REPS=14

def plan(heads,offsets,share):
    tic=perf_counter_ns()
    if share:
        keys,inv=np.unique(heads,return_inverse=True)
    else:
        # Keep the same list-ID order, with a separate slot per request.
        order=np.argsort(heads,kind='stable')
        keys=heads[order];inv=np.empty_like(order);inv[order]=np.arange(len(order))
    npages=offsets[keys+1]-offsets[keys]
    slots=np.cumsum(np.r_[0,npages],dtype='i4')[:-1]
    return (perf_counter_ns()-tic)/1e3,keys,inv,npages,slots

def main(out):
    assert os.sched_getaffinity(0)=={4}
    h,active,answers,starts,npage,counts,_=L.get('spann')
    offsets=np.r_[starts,starts[-1]+npage[-1]].astype('i4')
    assert all(np.unique(row[x]).size==x.sum() for row,x in zip(h,active))
    data=[]
    (out/'dependencies.json').write_text(json.dumps({str(p):sha(p) for p in [
        L.T/'spann30_query.py',L.T/'spann30_query.cu',L.SD,L.SA,E/'code/list_layout.py',
        E/'code/list_spann.py',E/'code/list_paired.py',A/'analysis/grid.csv']},indent=2))
    for method,b in sorted(lookup):
        if method!='spann':continue
        z=parent(method,b)
        assert L.signature(answers)==str(z['answer_sha'])
        if 'answers' in z:np.testing.assert_array_equal(answers,z['answers'])
        raw=np.zeros((len(z['batch']),2,REPS))
        spans=[];sizes=[];lists=[];scratch=[]
        for j,(lo,hi) in enumerate(L.batches('spann',b)):
            requested=h[lo:hi][active[lo:hi]]
            for rep in range(-2,REPS):
                for shared in ((1,0) if (rep+j)%2 else (0,1)):
                    row=plan(requested,offsets,shared)
                    if rep>=0:raw[j,shared,rep]=row[0]
                    if shared:one=row
                    else:zero=row
            _,keys,inv,s,slots=zero
            assert len(keys)==len(requested)==len(np.unique(slots[inv]))
            assert np.array_equal(keys[inv],requested) and np.array_equal(one[1][one[2]],requested)
            np.testing.assert_array_equal(s[inv],one[3][one[2]])
            np.testing.assert_array_equal(one[3],npage[one[1]])
            l,r=z['list_cuts'][j:j+2]
            np.testing.assert_array_equal(z['spans'][l:r],np.column_stack((starts[one[1]],one[3])))
            assert counts[keys].sum()==z['scored_n'][j]
            spans.append(np.column_stack((starts[keys],s)).astype('u4'))
            sizes.append(int(s.sum()));lists.append(len(keys))
            scratch.append(int((100+80*((counts[keys]+63)//64)).sum()))
        assert sum(sizes)==10164167 and sum(lists)==32409
        med=np.median(raw,axis=2)
        # Legacy route() already performs the L1 plan. Remove at most its
        # previously charged host residual. If events hide any planner cost,
        # the new timings below charge that work in both arms.
        cap_only=bool(z.get('capacity_only',False))
        if b==1:med[:,0]=med[:,1]
        base=z['pre_us']-np.minimum(med[:,1],z['pre_host_us'])
        if cap_only:med*=0
        for i,lv in enumerate(('L0','L1')):
            t=serialize(z,lv)
            t.update(pre_us=base+med[:,i],planner_us=med[:,i],base_pre_us=base,
                     parent_pre_us=z['pre_us'],parent_pre_host_us=z['pre_host_us'],
                     paired_directory_us=raw,invalid=int(cap_only))
            if i==0:
                t.update(spans=np.concatenate(spans),cuts=np.r_[0,np.cumsum(sizes,dtype='i8')],
                         list_cuts=np.r_[0,np.cumsum(lists,dtype='i8')])
            pmax=np.diff(t['cuts']).max()
            t['max_pages']=pmax
            priv=4096*pmax+b*(512*4+35*24+10*12+4)+max(scratch)
            if not cap_only:
                assert priv-4096*pmax==z['private_bytes']-4096*np.diff(z['cuts']).max()
            else:
                # The old B256 record only carried payload. Also charge the
                # largest observed resident set, even though pages alone are too large.
                t['shared_bytes']=int(parent('spann',160)['shared_bytes'])
            t['private_bytes']=priv
            save(out,t)
            data.append(dict(B=b,level=lv,planner_us=float(med[:,i].sum()),orig_us=float(z['pre_us'].sum()),
                             delta_pre_us=float(t['pre_us'].sum()-z['pre_us'].sum()),invalid=cap_only,
                             first_half_us=float(np.median(raw[:,i,:REPS//2],axis=1).sum()),
                             second_half_us=float(np.median(raw[:,i,REPS//2:],axis=1).sum())))
    with (out/'directory.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

if __name__=='__main__':main(Path(sys.argv[1]))
