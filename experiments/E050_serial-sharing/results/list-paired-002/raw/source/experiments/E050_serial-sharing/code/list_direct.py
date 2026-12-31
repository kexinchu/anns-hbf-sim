"""T181 sensitivity only. Query-order SPANN L0 with no physical-list sort.
Retain baseline search, scores, arrival count, and slots, remeasure the planner.
"""
from list_shapes import *
import os
from time import perf_counter_ns
from list_spann50 import REPS,plan

def direct(h,offsets):
    t=perf_counter_ns()
    inv=np.arange(len(h))  # identity inverse for the unchanged score API
    n=offsets[h+1]-offsets[h]
    slots=np.cumsum(np.r_[0,n],dtype='i4')[:-1]
    return (perf_counter_ns()-t)/1e3,h,inv,n,slots

def main(out):
    assert os.sched_getaffinity(0)=={4}
    h,active,answers,starts,npages,counts,_=L.get('spann')
    offsets=np.r_[starts,starts[-1]+npages[-1]].astype('i4')
    origin=X/'results/list-spann-001'
    ids=json.loads((origin/'run.json').read_text())
    assert ids['status']=='completed'
    rows=[]
    for method,b in sorted(lookup):
        if method!='spann':continue
        path=origin/'raw/traces'/f'spann_b{b}_L0.npz'
        assert sha(path)==ids['raw_sha256'][str(path.relative_to(X.parents[1]))]
        with np.load(path) as z:t=dict(z)
        raw=np.zeros((len(t['batch']),2,REPS))
        spans=[]
        for j,(lo,hi) in enumerate(L.batches(method,b)):
            req=h[lo:hi][active[lo:hi]]
            for rep in range(-2,REPS):
                for do_sort in ((1,0) if (j+rep)%2 else (0,1)):
                    p=plan(req,offsets,False) if do_sort else direct(req,offsets)
                    if rep>=0:raw[j,do_sort,rep]=p[0]
                    if do_sort:sorted_p=p
                    else:ordered_p=p
            _,head,inv,n,slots=ordered_p
            assert np.array_equal(head[inv],req) and len(np.unique(slots[inv]))==len(req)
            v=np.column_stack((starts[head],n)).astype('u4')
            l,r=t['list_cuts'][j:j+2]
            np.testing.assert_array_equal(v[np.argsort(req,kind='stable')],t['spans'][l:r])
            np.testing.assert_array_equal(n,sorted_p[3][sorted_p[2]])
            spans.append(v)
        med=np.median(raw,axis=2)
        invalid=int(t['invalid'])
        prev=t['planner_us']
        t.update(variant='direct',spans=np.concatenate(spans),paired_direct_us=raw,
                 sorted_reference_sha=sha(path),planner_us=med[:,0] if not invalid else np.zeros(len(med)))
        t['pre_us']=t['base_pre_us']+t['planner_us']
        rows.append(dict(B=b,direct_us=t['planner_us'].sum(),paired_sorted_us=med[:,1].sum(),
                         main_sorted_us=prev.sum(),invalid=invalid,first_us=np.median(raw[:,0,:7],axis=1).sum(),
                         second_us=np.median(raw[:,0,7:],axis=1).sum()))
        save(out,t)
    with (out/'directory.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main(Path(sys.argv[1]))
