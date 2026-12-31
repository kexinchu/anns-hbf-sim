"""Append the terminal B64 window to six measured B160 batches."""
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0, 'experiments/E047_h200-comparison/code')
from graph_finalize import write,check
from graph_trace import DATA,FROZEN,N,PER_LANE,SHARED,field,make,occupancy,recall,sha,windows

GRID = (160,)

def append_tail(d,tail):
    # Terminal partial batches are exactly the final queries of the
    # corresponding power-of-two archive, with their own query-dependent costs.
    width=int(tail['B'])
    b=int(d['B'])
    assert width==N%b and len(d['useful_bytes'])==N//b
    j=np.searchsorted(tail['batch'],N//width-1)
    n=int(tail['cuts'][j])
    assert (tail['batch'][j:]==N//width-1).all()
    assert len(tail['pages'])-n < d['private_bytes']//4112
    out=dict(d)
    out['pages']=np.r_[d['pages'],tail['pages'][n:]]
    out['cuts']=np.r_[d['cuts'],tail['cuts'][j+1:]-n+len(d['pages'])]
    out['batch']=np.r_[d['batch'],np.full(len(tail['batch'])-j,N//b,dtype=np.int32)]
    out['useful_bytes']=np.r_[d['useful_bytes'],tail['useful_bytes'][-1:]]
    for prefix in ('pre','overlap','post'):
        for suffix in ('_us','_host_us','_bytes'):
            k=prefix+suffix
            out[k]=np.r_[d[k],tail[k][j:]]
    assert int(1+out['batch'].max())==len(out['useful_bytes'])==(N+b-1)//b
    return out

def main(raw,run,primary):
    assert all(json.loads((p.parent/'run.json').read_text())['status']=='completed' for p in (run,primary))
    gt=np.load(DATA/'scale/data/30m.gt.npy',mmap_mode='r')[256:1280]
    frozen,ids,_=windows(FROZEN,4)
    truth=recall(ids,gt)
    assert truth==0.95087890625
    for directory in (run,primary):
        index=json.loads((directory.parent/'run.json').read_text())['raw_sha256']
        for file in (list(run.glob('repeat*/*')) if directory==run else [primary/'inputs.json',primary/'traces/bang_b64.npz']):
            assert index[str(file)]==sha(file),file
    base=json.loads((primary/'inputs.json').read_text())
    reps=[run/f'repeat{i}' for i in range(3)]
    shared=max(SHARED+base['runtime_and_slack'],max(occupancy(r,b)-b*PER_LANE-5 for b in GRID for r in reps))
    paths=[field(FROZEN,s) for s in ('ids','spans','cuts')]+[p.parent/'run.json' for p in (run,primary)]
    paths.extend([primary/'traces/bang_b64.npz',*(Path('experiments/E047_h200-comparison/code')/f for f in ['graph_trace.py','graph_native.py','graph_finalize.py'])])
    (raw/'inputs.json').write_text(json.dumps(dict(sha256={str(p):sha(p) for p in paths},
        pq_and_pivots=SHARED,runtime_and_slack=shared-SHARED,private_per_lane=PER_LANE),indent=2)+'\n')
    out=raw/'traces';out.mkdir()
    logs=[]; capacity=[]; chosen=[]
    for b in GRID:
        take=N//b*b
        width=N-take
        with np.load(primary/'traces'/f'bang_b{width}.npz') as file:
            tail=dict(file)
        group=[]
        for r in reps:
            prefix,diag=make(b,r,frozen[:take],truth,gt[:take],shared)
            x=append_tail(prefix,tail)
            times=sum(x[k+'_us'] for k in ['pre','overlap','post'])
            app=np.bincount(x['batch'],weights=times)
            row=dict(B=b,rep=r.name,recall=truth,full_queries=take,tail_queries=width,
                     native_prefix_recall=diag['native_recall'],prefix_mean_us=diag['app_us'],
                     tail_us=app[-1],app_us=app.mean(),app_query_weighted_us=np.average(app,weights=[b]*(N//b)+[width]),
                     no_ftl_gpu_qps=N*1e6/app.sum(),pages_per_q=len(x['pages'])/N,
                     distinct_vectors_per_q=x['useful_bytes'].sum()/(N*1024),rounds_per_batch=len(times)/len(app))
            np.savez(raw/(r.name+'.npz'),**x)
            group.append((x,row))
        group.sort(key=lambda item:item[1]['app_us'])
        trace,diag=group[1]
        for x,row in group:
            for k in ('pages','cuts','batch','useful_bytes','pre_bytes','overlap_bytes','post_bytes'):
                np.testing.assert_array_equal(x[k],trace[k])
            row['chosen']=int(x is trace);logs.append(row)
        mem=check(b,trace,frozen,[occupancy(r,b) for r in reps])
        capacity.append(mem);chosen.append(diag)
        with (out/f'bang_b{b}.npz').open('xb') as f:
            np.savez(f,**trace)
        print('verified',diag,'capacity',mem,flush=True)
    write(raw/'calibration.csv',chosen)
    write(raw/'repeats.csv',logs)
    write(raw/'capacity.csv',capacity)

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
