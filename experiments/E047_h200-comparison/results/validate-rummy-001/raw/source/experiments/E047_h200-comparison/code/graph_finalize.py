"""Select complete median-cost BANG observations, verify trace and residency caps."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from graph_trace import (BATCHES,DATA,FROZEN,N,PER_LANE,PREV,SHARED,
                         field,make,occupancy,recall,sha,windows)

def write(path, rows):
    with path.open('x') as f:
        w=csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def check(b, trace, frozen, memories):
    cuts=trace['cuts']; rounds=trace['batch']
    assert np.all(np.diff(cuts)>0) and np.all(np.diff(cuts)<=b)
    np.testing.assert_array_equal(np.unique(rounds),np.arange((N+b-1)//b))
    assert all(trace[k].dtype==np.float64 and np.isfinite(trace[k]).all() and trace[k].min()>=0
               for k in trace if k.endswith('_us') or k in ('pre_bytes','overlap_bytes','post_bytes'))
    for tag in ('pre','overlap','post'):
        assert np.all(trace[tag+'_us']>=trace[tag+'_host_us'])
    assert trace['pages'].dtype==np.uint32 and trace['cuts'].dtype==np.int64
    assert trace['batch'].dtype==np.int32 and trace['useful_bytes'].dtype==np.int64
    sizes=[]
    for i,start in enumerate(range(0,len(frozen),b)):
        ch=frozen[start:start+b]
        seen=set()
        ids=set()
        j=int(np.searchsorted(rounds,i))
        for wave in ch.T:
            live=wave[wave>=0].tolist()
            ids.update(live)
            reads=sorted(set(k//3 for k in live)-seen)
            if reads:
                assert rounds[j]==i and trace['pages'][cuts[j]:cuts[j+1]].tolist()==reads
                j+=1
                seen.update(reads)
        assert j==np.searchsorted(rounds,i+1)
        assert len(ids)*1024==trace['useful_bytes'][i]
        sizes.append(len(seen))
    shared=trace['shared_bytes']
    cmd=int(max(np.diff(cuts)))*32
    private=trace['private_bytes']
    assert private==801337*b+5+max(sizes)*4112
    assert shared+b*PER_LANE+5>=max(memories)
    assert sum(sizes)==len(trace['pages'])
    limit=7*2**30
    maxw=(limit-shared)//(private+cmd)
    used=shared+maxw*(private+cmd)
    assert used<=limit<used+private+cmd
    return dict(B=b,shared=shared,private_plus_queues=private+cmd,queue_bytes=cmd,
                max_w=maxw,used_at_max_w=used,free_at_max_w=limit-used,over_at_next_w=used+private+cmd-limit)

def main(raw,runs):
    native=[run/'native' for run in runs]
    assert len(native)==3
    for run in runs:
        assert json.loads((run.parent/'run.json').read_text())['status']=='completed'
    gt=np.load(DATA/'scale/data/30m.gt.npy',mmap_mode='r')[256:1280]
    frozen,ids,_=windows(FROZEN,4)
    truth=recall(ids,gt)
    info=json.loads(field(FROZEN,'summary.json').read_text())
    assert truth==info['recall']==0.95087890625 and info['exact_fp64_max_excess']==0
    assert hashlib.sha256(gt.tobytes()).hexdigest()==info['gt_sha256']
    groups={int(b):native if b>=128 else native[:1] for b in BATCHES}
    shared=max(occupancy(n,b)-b*PER_LANE-5 for b in BATCHES for n in groups[b])
    assert shared>=SHARED
    paths=[field(FROZEN,s) for s in ('summary.json','ids','cuts','spans')]+[PREV]+[r.parent/'run.json' for r in runs]
    (raw/'inputs.json').write_text(json.dumps(dict(sha256={str(p):sha(p) for p in paths},
        pq_and_pivots=SHARED,runtime_and_slack=shared-SHARED,private_per_lane=PER_LANE),indent=2)+'\n')
    out=raw/'traces';out.mkdir()
    rows=[]; reps=[]; capacity=[]
    for b in sorted(groups):
        observed=[]
        for n in groups[b]:
            trace,diag=make(b,n,frozen,truth,gt,shared)
            diag['run']=n.parents[1].name
            observed.append((trace,diag))
        observed.sort(key=lambda x:x[1]['app_us'])
        trace,diag=observed[len(observed)//2]
        for x,d in observed:
            for k in ['pages','cuts','batch','useful_bytes','recall','pre_bytes','overlap_bytes','post_bytes']:
                np.testing.assert_array_equal(x[k],trace[k])
            d['chosen']=int(x is trace)
            reps.append(d)
        mem=check(b,trace,frozen,[occupancy(n,b) for n in groups[b]])
        with (out/f'bang_b{b}.npz').open('xb') as f:
            np.savez(f,**trace)
        rows.append(diag);capacity.append(mem)
        print('validated B',b,diag['run'],'app us',diag['app_us'],'legal W <=',mem['max_w'],flush=True)
    write(raw/'calibration.csv',rows)
    write(raw/'repeats.csv',reps)
    write(raw/'capacity.csv',capacity)

if __name__=='__main__':
    main(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
