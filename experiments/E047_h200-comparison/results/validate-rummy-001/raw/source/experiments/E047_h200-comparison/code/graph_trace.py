"""BANG T171. Frozen E046 parent choices and directly calibrated B-dependent control."""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys
import numpy as np
from graph_native import BATCHES, DATA, GRAPH, sha

T = 127
N = 1024
GRID_SPEED = 67 / 14.56128
SHARED = 30_000_000*128 + 256*512*4 + 129*4 + 512*4
# bang_alloc and graph_page::init, adapter's 4100 B per query included.
PER_LANE = (512*4 + 10*8 + 128*256*4 + 77*9 + 4 + 2*4 + 5*65*4 +
            2*4 + 399888 + 4 + 4 + 127*(512*4 + 16) + 4100)
FROZEN = GRAPH/'test.L77.r3.m2'
PREV = Path('experiments/E046_motivation-sg3/results/bang-001/raw/traces/bang_pq128_l077_r3.npz')

def field(stem,name):
    return Path(f'{stem}.{name}')

def windows(stem, b, query_count=N):
    spans=np.fromfile(field(stem,'spans'),'<i8').reshape(query_count//b,2)
    waves=np.fromfile(field(stem,'cuts'),'<i8').reshape(-1,b+3)
    assert np.all(waves[:,0]<=waves[:,1]) and np.all(waves[:,1]<=waves[:,2])
    assert np.all(waves[:-1,2]<=waves[1:,0])
    groups=np.split(waves,np.searchsorted(waves[:,0],spans[:-1,1]))
    ordered=np.full((query_count,T),-1,dtype=np.int64)
    costs=[]
    for i,(group,(st,end)) in enumerate(zip(groups,spans)):
        assert group[0,0]>=st and group[-1,2]<=end
        ordered[i*b:(i+1)*b,:len(group)]=group[:,3:].T
        prices=np.zeros((len(group),3))
        prices[:,0]=group[:,0]-np.r_[st,group[:-1,2]]
        prices[:,1]=group[:,1]-group[:,0]
        prices[-1,2]=end-group[-1,2]
        assert prices.sum()+(group[:,2]-group[:,1]).sum()==end-st
        costs.append(prices/1e3)
    ids=np.fromfile(field(stem,'ids'),'<u8').reshape(query_count,10)
    assert np.all((ids[:,:,None]==ordered[:,None,:]).any(2))
    assert np.all((ordered>=-1)&(ordered<30_000_000))
    assert np.all(ordered[:,0]==143640)
    assert not ((ordered[:,1:]>=0)&(ordered[:,:-1]<0)).any()
    return ordered,ids,costs

def calibration(stem,b):
    """Price only CUPTI activities. All non-device time comes from unprofiled windows."""
    data=np.fromfile(field(stem,'kernels'),'<u8').reshape(-1,4)
    data=data[np.argsort(data[:,0],kind='stable')].astype(np.int64)
    ends=np.flatnonzero(data[:,2]==8)+1
    assert len(ends)==max(128,b)//b and ends[-1]==len(data)
    ans=[]
    for part in np.split(data,ends[:-1]):
        count=np.sum(part[:,2]==10)
        expected=np.r_[[9]*7,[10,0,9,1,2,3],np.tile([4,5,10,9,1,9,2,6],count-1),7,8]
        np.testing.assert_array_equal(part[:,2],expected)
        grid=part[:,3]
        assert (grid[expected!=9]==b).all() and (grid[expected==9]==0).all()
        raw=(part[:,1]-part[:,0])/1e3
        # CUPTI pass lacks a forced fence after independent sort. Use only the
        # device time of each activity. The unprofiled pass contains that fence.
        speed=np.clip((GRID_SPEED*24/132)*np.minimum(grid,132)/np.maximum(1,np.minimum(grid,24)),1,GRID_SPEED)
        projected=np.where(expected==9,raw/GRID_SPEED,np.minimum(raw,np.maximum(1.,raw/speed)))
        d=np.c_[raw,projected]
        assert np.all(d>=0)
        out=np.zeros((count,3,2))
        out[0,0]=d[:7].sum(0)                      # init
        out[1,0]=d[7:13].sum(0)                    # seed, PQ tables, first decision
        it=d[13:-2].reshape(-1,8,2)
        out[1:,1]=it[:,:2].sum(1)                  # independent sort and merge
        out[2:,0]=it[:-1,2:].sum(1)                # unpack, mark, ADC, next parent
        out[-1,2]=it[-1,2:].sum(0)+d[-2:].sum(0)   # last expansion, L2, Top-10
        np.testing.assert_allclose(out.sum((0,1)),d.sum(0))
        ans.append(out)
    return ans

def align(array,n):
    # Tie drift changes some tail lengths. Preserve start/seed and terminal
    # phases; choose nearest position only inside the repeated expansion loop.
    if len(array)==n:
        return array
    ix=np.r_[0,1,np.rint(np.linspace(2,len(array)-2,n-3)).astype(int),len(array)-1]
    assert len(ix)==n
    return array[ix]

def occupancy(native,b):
    m=[int(s) for s in re.findall(r'device_(?:used|final)_bytes (\d+)',field(native/f'b{b}.m2','log').read_text())]
    assert len(m)==2 and min(m)>=SHARED
    return max(m)

def recall(ids,gt):
    return float((ids[:,:,None]==gt[:,None,:]).any(1).mean())

def make(b,native,ordered,fixed,gt,shared):
    query_count=len(ordered)
    assert query_count==len(gt) and query_count%b==0
    node_batch=ordered.reshape(-1,b,T).transpose(0,2,1)
    new,ids,windows_us=windows(native/f'b{b}.m2',b,query_count)
    profiles=calibration(native/f'b{b}.m1',b)
    templates={}
    entries=[]; pages=[]; useful=[]; pmax=0
    time0=0.; mismatch=[]; excess=0.
    for i,x in enumerate(node_batch):
        nodes=x[(x>=0).any(1)]
        n=len(nodes)
        flat=nodes[nodes>=0]
        useful.append(len(np.unique(flat))*1024)
        wave_pages=np.sort(nodes//3,axis=1)
        _,idx=np.unique(wave_pages.ravel(),return_index=True)
        keep=np.zeros_like(wave_pages,dtype=bool)
        keep.ravel()[idx]=True
        keep&=wave_pages>=0
        counts=keep.sum(1)
        selected=wave_pages[keep]
        assert len(selected)==len(np.unique(flat//3))
        pmax=max(pmax,len(selected)); pages.append(selected)
        # Separate host/control residual from sampled device time. Never turn a
        # faster uninstrumented window into a negative host cost.
        if n not in templates:
            templates[n]=np.median(np.stack([align(p,n) for p in profiles]),axis=0)
        dev,scaled=templates[n].transpose(2,0,1)
        base=align(windows_us[i],n)
        time0+=base.sum()
        mismatch.append(n-len(windows_us[i]))
        excess+=np.maximum(0,dev-base).sum()
        host=np.maximum(0.,base-dev)
        target=host+scaled*np.minimum(1.,np.divide(base,dev,out=np.ones_like(base),where=dev>0))
        assert np.all(target<=base+1e-9)
        # Streaming HBM floors. Charge init, per-parent FP16 graph read,
        # expanded FP32/adjacency write, upper bound 65 PQ codes per parent,
        # and final FP32 candidate reads. Lookup reuse stays in device times.
        traffic=np.zeros_like(base)
        active=(nodes>=0).sum(1)
        traffic[0,0]=b*(128*256*4+399888+8+4+4+65*4)+4
        scan=active*(1284+512*4+65*4+65*128)
        traffic[1:,0]=scan[:-1]
        traffic[1,0]+=b*(128*256*4+512*4)+256*512*4
        traffic[-1,2]=scan[-1]+len(flat)*512*4
        # A fully cached wave has no SQ or CQ. Charge its complete work to the
        # preceding post, preserving ordering and total application cost.
        rows=np.c_[np.full(n,i),counts,target,host,traffic]
        for j in np.flatnonzero(counts==0)[::-1]:
            assert j>0
            for col in (2,5,8):
                rows[j-1,col+2]+=rows[j,col:col+3].sum()
        entries.append(rows[counts>0])
    rows=np.concatenate(entries,axis=0)
    private=b*PER_LANE+5+pmax*(4096+16)
    trace=dict(method='bang',B=b,recall=fixed,pages=np.concatenate(pages).astype('<u4'),
               cuts=np.r_[0,np.cumsum(rows[:,1],dtype='<i8')],batch=rows[:,0].astype('<i4'),
               useful_bytes=np.asarray(useful,dtype='<i8'),shared_bytes=shared,private_bytes=private)
    assert trace['cuts'][-1]==len(trace['pages'])
    assert np.all(np.diff(trace['cuts'])>0)
    for j,name in enumerate(('pre','overlap','post')):
        trace[name+'_us']=rows[:,2+j]
        trace[name+'_host_us']=rows[:,5+j]
        trace[name+'_bytes']=rows[:,8+j]
    if b==4:
        with np.load(PREV) as prev:
            for name in ['batch','pages','cuts','recall']:
                np.testing.assert_array_equal(trace[name],prev[name])
    mult=b/query_count
    diag=dict(B=b,recall=fixed,native_recall=recall(ids,gt),native_query_drift=int((new!=ordered).any(1).sum()),
              native_changed_lengths=np.count_nonzero(mismatch),max_round_drift=max(map(abs,mismatch)),
              profile_batches=len(profiles),native_mean_us=sum(m.sum() for m in windows_us)*mult,
              aligned_mean_us=time0*mult,profile_excess_us=excess*mult,host_us=rows[:,5:8].sum()*mult,
              app_us=rows[:,2:5].sum()*mult,pre_us=rows[:,2].sum()*mult,overlap_us=rows[:,3].sum()*mult,
              post_us=rows[:,4].sum()*mult,app_hbm_B=rows[:,8:11].sum()*mult,
              pages_per_q=len(trace['pages'])/query_count,distinct_vectors_per_q=sum(useful)/(query_count*1024),
              rounds_per_batch=len(rows)*mult,peak_pages=max(np.diff(trace['cuts'])),page_cache=pmax,
              observed_device_B=occupancy(native,b),shared_B=shared,private_B=private,
              no_ftl_gpu_qps=b*1e6/(rows[:,2:5].sum()*mult))
    return trace,diag

def main(raw,run):
    native=run/'native'
    assert json.loads((run.parent/'run.json').read_text())['status']=='completed'
    gt=np.load(DATA/'scale/data/30m.gt.npy',mmap_mode='r')[256:1280]
    frozen,answers,_=windows(FROZEN,4)
    truth=recall(answers,gt)
    info=json.loads(field(FROZEN,'summary.json').read_text())
    assert truth==info['recall']==0.95087890625 and info['exact_fp64_max_excess']==0
    assert hashlib.sha256(gt.tobytes()).hexdigest()==info['gt_sha256']
    # Bound CUDA runtime and allocation slack with the greatest observed
    # post-warm-up used bytes minus that batch's native private allocation.
    shared=max(occupancy(native,b)-b*PER_LANE-5 for b in BATCHES)
    assert shared>=SHARED
    out=raw/'traces';out.mkdir()
    paths=[field(FROZEN,s) for s in ('summary.json','ids','cuts','spans')]+[PREV,run.parent/'run.json']
    (raw/'inputs.json').write_text(json.dumps(dict(sha256={str(p):sha(p) for p in paths},
        pq_and_pivots=SHARED,runtime_and_slack=shared-SHARED,private_per_lane=PER_LANE),indent=2)+'\n')
    rows=[]
    for b in sorted(BATCHES):
        trace,diag=make(b,native,frozen,truth,gt,shared)
        with (out/f'bang_b{b}.npz').open('xb') as f:
            np.savez(f,**trace)
        rows.append(diag)
        print(diag,flush=True)
    with (raw/'calibration.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
