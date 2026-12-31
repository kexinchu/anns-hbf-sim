"""Replay paired E016 single-copy queries on a modeled H200-class GPU."""
import csv,sys
import numpy as np
from pathlib import Path
from calibrate import CFG,fit,write,HERE
from scale import project,clock_fields,fields
from landing import schedule,Landings
from media_cache import load

out=Path(sys.argv[1])
src=HERE.parent/'E016_batch-flow/results'
cache=HERE/'results'/sys.argv[2]/'raw'
cal=fit([HERE/'results'/x/'raw' for x in sys.argv[3:]],out)
truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
expected=np.load('build/tier30/spann/staged/p35.npz')['answers']
modes=['main','oracle','host_half','device_half','compute_only','serial_mix','mem_only','slow_hbm','delay']
rows=[]
traces={'columns':clock_fields}
projections={'columns':fields}
for group,run,old in [('geometric','gpu-001','flow-001'),('boundary','edge-001','edge-flow-001')]:
    media=load(src/run/'raw',cache)
    z=np.load(src/run/'raw/trace.npz')
    d=media.data
    assert np.array_equal(z['data'],d)
    base=d[:,18].max()-z['fixed_buffers'].sum()
    nominal=d[:,22] if d.shape[1]>22 else d[:,2]
    qids=np.concatenate([np.arange(int(x[1]),int(x[1]+x[2]))+int(x[0])*1024 for x in d])
    ans=z['answer']
    assert np.array_equal(ans,expected[qids])
    hits=(ans[:,:,None]==truth[qids%1024,None,:]).any(-1).sum(-1)
    assert np.array_equal(np.add.reduceat(hits,np.cumsum(np.r_[0,d[:-1,2]]).astype('i8')),d[:,16])
    land=Landings(media)
    groups={}
    for b,s in sorted(set(zip(nominal.astype(int).tolist(),d[:,3].astype(int).tolist()))):
        ids=np.flatnonzero((nominal==b)&(d[:,3]==s))
        ix=ids[np.lexsort((d[ids,1],d[ids,0]))].reshape(2,-1)
        assert (d[ix,0]==np.arange(2)[:,None]).all() and (d[ix,1]==np.arange(0,1024,b)).all()
        assert (d[ix,2]==np.minimum(b,1024-d[ix,1])).all()
        assert d[ix,16].sum()==19470 and d[ix,2].sum()==2048
        groups[b,s]=ix
    # Rerun all windows and alternatives on a common cache per B/strategy.
    allproj={m:project(d,cal,m) for m in modes if m!='device_half'}
    # Optimistic faster device: halve projected non-score kernel time, and
    # the hot arithmetic component of indirect_top. Keep HBM floors and host cost.
    faster=allproj['main'].copy()
    from calibrate import R
    import scale
    faster_fit={k:dict(v,scaled_other_ms=.5*v['scaled_other_ms']) for k,v in cal.items()}
    scale.R=2*R
    faster=project(d,faster_fit,'main')
    scale.R=R
    allproj['device_half']=faster
    projections[group]=allproj['main']
    for (b,s),ix in groups.items():
        land.reset()
        for mode in modes:
            proj=allproj[mode]
            if mode=='delay' and s==0:continue
            a=d[ix]
            peak=a[:,:,13].max()
            for w in (CFG['windows'] if group=='geometric' else [1,2,3]):
                method='early' if s else ('serial' if w==1 else 'prefetch')
                t=np.stack([schedule(ids,proj,media,w,s,mode,land) for ids in ix])
                if mode=='main':traces[f'{group}_{method}_b{b}_w{w}']=t
                rep=t[:,-1,7]
                elapsed=rep.sum()
                lat=t[:,:,7]-t[:,:,0]
                if group=='boundary':
                    lat=np.repeat(lat.ravel(),a[:,:,2].ravel().astype(int)).reshape(2,1024)
                vram=(base+w*peak*4096+(w-1)*(30000000+28*peak+(4<<20)))/2**30
                status='+'.join(k for k,test in [('memory',vram>CFG['budget_gib']),('mean',lat.mean()>CFG['mean_ms'])] if test) or 'ok'
                idle=t[:,:,8].sum()
                contention=t[:,:,9].sum()
                ctrl=CFG['window_us']*.001*(w>1)*ix.size
                np.testing.assert_allclose(proj[ix,:4].sum()+ctrl+idle+contention,elapsed,atol=1e-6,rtol=1e-10)
                parts=[proj[ix,5].sum()+ctrl,proj[ix,6].sum(),proj[ix,3].sum(),contention,idle]
                assert abs(sum(parts)-elapsed)<1e-6
                row=dict(group=group,mode=mode,method=method,b=b,w=w,status=status,vram_gib=vram,
                     qps=2048000/elapsed,mean_ms=lat.mean(),p99_ms=np.percentile(lat,99),recall=a[:,:,16].sum()/20480,
                     useful_gbs=a[:,:,21].sum()*1024/elapsed/1e6,wire_gbs=a[:,:,13].sum()*4096/elapsed/1e6,
                     pages_q=a[:,:,13].sum()/2048,distinct_q=a[:,:,21].sum()/2048,records_q=a[:,:,15].sum()/2048,
                     exposed_ms=idle/ix.size,contention_ms=contention/ix.size,front_ms=proj[ix,:2].sum()/ix.size+ctrl/ix.size,
                     route_ms=proj[ix,11].mean(),route_residual_ms=proj[ix,15].mean(),map_sq_ms=proj[ix,12].mean(),
                     post_ms=proj[ix,2].mean(),core_ms=t[:,:,10].mean(),media_active_ms=t[:,:,11].mean(),
                     media_pct=t[:,:,11].sum()*100/elapsed,clipped=proj[ix,9].sum(),batches=ix.size,
                     qps0=1024000/rep[0],qps1=1024000/rep[1],mean0=lat[0].mean(),mean1=lat[1].mean(),
                     run0_ms=rep[0],run1_ms=rep[1])
                for k,val in zip(['residual','other_gpu','core_free','contention','idle'],parts):
                    row[k+'_pct']=100*val/elapsed
                rows.append(row)
        print(group,b,s,'cumulative landing traces',land.nrows,'pages',land.npages,flush=True)
    for label in ('serial','prefetch','early'):
        best=max((r for r in rows if r['mode']=='main' and r['group']==group and r['status']=='ok' and r['method']==label),key=lambda r:r['qps'])
        print(label,{k:round(best[k],4) for k in 'b w qps mean_ms useful_gbs wire_gbs residual_pct idle_pct'.split()},flush=True)
write(out/'policies.csv',rows)
np.savez_compressed(out/'timelines.npz',**traces)
np.savez_compressed(out/'projections.npz',**projections)
print(len(rows),'rows, complete')
