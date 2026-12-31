"""Paired 7 GiB sweep; never substitute the best over-budget point."""
from pathlib import Path
import csv,sys,json
import numpy as np
from cost import fit,verify,batch,write
from scheduler import columns,evaluate
import work,slabs
E=Path(__file__).resolve().parents[1]
old=E.parent/'E017_accelerator-scaling'
cfg=json.loads((E/'configs/grid.json').read_text())
out=Path(sys.argv[1])
slab_dir,work_dir,gpu_dir,full_dir=[E/'results'/x/'raw' for x in sys.argv[2:]]
for path in [slab_dir,work_dir,gpu_dir,full_dir]:
    assert json.loads((path.parent/'run.json').read_text())['status']=='completed'
fitted,measurements=fit(gpu_dir,out)
inputs={g:np.load(E.parent/'E016_batch-flow/results'/k/'raw/trace.npz') for g,k in slabs.RUNS.items()}
datasets={g:z['data'] for g,z in inputs.items()}
counts={g:work.load(work_dir,g) for g in inputs}
verify(gpu_dir,measurements,counts,datasets,cfg)
proj=np.load(old/'results/ticks-001/raw/projections.npz')
ref={(x['group'],int(x['b']),int(x['w'])):x for x in csv.DictReader((old/'analysis/primary.csv').open()) if x['method']!='early'}
rows=[];trace={'columns':columns};archive={}
MiB=2**20;GiB=2**30
for g,z in inputs.items():
    d=datasets[g];p=proj[g];logical=counts[g]
    pool=slabs.load(slab_dir,g);pool.update(slabs.load(full_dir,g))
    base=int(d[:,18].max()-z['fixed_buffers'].sum())
    for b in cfg[g]:
        ii=np.flatnonzero((d[:,3]==0)&(d[:,22 if g=='boundary' else 2]==b))
        ids=ii[np.lexsort((d[ii,1],d[ii,0]))].reshape(2,-1)
        assert np.array_equal(d[ids,1],np.tile(np.arange(0,1024,b),[2,1]))
        assert d[ids,2].sum()==2048 and d[ids,16].sum()==19470
        peak=int(d[ids,13].max())
        for mib in [4096,*cfg['chunks_mib']]:
            order=['main'] if mib==4096 else ['main','free','double','host20','no_hbm','partitioned']
            for mode in order:
                def materialize(i):
                    a=logical[i,mib].sum(1) if mib!=4096 else np.asarray([int(d[i,15])])
                    return batch(i,d,p,pool[i,mib],a,fitted,mib,mode)
                groups=[[materialize(i) for i in ix] for ix in ids]
                if mode=='main':
                    # Save per-slab work before scheduling. One row per actual occurrence.
                    archive[f'{g}_{b}_{mib}']=np.asarray([[a.row,j,a.front,a.prep,s.io.ms,s.io.n,*s[1:]]
                        for subset in groups for a in subset for j,s in enumerate(a.pieces)])
                nmax=max(len(a.pieces) for subset in groups for a in subset)
                for w in cfg['windows']:
                    resident=base+(w-1)*(30000000+28*peak+4*MiB)
                    # Dedicated scratch per in-flight query batch, including padded tiles,
                    # list top-10, two running result banks, segment metadata and credit.
                    scratch=0 if mib==4096 else 12*MiB*w
                    avail=(7*GiB-resident-scratch)//MiB
                    if mib==4096:
                        candidates=[('static',w,w*peak),('whole_pool',0,avail*256)]
                    else:
                        ns=set(cfg['slots']+[avail//mib,avail//mib+1,5])
                        candidates=[('stream',k,k*mib*256) for k in sorted(ns) if k>0]
                    if mode=='partitioned':
                        if w!=2:continue
                        candidates=[x for x in candidates if x[1]>=w and x[1]*mib<=avail]
                    elif mode!='main':
                        # Pointwise diagnostics at every W2 frontier candidate and the W1/W3+
                        # winner of this same shape, selected strictly by the main model.
                        prior=[x for x in rows if x['mode']=='main' and x['group']==g and x['b']==b and
                               x['w']==w and x['mib']==mib and x['vram_gib']<=7]
                        if not prior:continue
                        chosen=max(prior,key=lambda x:(x['status']=='ok',x['qps'],-x['pool_mib']))
                        candidates=[('stream',chosen['slots'],chosen['slots']*mib*256)]
                    memo={}
                    for kind,slots,cap in candidates:
                        assert cap>=peak or kind=='stream'
                        # Additional credits beyond W full batches cannot be used.
                        key=min(slots,nmax*w) if kind=='stream' else kind
                        if key not in memo:memo[key]=evaluate(groups,ids,d,p,w,cap,mode=='partitioned')
                        result,t=memo[key]
                        vram=(resident+scratch+cap*4096)/GiB
                        status='+'.join(k for k,fail in [('memory',vram>7),('mean',result['mean_ms']>10)] if fail) or 'ok'
                        name=f'{g}_{b}_{w}_{mib}_{kind}_{key}'
                        if mode=='main' and name not in trace:trace[name]=t
                        r=dict(group=g,b=b,w=w,kind=kind,mode=mode,mib=mib,slots=slots,pool_mib=cap/256,
                          vram_gib=vram,resident_bytes=resident,scratch_bytes=scratch,status=status,recall=19470/20480,
                          ref_key=name if mode=='main' else '',pages_q=d[ids,13].sum()/2048,records_q=d[ids,15].sum()/2048,
                          unique_q=d[ids,21].sum()/2048,**result)
                        if kind=='static' and (g,b,w) in ref:
                            x=ref[g,b,w]
                            assert abs(vram-float(x['vram_gib']))<1e-10
                            assert abs(r['qps']/float(x['qps'])-1)<.002,(r['qps'],x['qps'])
                            assert r['status']==x['status']
                        rows.append(r)
        z0=[x for x in rows if x['b']==b and x['group']==g and x['kind']=='stream' and x['mode']=='main' and x['status']=='ok']
        for w in [0,2]:
            win=max((x for x in z0 if not w or x['w']==w),key=lambda x:(x['qps'],-x['pool_mib']))
            print(g,b,'best' if not w else 'W2',{k:round(win[k],5) for k in ['w','mib','slots','vram_gib','qps','mean_ms','useful_gbs','overhead_ms','idle_ms','contention_ms']},flush=True)
write(out/'policies.csv',rows)
np.savez_compressed(out/'timelines.npz',**trace)
np.savez_compressed(out/'pieces.npz',columns='row j front prep duration pages cq free busy tail lease records overhead extra_list extra_top release extra_core'.split(),**archive)
print('total',len(rows),'saved main timelines',len(trace)-1,flush=True)
