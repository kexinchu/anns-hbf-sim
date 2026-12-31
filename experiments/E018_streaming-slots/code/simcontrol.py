"""Exact useful capacity boundaries for intact, variable-size batches."""
from pathlib import Path
import sys,json
import numpy as np
import slabs
from cost import batch,write,fit
from scheduler import evaluate,columns
E=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1])
full,gpu=[E/'results'/x/'raw' for x in sys.argv[2:]]
cfg=json.loads((E/'configs/grid.json').read_text())
proj=np.load(E.parent/'E017_accelerator-scaling/results/ticks-001/raw/projections.npz')
fitted,_=fit(gpu,out)
table=[];tt={'columns':columns}
for g,run in slabs.RUNS.items():
    data=np.load(E.parent/'E016_batch-flow/results'/run/'raw/trace.npz')
    d=data['data'];p=proj[g];clock=slabs.load(full,g)
    base=int(d[:,18].max()-data['fixed_buffers'].sum())
    for b in cfg[g]:
        ii=np.flatnonzero((d[:,3]==0)&(d[:,22 if g=='boundary' else 2]==b))
        ids=ii[np.lexsort((d[ii,1],d[ii,0]))].reshape(2,-1)
        sz=d[ids,13].astype('i8')
        peak=int(sz.max())
        groups=[[batch(i,d,p,clock[i,4096],np.array([int(d[i,15])]),fitted,4096,'main') for i in ix] for ix in ids]
        for w in cfg['windows']:
            resident=base+(w-1)*(30000000+28*peak+4*2**20)
            limit=(7*2**30-resident)//4096
            # Live allocations are always consecutive FIFO batches of the same
            # pass. A lease decision can only change at a contiguous sum.
            candidates={peak,limit,limit//256*256,4096*256,(4096+12*w)*256}
            for m in range(2,w+1):
                candidates.update(int(n) for n in np.lib.stride_tricks.sliding_window_view(sz,m,axis=1).sum(2).ravel() if peak<=n<=limit)
            keep=[]
            for cap in sorted(candidates):
                if cap<peak or cap>limit:continue
                a,t=evaluate(groups,ids,d,p,w,cap)
                row=dict(group=g,b=b,w=w,pool_pages=cap,vram_gib=(resident+cap*4096)/2**30,
                    pool_mib=cap/256,recall=d[ids,16].sum()/20480,status='ok' if a['mean_ms']<=10 else 'mean',**a)
                table.append(row)
                if row['status']=='ok':keep.append(row)
                if cap==4096*256:tt[f'{g}_{b}_{w}_equal']=t
            if keep:
                z=max(keep,key=lambda r:r['qps'])
                tt[f'{g}_{b}_{w}_best']=evaluate(groups,ids,d,p,w,z['pool_pages'])[1]
                if w==2:print(g,b,w,len(keep),z['pool_mib'],z['qps'],flush=True)
write(out/'control.csv',table)
np.savez_compressed(out/'timelines.npz',**tt)
print(len(table),'policy/capacity pairs')
