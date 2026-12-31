"""Keep HBM slot IDs and group boundaries. Reorder only the command stream."""
from pathlib import Path
import sys,json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from calibrate import E,read,write,cfg
from test_service import call,validate,compile_engine
out=Path(sys.argv[1])
raw=E/'results'/sys.argv[2]/'raw'
e16=E.parent/'E016_batch-flow/results/gpu-001/raw'
e19=E.parent/'E019_continuous-feed/results/refs-001/raw'
e20=E.parent/'E020_return-path/results/owners-001/raw'
d=np.load(e16/'trace.npz')['data']
pages=np.memmap(e16/'pages.i32','<i4','r')
g=524288
engine=compile_engine(E/'code/service.cpp',out/'clock.so')
batches=json.loads((e20/'summary.json').read_text())['batches']
t=read(raw/'cost.csv')
assert len(t)==320
packets=[];bill=[];width=np.array([0]+[z.bit_length()-(z&-z).bit_length()+1 for z in range(1,16)],'u1')
for row in batches:
    i=row['i'];n=row['n']
    idx=np.fromfile(raw/f'{i}.i32','<i4')
    assert len(idx)==n and np.all(np.bincount(idx,minlength=n)==1) and (idx[:g]<g).all() and (idx[g:]>=g).all()
    offset=int(d[i,20])
    p=pages[offset:offset+n][idx]
    ref=np.fromfile(e19/f'64_{i}.i32','<i4')[idx]
    mask=np.fromfile(e20/f'{i}.mask.u8','u1')[idx]
    assert ref.sum()==row['records'] and np.bitwise_count(mask).sum()==row['distinct']
    packets.append((p,ref,width[mask]))
    records=[r for r in t if int(r['i'])==i and int(r['warmup'])==0]
    v,=[r for r in records if int(r['chosen'])==1]
    assert len(records)==7 and float(v['wall_ms'])==np.median([float(r['wall_ms']) for r in records])
    if int(v['overflow']):assert np.array_equal(idx,np.arange(n))
    wall=float(v['wall_ms']);kernel=float(v['kernel_ms']);scan=float(v['scan_ms'])
    # CUDA event intervals are a proxy. Keep all host residual and 2-CTA scan time.
    proj=max(0.,wall-kernel)+min(1.,wall/kernel)*(scan+(kernel-scan)*14.56128/67)
    bill.append(dict(i=i,free=0.,wall=wall,projected=proj,overflow=int(v['overflow'])))
write(out/'charge.csv',bill)
data=[]
for part in [packets[:16],packets[16:]]:
    page,ref,span=[np.concatenate(a) for a in zip(*part)]
    data.append((page,ref,dict(span=span,full=np.full_like(span,4))))
cases={}
for run in sys.argv[3:]:
    src=E/'results'/run/'raw'
    lookup=read(src/'grid.csv')
    with np.load(src/'timeline.npz') as z:
        for path in ('full','span'):
            k=f'graph_{path}_2048_2_2_0_0'
            cases[run,path]=z[k+'_meta'],z[k+'_work'],next(r for r in lookup if r['key']==k)
def one(job):
    src,path,fee=job
    m,w,prior=cases[src,path]
    m=m.copy()
    m[:,4]+=[r[fee] for r in bill]
    lat=[];s=[];a=[]
    for rep,(page,ref,lanes) in enumerate(data):
        rows=m[rep*16:rep*16+16]
        rows[:,3]=np.r_[0,rows[:-1,1].cumsum()]
        args=(rows,w[rep*32:rep*32+32],page,ref,lanes[path])
        log,st=call(engine,g,g*2,2,args)
        validate(g,2*g,2,args,log,st)
        for u in rows:
            b=log[log[:,0]==u[0]]
            lat.append(np.repeat(b[-1,10]-b[0,2],64))
        s.append(st);a.append(log)
    st=np.array(s);total=st.sum(0);ms=total[0];logs=np.vstack(a)
    U=d[m[:,0].astype('i4'),21].reshape(2,16).sum(1)*1024
    assert abs(total[9]*3000/2048-float(prior['wire_MB_q']))<1e-6
    bw=U/st[:,0]/1e6;vram=float(prior['vram_gib'])+28/1024
    r=dict(run=src,path=path,charge=fee,extra_us=np.mean([r[fee] for r in bill])*1000,
           vram_gib=vram,qps=2048000/ms,mean_ms=np.mean(lat),p99_ms=np.percentile(lat,99),
           wire_gbs=total[9]*3000/ms,useful_gbs=U.sum()/ms/1e6,bw0=bw[0],bw1=bw[1],
           avg_qd=total[5]/ms,active_pct=100*total[1]/ms,wire_active_gbs=total[9]*3000/total[1],
           wait_us=logs[:,11].sum()*1000/32,contention_us=logs[:,12].sum()*1000/32,
           original_qps=prior['qps'],gain_pct=(2048000/ms/float(prior['qps'])-1)*100,
           original_useful=prior['useful_gbs'],recall=prior['recall'])
    return r,m,logs,st
results=[];traces={}
with ThreadPoolExecutor(2) as pool:
    for row,m,a,s in pool.map(one,[(src,path,t) for src,path in cases for t in ('free','projected','wall')]):
        results.append(row);k='_'.join(row[c] for c in ['run','path','charge'])
        traces[k]=a;traces[k+'_stat']=s;traces[k+'_meta']=m
        print(k,round(row['extra_us'],2),round(row['qps']),round(row['useful_gbs'],2),round(row['gain_pct'],2),flush=True)
write(out/'bank.csv',results)
np.savez_compressed(out/'timeline.npz',**traces)
