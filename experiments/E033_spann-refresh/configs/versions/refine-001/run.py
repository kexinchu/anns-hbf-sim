"""Recover measured producer gates. Only the counter and maintenance policy change."""
from pathlib import Path
import csv,ctypes as ct,subprocess as sp,sys,concurrent.futures,json
import numpy as np
out=Path(sys.argv[1]);stage=sys.argv[2];here=Path(__file__).parent
cfg=json.loads((here/'grid.json').read_text())
sp.run(['g++','-O3','-march=native','-fPIC','-shared','-std=c++17','-Wall','-Wextra','-Werror',str(here/'clock.cpp'),'-o',str(out/'clock.so')],check=True)
lib=ct.CDLL(str((out/'clock.so').resolve()))
f=lib.segmented
f.argtypes=[ct.c_int]*4+[ct.c_void_p]*14+[ct.c_int]*3+[ct.c_void_p]*4
f.restype=ct.c_int
hz=3_000_000_000;seg=262144;slab=524288
assert [cfg[k] for k in ('score_grain','publish_grain','units','sense_us','pages_per_block','batch_size','window','qd')]==[slab,seg,20000,20,256,64,2,20000]
d=Path('experiments/E031_spann-segment-submit/results/replay-confirm-001/raw')
z=np.load(d/'timeline.npz');key='early_262144'
meta=z[key+'_meta'];work=z[key+'_work']
gates=list(csv.DictReader((d/'gates.csv').open()))
gates=sorted([r for r in gates if r['scenario']=='early' and int(r['grain'])==seg],key=lambda r:(int(r['batch']),int(r['ordinal'])))
assert len(gates)==128
ends=np.array([int(r['end_page']) for r in gates],'i4').reshape(32,4)
delays=np.array([int(r['ready_delay_tick']) for r in gates],'i8').reshape(32,4)
assert np.array_equal(ends[:,-1],meta[:,1]) and (np.diff(delays,axis=1)>=0).all()
trace=Path('experiments/E025_shared-page/results/gpu-001/raw')
t=np.load(trace/'trace.npz');cuts=t['cuts'];n=int(cuts[-1]);assert n==31143678
assert np.array_equal(meta[:,3],cuts[:-1]) and np.array_equal(np.diff(cuts),meta[:,1])
pages=np.memmap(trace/'old.pages.i32','<i4','r')
refs=np.memmap(trace/'refs.u16','<u2','r',shape=n).astype('i4')
mask=np.memmap(trace/'masks.u8','u1','r',shape=n)
span=np.array([0]+[i.bit_length()-(i&-i).bit_length()+1 for i in range(1,16)],'u1')[mask]
assert int(span.sum())*1024==70922326016 and np.bitwise_count(mask).sum()*1024==69640472576
assert int(refs.sum())==80870579 and np.array_equal(np.add.reduceat(refs,cuts[:-1]),meta[:,2])
ans=t['keys'][:,0,2].reshape(2048,10).astype('i4')
np.testing.assert_array_equal(ans,np.load('build/tier30/spann/staged/p35.npz')['answers'])
gt=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280,:10]
assert np.all((ans.reshape(2,1024,10,1)==gt[None,:,None,:]).any(3).sum((1,2))==9735)
block_reads=np.bincount(pages%20000+20000*(pages//5120000),minlength=40000)
assert len(block_reads)==40000 and block_reads.max()==1348
np.save(out/'block_reads.npy',block_reads)
print('numpy',np.__version__,stage,'E031 answers and ledger PASS',flush=True)
def tab(name,rows):
    if rows:
        with (out/name).open('x',newline='') as file:
            w=csv.DictWriter(file,list(rows[0]));w.writeheader();w.writerows(rows)
def case(job):
    label,seed,x,us,rate,nd=job
    ident=dict(case=label,seed=seed,X=x,us=us,rate=rate,die_groups=nd)
    initial=np.zeros(40000,'u4') if seed==0 else (np.random.default_rng(seed).random(40000)*x).astype('u4')
    counter=initial.copy();carry=np.zeros(nd,'i8')
    elapsed=0;batches=[];events=[];passes=[];delayed=0
    for rep,ids in enumerate([np.arange(cfg['open_batches'])%32] if rate else [np.arange(16),np.arange(16,32)]):
        nb=len(ids);batch0=rep*16; m=meta[ids].copy();m[:,9]=np.arange(nb)*2
        w=work.reshape(32,2,6)[ids].reshape(2*nb,6).copy()
        offsets=np.arange(nb+1,dtype='i4')*4
        end=ends[ids].copy();delay=delays[ids].copy()
        log=np.empty((nb*2,26),'f8');stat=np.empty(10,'f8');seen=np.zeros((nb*4,3),'i8')
        sr=np.empty(nb*2,'i8');fr=np.empty(nb,'i8')
        arr=np.rint(np.arange(nb)*64.*hz*1000/rate).astype('i8') if rate else np.zeros(nb,'i8')
        history=np.full((16384,8),-1,dtype='i8');extra=np.zeros(4,'i8')
        args=[m,w,pages,refs,span,log,stat,offsets,end,delay,seen,sr,fr,counter]
        assert all(a.flags.c_contiguous for a in args)
        count=f(nb,slab,2*slab,2,*[a.ctypes.data for a in args],x,us,nd,*[a.ctypes.data for a in [history,carry,extra,arr]])
        nev,completed,held,wall=map(int,extra);delayed+=held
        assert count==2*nb and completed==stat[8]==int(m[:,1].sum()) and sum(log[:,15])==m[:,2].sum()
        assert stat[7]<=20000 and stat[6]<=2*slab and round(stat[9]*hz)==int(sum(int(span[cuts[i]:cuts[i+1]].sum())*1024 for i in ids))
        # Ordered slabs in each batch. Distinguish repeated row IDs in open loops.
        assert np.array_equal(log[:,0],np.repeat(m[:,0],2)) and np.array_equal(log[:,1],np.arange(nb*2)%2)
        if not rate and not nev and seed==0:
            sl=slice(32*rep,32*(rep+1))
            np.testing.assert_allclose(log,z[key][sl],rtol=0,atol=1e-10)
            np.testing.assert_allclose(stat,z[key+'_stat'][rep],rtol=0,atol=1e-8)
            np.testing.assert_array_equal(seen,z[key+'_seen'][64*rep:64*(rep+1)])
            np.testing.assert_array_equal(sr,z[key+'_score_rx_ticks'][sl])
            np.testing.assert_array_equal(fr,z[key+'_front_rx_ticks'][ids])
        previous=np.zeros(nd,'i8')
        for t0,did,block,page,tag,active,start,finish in history[:nev]:
            k=tag>>21;idx=tag&((1<<21)-1)
            assert page==pages[int(m[k,3])+idx] and block==page%20000+20000*(page//5120000)
            assert did==(page%20000)%nd and 0<=t0<=start and finish-start==us*3000000 and 0<=start-max(t0,previous[did])<=60000000
            previous[did]=finish
            events.append(dict(**ident,batch=batch0+k,idx=idx,page=page,block=block,die=did,threshold_tick=elapsed+t0,active=active,start_tick=elapsed+start,end_tick=elapsed+finish))
        for k in range(nb):
            a,b=log[2*k:2*k+2]
            arrival=arr[k]/hz if rate else a[2]
            assert a[2]>=arrival-1e-10 and b[10]>=a[2]
            batches.append(dict(**ident,batch=batch0+k,source_batch=int(ids[k]),rep=rep,
                arrival_ms=arrival+elapsed/hz,admit_ms=a[2]+elapsed/hz,first_issue_ms=a[5]+elapsed/hz,finish_ms=b[10]+elapsed/hz,
                queue_ms=a[2]-arrival,service_ms=b[10]-a[2],lat_ms=b[10]-arrival,wait_us=(a[11]+b[11])*1000,
                hbm_us=(a[12]+b[12])*1000,pages=int(m[k,1]),refs=int(m[k,2])))
        assert wall==round(log[-1,10]*hz)
        passes.append(dict(**ident,rep=rep,wall_tick=wall,reads=completed,refreshes=nev,paused_bank_heads=held,
            max_residual_tick=int(carry.max()),wire_bytes=round(stat[9]*hz),full_ms=stat[4],qd=stat[5]/stat[0]))
        elapsed+=wall
    nb=len(batches);totals=initial.astype('i8')+block_reads*(nb//32)
    assert not x or np.array_equal(counter,totals%x)
    assert len(events)==(int((totals//x).sum()) if x else 0)
    assert np.array_equal(np.bincount([int(ev['block']) for ev in events],minlength=40000),totals//x if x else np.zeros(40000))
    lat=np.array([r['lat_ms'] for r in batches])
    avg=lambda name:np.mean([r[name] for r in batches])
    row=dict(**ident,queries=64*nb,wall_ms=elapsed/hz,refreshes=len(events),paused_bank_heads=delayed,
             qps=nb*64000*hz/elapsed,mean_ms=lat.mean(),p50_ms=np.percentile(np.repeat(lat,64),50),
             p99_ms=np.percentile(np.repeat(lat,64),99),max_ms=lat.max(),gt10_pct=100*np.mean(lat>10),wait_us=avg('wait_us'),hbm_us=avg('hbm_us'),
             queue_ms=avg('queue_ms'),service_ms=avg('service_ms'),end_queue_ms=batches[-1]['queue_ms'],final_backlog=sum(r['finish_ms']>batches[-1]['arrival_ms'] for r in batches))
    print(*job,'refresh',len(events),'qps',round(row['qps']),'mean/p99',round(lat.mean(),3),round(row['p99_ms'],3),flush=True)
    return row,batches,events,passes
seeds=cfg['seed'];nd=cfg['die_groups'];x=cfg['primary']
jobs=[]
if stage=='check':
    jobs=[('off',0,0,0,0,nd),('cold',0,100000,52600,0,nd),('paired',seeds[0],x,1000,0,nd)]
elif stage=='sweep':
    jobs=[('paired',s,x,us,0,nd) for s in seeds for us in cfg['duration_us']]
    jobs+=[('sensitivity',s,t,us,0,nd) for t in cfg['thresholds'] if t!=x for s in seeds[:4] for us in cfg['secondary_us']]
elif stage=='refine':
    jobs=[('refine',s,x,us,0,nd) for s in seeds for us in (250,350,500,2000,4000,6000,8000)]
elif stage=='isolate':
    jobs=[('scope',s,x,us,0,g) for s in seeds[:4] for us in (1000,10000) for g in (20000,16)]
elif stage=='open':
    jobs=[('open',s,x if us else 0,us,r,nd) for r in cfg['open_bps_q'] for us in cfg['open_us'] for s in (cfg['open_seeds'] if us else [0])]
else:raise ValueError(stage)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    rows=list(pool.map(case,jobs))
tab('cases.csv',[r[0] for r in rows])
for i,name in enumerate(['batches','events','passes'],1):tab(name+'.csv',[line for r in rows for line in r[i]])
print('PASS',len(rows),'jobs')
