"""Closed-window physical replay. Two host workers run independent passes or points."""
import ctypes,csv,sys,json,subprocess,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

E=Path(__file__).resolve().parents[1]
old=E.parent/'E016_batch-flow/results'
prev=E.parent/'E018_streaming-slots'
cfg=json.loads((E/'configs/grid.json').read_text())
proj=np.load(E.parent/'E017_accelerator-scaling/results/ticks-001/raw/projections.npz')
pieces=np.load(prev/'results/sim-001/raw/pieces.npz')
out=Path(sys.argv[1]);refs=E/'results'/sys.argv[2]/'raw'
policy=sys.argv[3]
assert policy in ('ordered','matched','arrival','sensitivity','audit','refine','factor')
summary=json.loads((refs/'summary.json').read_text())['groups']
columns='row j admit front publish first_issue ready gpu_start core_start core_end release idle contention held_before_release pages records free busy prep dispatch list_top release_ms extra_core extra_front qd_at_release returned'.split()
stat_names='elapsed active blocked starved saturated qd_ms peak maxqd received write_ms'.split()
so=out/'engine.so'
subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(E/'code/engine.cpp'),'-o',str(so)],check=True)
engine=ctypes.CDLL(str(so.resolve())).replay
engine.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*7
engine.restype=ctypes.c_int
fit={}
if policy not in ('ordered','matched','factor'):
    from fit import calibrate
    fit=calibrate(E/'results'/sys.argv[4]/'raw',out,summary,cfg)
source={}
for B,rid in [(48,'edge-001'),(64,'gpu-001')]:
    z=np.load(old/rid/'raw/trace.npz')
    d=z['data'];q=summary[str(B)];g=q['group']
    ids=np.array([r['i'] for r in q['batches']]).reshape(2,-1)
    assert np.all(d[ids,0]==np.arange(2)[:,None]) and np.all(d[ids,1]==np.arange(0,1024,B))
    assert d[ids,16].sum()==19470 and d[ids,2].sum()==2048 and (d[ids,3]==0).all()
    pages=np.memmap(old/rid/'raw/pages.i32','i4','r')
    resident=int(d[:,18].max()-z['fixed_buffers'].sum()+30000000+28*d[ids,13].max()+(4<<20))
    cnt=[np.concatenate([np.fromfile(refs/f'{B}_{i}.i32','i4') for i in ix]) for ix in ids]
    source[B]=d,ids,pages,cnt,proj[g],resident,g,{m:pieces[f'{g}_{B}_{m}'] for m in cfg['grain_MiB']}

def simulate(job):
    B,m,cap,mode=job
    d,ids,pages,cnt,p,resident,g,part=source[B]
    seen=[];lats=[];stats=[];output={}
    flags={'continuous_page':0,'drain_page':2,'continuous_reserve':4,'drain_reserve':6}
    arrival=mode!='ordered' and mode not in flags
    # 4 MiB additional global credit counters and command rings. One uint32
    # free-list entry per pool page. E017 already paid for per-page SQ/CQ+slot.
    # Per in-flight batch add physical-page epochs, position scratch, list ends.
    extra=2*(30000000+4*int(d[ids,15].max())+(1<<20)) if arrival else 0
    scratch=(24<<20)+(4<<20)+cap*256*4+extra
    key=f'{mode}_{B}_{m}_{cap}'
    for rep,ix in enumerate(ids):
        meta=[];work=[];seg=part[m]
        for i in ix:
            v=seg[seg[:,0]==i];n=len(v);b=int(d[i,2])
            assert n==(int(d[i,13])+m*256-1)//(m*256)
            prep=v[0,3] if not arrival or mode=='matched' else 0.
            front=p[i,0]+p[i,1]+.010+prep
            assert abs(front-(v[0,2]+.010-v[0,3]+prep))<1e-10
            meta.append([i,d[i,13],d[i,15],d[i,20],front,p[i,3],p[i,4],prep,0,len(work)])
            for j,u in enumerate(v):
                # Preserve E018 CQ, incremental list/top, release and return.
                # Replace segment prep and boundary padding with calibrated costs.
                dispatch=0.;growth=u[16]
                if arrival and mode!='matched':
                    f=fit[B,b,m,j]
                    dispatch=f['dispatch_ms']
                    growth=p[i,3]*f['growth']/n if n>1 else 0.
                    if mode=='free_dispatch':dispatch=0.
                    if mode=='host20':dispatch+=.020
                    if mode=='double_dispatch':dispatch*=2.
                    if mode=='no_hbm':meta[-1][6]=p[i,3]
                work.append([u[6],growth,u[9],dispatch,u[13]+u[14],u[15]])
        meta=np.ascontiguousarray(meta,'f8');work=np.ascontiguousarray(work,'f8')
        a=np.zeros((len(work),26));stat=np.zeros(10)
        raw=np.empty(len(cnt[rep]),'i4') if policy=='audit' else None
        args=[x.ctypes.data if x is not None else None for x in (meta,work,pages,cnt[rep],raw,a,stat)]
        num=engine(len(ix),m*256,cap*256,flags.get(mode,int(arrival)),*args)
        assert num==len(work) and stat[7]==20000 and 0<stat[6]<=cap*256
        assert abs(stat[0]-stat[2:5].sum())<1.e-7
        assert abs(stat[9]-stat[8]*4096/3e9)<1.e-7
        assert (a[:,6]<=a[:,7]).all() and (a[:,12]>=-1e-8).all()
        assert stat[8]==a[:,14].sum()==d[ix,13].sum() and a[:,15].sum()==d[ix,15].sum()
        assert abs(stat[0]-p[ix,:4].sum()-.01*len(ix)-a[:,18:24].sum()-a[:,11:13].sum())<1.e-6
        lat=[];offset=0
        for i in ix:
            t=a[a[:,0]==i]
            assert t[:,14].sum()==d[i,13] and t[:,15].sum()==d[i,15]
            assert t[-1,25]==d[i,13] and np.array_equal(t[:,1],np.arange(len(t)))
            if not arrival:assert np.array_equal(t[:,15],seg[seg[:,0]==i,11])
            if raw is not None:
                n=int(d[i,13]);s=raw[offset:offset+n]
                assert s.min()>=0 and s.max()<n and np.bincount(s).max()==1
                c=cnt[rep][offset:offset+n]
                assert np.array_equal(np.add.reduceat(c[s],np.arange(0,n,m*256)),t[:,15])
                s.tofile(out/f'{B}_{i}.i32')
                offset+=n
            lat.extend([t[-1,10]-t[0,2]]*int(d[i,2]))
        assert len(lat)==1024 and min(lat)>0
        seen.append(a);lats.extend(lat);stats.append(stat)
    a=np.concatenate(seen);st=np.array(stats);s=st.sum(0)
    ms=s[0];n=ids.size
    vram=(resident+scratch+(cap<<20))/2**30
    status='+'.join(k for k,bad in [('memory',vram>7),('mean',np.mean(lats)>10)] if bad) or 'ok'
    r=dict(mode=mode,b=B,w=2,grain_mib=m,pool_mib=cap,status=status,ref_key=key,
        vram_gib=vram,resident_bytes=resident,scratch_bytes=scratch,recall=19470/20480,
        qps=2048000/ms,qps0=1024000/st[0,0],qps1=1024000/st[1,0],
        mean_ms=np.mean(lats),p99_ms=np.percentile(lats,99),total_ms=ms,
        useful_gbs=d[ids,21].sum()*1024/ms/1e6,wire_gbs=s[8]*4096/ms/1e6,
        pages_q=s[8]/2048,records_q=d[ids,15].sum()/2048,
        avg_qd=s[5]/ms,max_qd=st[:,7].max(),peak_used_mib=st[:,6].max()/256,
        saturated_pct=100*s[4]/ms,blocked_pct=100*s[2]/ms,starved_pct=100*s[3]/ms,
        active_pct=s[1]*100/ms,write_pct=s[9]*100/ms,active_wire_gbs=s[8]*4096/s[1]/1e6,
        groups_per_batch=len(a)/n,batches=n,base_us=1000*(p[ids,:4].sum()/n+.010),
        idle_us=a[:,11].sum()*1000/n,contention_us=a[:,12].sum()*1000/n,
        overhead_us=a[:,18:24].sum()*1000/n,prep_us=a[:,18].sum()*1000/n,
        dispatch_us=a[:,19].sum()*1000/n,list_top_us=a[:,20].sum()*1000/n,
        release_us=a[:,21].sum()*1000/n,extra_core_us=a[:,22].sum()*1000/n,
        route_sq_us=1000*(p[ids,:2].sum()/n+.010),cq_return_us=1000*p[ids,2].sum()/n,
        score_us=1000*p[ids,3].sum()/n)
    return r,a,st

if policy in ('sensitivity','audit'):
    prior=E/'results'/sys.argv[5]/'raw'
    rows=list(csv.DictReader((prior/'grid.csv').open()))
    jobs=[]
    for B in cfg['B']:
        best=max((x for x in rows if int(x['b'])==B and x['status']=='ok'),key=lambda x:(float(x['qps']),-int(x['pool_mib'])))
        for mode in (['arrival'] if policy=='audit' else ['free_dispatch','double_dispatch','host20','no_hbm']):
            jobs.append((B,int(best['grain_mib']),int(best['pool_mib']),mode))
elif policy=='factor':
    jobs=[(B,2048,4096,mode) for mode in ('drain_reserve','continuous_reserve','drain_page','continuous_page') for B in cfg['B']]
elif policy=='refine':
    jobs=[(B,m,c,mode) for mode in ('arrival','ordered','matched') for c in
          (2304,2560,2816,3328,3584,3840,4352,4608,4864) for m in (2048,1536) for B in cfg['B']]
else:
    jobs=[(B,m,c,policy) for c in [4096]+[c for c in cfg['pool_MiB'] if c!=4096]
          for m in reversed(cfg['grain_MiB']) if c>=m for B in cfg['B']]
traces=dict(columns=columns,stat_names=stat_names)
t0=time.monotonic()
with (out/'grid.csv').open('x') as f, ThreadPoolExecutor(2) as workers:
    for idx,(r,a,s) in enumerate(workers.map(simulate,jobs)):
        if not idx:
            w=csv.DictWriter(f,fieldnames=r.keys());w.writeheader()
        w.writerow(r);f.flush()
        traces[r['ref_key']]=a;traces[r['ref_key']+'_stats']=s
        print(idx+1,len(jobs),r['ref_key'],round(r['qps']),round(r['mean_ms'],3),
            round(r['useful_gbs'],2),round(r['wire_gbs'],2),r['status'],round(time.monotonic()-t0,1),flush=True)
np.savez_compressed(out/'timelines.npz',**traces)
