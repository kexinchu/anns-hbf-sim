"""Fixed query/answer and page trace. Full-group HBM leases, 20k rolling device credits."""
import sys,time,json,csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from calibrate import E,cfg,read,project,Path
from test_service import compile_engine,call,validate
def exp(n):return next(E.parent.glob('E%03d_*'%n))
def raw(k):return E/'results'/k/'raw'
out=Path(sys.argv[1]);run=sys.argv[4]
bills=project(raw(sys.argv[2]),raw(sys.argv[3]),out,'')
bench=exp(16)/'results/gpu-001/raw'
old=exp(20)/'results/primary-001/raw'
ref=exp(20)/'results/owners-001/raw'
fixed=json.loads((ref/'summary.json').read_text())['batches']
z=np.load(bench/'trace.npz');d=z['data']
ids=np.array([r['i'] for r in fixed]).reshape(2,16)
p=np.load(exp(17)/'results/ticks-001/raw/projections.npz')['geometric']
zs=np.load(exp(18)/'results/sim-001/raw/pieces.npz')
assert np.all(d[ids,2]==64) and np.all(d[ids,3]==0)
assert np.all(d[ids,16].sum(1)==9735)
assert all(bills[j,m]['i']==i for j,i in enumerate(ids.ravel()) for m in cfg['modes'])
# Unchanged segmented scoring and merge. Validate all ordered answers for the tested grains.
orig=np.load(exp(18)/'results/gpu-001/raw/answers.npz')
frozen=np.load('build/tier30/spann/staged/p35.npz')['answers']
truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
seen=set();k=0
for rep,lo,nom,b,g,n,hits in orig['cases']:
    a=orig['answers'][k:k+b];k+=b
    if nom!=64 or g not in cfg['mib']:continue
    assert np.array_equal(a,frozen[1024*rep+lo:1024*rep+lo+b])
    assert (a[:,:,None]==truth[lo:lo+b,None,:]).any(2).sum()==hits
    seen.add((rep,lo,g))
assert len(seen)==32*len(cfg['mib'])
print('verified segmented ranking for',len(seen),'cases',flush=True)
maskfee={int(r['i']):float(r['mask_ms']) for r in read(old/'gpu_fit.csv') if r['shards']=='32'}
pages=np.memmap(bench/'pages.i32',dtype='<i4',mode='r')
refs=[];lanes=[];u=[];parts={}
span=np.array([0]+[j.bit_length()-(j&-j).bit_length()+1 for j in range(1,16)],dtype='u1')
for rep,ix in enumerate(ids):
    def cat(p,dtype):
        return np.concatenate([np.fromfile(str(p).format(i=i),dtype) for i in ix])
    marks=cat(ref/'{i}.mask.u8','u1')
    refs.append(cat(exp(19)/'results/refs-001/raw/64_{i}.i32','<i4'))
    lanes.append(dict(full=np.full_like(marks,4),span=span[marks]))
    u.append(int(np.bitwise_count(marks).sum())*1024)
    assert refs[-1].sum()==d[ix,15].sum() and len(marks)==d[ix,13].sum() and u[-1]==1024*d[ix,21].sum()
    for g in cfg['mib']:
        pieces=zs['geometric_64_'+str(g)]
        for i in ix:
            sub=pieces[pieces[:,0]==i]
            assert len(sub)==int(np.ceil(d[i,13]/(g*256))) and sub[:,11].sum()==d[i,15]
            parts[i,g]=sub
U=sum(u);L=int(d[ids,15].sum());N=int(d[ids,13].sum())
assert (U,L,N)==(68008274*1024,80870579,31143678)
base=int(d[:,18].max()-z['fixed_buffers'].sum())
peak=int(d[ids,13].max())
def budget(route,path,g,c,w):
    # Previous E019/E020 base includes one SQ, inverse slot table and GPU query state.
    resident=base+(w-1)*(30000000+28*peak+(4<<20))
    scratch=(12*w+8)*2**20
    if route!='old':
        # Extra graph/routing state, worst-case scratch page ID storage, SQ padding.
        scratch+=8*2**20+w*(30000000+28*(1048576-peak))
        if path=='span':scratch+=w*30000000
    elif path=='span':scratch+=4*w*peak
    return (resident+scratch+(g*c<<20))/2**30
engine=compile_engine(E/'code/service.cpp',out/'clock.so')
def replay(job):
    route,path,g,c,w,fee,slow=job
    key=f'{route}_{path}_{g}_{c}_{w}_{fee}_{slow}'
    vram=budget(route,path,g,c,w)
    meta=[];work=[];log=[];stat=[];lat=[];charges=[]
    for rep,ix in enumerate(ids):
        m=[];s=[]
        for j,i in enumerate(ix):
            block=parts[i,g];r=bills[rep*16+j,path]
            if route=='old':front=p[i,0]+(maskfee[i] if path=='span' else 0)
            elif route=='paired':front=bills[rep*16+j,'legacy']['front_ms']
            elif route=='livecost':front=bills[rep*16+j,'live']['front_ms']
            elif route=='wall':front=r['wall_ms']
            elif route=='tail90':front=max(r['front_ms'],r['front_ms']+r['p90_ms']-r['wall_ms'])
            else:front=r['front_ms']
            front+=fee*.001
            prep=block[0,3]
            charges.append([front,prep,block[:,6].sum()+block[:,9].sum(),block[:,7].sum()])
            # Sensitivity: slow the entire non-front path (but preserve memory floors).
            mult=1+slow/100
            m.append([i,d[i,13],d[i,15],d[i,20],front+prep*mult+.010,p[i,3]*mult,p[i,4],prep*mult,
                     fee/1000,len(s)])
            for row in block:
                s.append([row[6]*mult,row[16]*mult,row[9]*mult,0,(row[13]+row[14])*mult,row[15]*mult])
        m=np.array(m,dtype='f8');s=np.array(s,dtype='f8')
        args=(m,s,pages,refs[rep],lanes[rep][path])
        a,b=call(engine,g*256,g*256*c,w,args)
        validate(g*256,g*256*c,w,args,a,b)
        meta.append(m);work.append(s);log.append(a);stat.append(b)
        l=[]
        for i in ix:
            t=a[a[:,0]==i]
            assert np.array_equal(t[:,15],parts[i,g][:,11])
            l.extend([t[-1,10]-t[0,2]]*64)
        lat.append(l)
    st=np.array(stat);b=st.sum(0);a=np.concatenate(log);ms=b[0];lat=np.array(lat)
    qps=2048000/ms
    front,prep,post,core=np.mean(charges,axis=0)*1000
    wait,contest=a[:,11:13].sum(0)*1000/32
    avg=lat.mean(1);bw=np.array(u)/st[:,0]/1e6
    useful=U/ms/1e6;wire=b[9]*3000/ms
    assert abs((front+10+(prep+post+core)*mult+wait+contest)-ms*1000/32)<1e-4
    status='+'.join(k for k,fail in [('memory',vram>7),('latency',max(avg)>10)] if fail) or 'ok'
    r=dict(key=key,route=route,path=path,grain_mib=g,groups=c,pool_mib=g*c,w=w,fee_us=fee,slow_pct=slow,
           status=status,passed=int(status=='ok' and min(bw)>1000),vram_gib=vram,recall=19470/20480,
           qps=qps,qps0=1024000/st[0,0],qps1=1024000/st[1,0],mean_ms=lat.mean(),mean0=avg[0],mean1=avg[1],
           p99_ms=np.percentile(lat,99),wire_gbs=wire,useful_gbs=useful,bw0=bw[0],bw1=bw[1],avg_qd=b[5]/ms,
           max_qd=st[:,7].max(),active_pct=100*b[1]/ms,blocked_pct=100*b[2]/ms,dry_pct=100*b[3]/ms,
           full_pct=100*b[4]/ms,active_util_pct=100*wire*ms/(3072*b[1]),payload_pct=100*useful/wire,
           link_useful_pct=100*useful/3072,front_us=front,prep_us=prep*mult,post_us=post*mult,score_us=core*mult,
           wait_us=wait,contention_us=contest,wall_us=ms*1000/32,pages_q=N/2048,wire_MB_q=b[9]*3000/2048,
           useful_MB_q=U/2048e6,hbm_payload_gbs=wire+qps*(L*1024/2048)/1e9)
    if route=='old' and (g,c,w)==(2048,2,2):
        baseline=next(x for x in read(old/'grid.csv') if x['path']==path)
        for k in ('qps','mean_ms','p99_ms','useful_gbs','wire_gbs','vram_gib','avg_qd'):
            assert abs(r[k]-float(baseline[k]))<1e-6,(k,r[k],baseline[k])
    return r,a,st,np.concatenate(meta),np.concatenate(work)
def spec(route,path,g=2048,c=2,w=2,fee=0,slow=0):return (route,path,g,c,w,fee,slow)
anchor=[spec(route,path) for route,path in [('old','full'),('old','span'),('paired','full'),('graph','full'),('graph','span'),('livecost','full')]]
if run=='main':
    jobs=anchor.copy()
    for g in reversed(cfg['mib']):
        for c in range(1,cfg['max_pool_mib']//g+1):
            for path in ['full','span']:
                pt=spec('graph',path,g,c)
                if pt not in jobs:jobs.append(pt)
else:
    prior=read(raw(sys.argv[5])/'grid.csv')
    jobs=anchor.copy()
    for path in ('full','span'):
        ranked=sorted((x for x in prior if x['status']=='ok' and x['route']=='graph' and x['path']==path),
                      key=lambda x:-float(x['qps']))
        for ix,point in enumerate(ranked[:2]):
            g,c=int(point['grain_mib']),int(point['groups'])
            if run=='confirm':
                jobs.extend(spec('graph',path,g,c,w) for w in (2,3,4))
                jobs.append(spec('old',path,g,c))
                if ix==0:jobs.extend([spec('tail90',path,g,c),spec('wall',path,g,c)])
            elif run=='stress' and ix==0:
                jobs.extend(spec('graph',path,g,c,fee=v) for v in cfg['extra_front_us'])
                jobs.extend(spec('graph',path,g,c,slow=v) for v in [5,10,15,20])
                jobs+=[spec('graph',path,g,c,fee=50,slow=10),spec('old',path,g,c)]
    assert run in ('confirm','stress')
jobs=list(dict.fromkeys(jobs))
timeline={};start=time.monotonic()
with (out/'grid.csv').open('x') as f,ThreadPoolExecutor(max_workers=2) as ex:
    for j,(r,a,s,m,t) in enumerate(ex.map(replay,jobs)):
        if not j:writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
        writer.writerow(r);f.flush()
        k=r['key'];timeline[k]=a;timeline[k+'_stat']=s;timeline[k+'_meta']=m;timeline[k+'_work']=t
        print(j+1,len(jobs),k,round(r['qps']),round(r['mean_ms'],3),round(r['useful_gbs'],2),r['status'],r['passed'],round(time.monotonic()-start,2),flush=True)
np.savez_compressed(out/'timeline.npz',**timeline)
