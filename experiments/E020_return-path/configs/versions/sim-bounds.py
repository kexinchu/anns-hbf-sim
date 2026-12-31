"""E020 two-pass replay. All hardware claims are conditional model outputs."""
import sys,ctypes,subprocess,json,csv,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from calibrate import fit_gpu,base_service,write,E,R
cfg=json.loads((E/'configs/grid.json').read_text())
out=Path(sys.argv[1]);ref=E/'results'/sys.argv[2]/'raw'
run=sys.argv[3]
assert run in ('bounds','primary','detail')
last=E.parent/'E019_continuous-feed'
src=E.parent/'E016_batch-flow/results/gpu-001/raw'
projdir=E.parent/'E017_accelerator-scaling/results/ticks-001/raw'
t=json.loads((ref/'summary.json').read_text())
batches={v['i']:v for v in t['batches']}
ids=np.array(list(batches)).reshape(2,16)
z=np.load(src/'trace.npz')
d=z['data']
p=np.load(projdir/'projections.npz')['geometric']
pieces=np.load(E.parent/'E018_streaming-slots/results/sim-001/raw/pieces.npz')['geometric_64_2048']
resident=int(d[:,18].max()-z['fixed_buffers'].sum()+30000000+28*d[ids,13].max()+(4<<20))
peak=int(d[ids,13].max())
assert np.all(d[ids,0]==np.arange(2)[:,None]) and np.all(d[ids,1]==np.arange(0,1024,64))
assert np.all(d[ids,2]==64) and np.all(d[ids,3]==0) and d[ids,16].sum()==19470
old=next(x for x in csv.DictReader((last/'results/factor-001/raw/grid.csv').open()) if x['mode']=='continuous_reserve' and x['b']=='64')
service=base_service(d,ids,p)
if run!='bounds':
    fit,shards=fit_gpu(E/'results'/sys.argv[4]/'raw',batches,out,cfg)
else:fit={i:dict(mask_ms=0.) for i in batches};shards=0
pages=np.memmap(src/'pages.i32','i4','r')
refs=[];pairs=[];lengths=[]
span=np.array([0]+[j.bit_length()-(j&-j).bit_length()+1 for j in range(1,16)],'u1')
for ix in ids:
    def load(path,dtype):return np.concatenate([np.fromfile(str(path).format(i=i),dtype) for i in ix])
    masks=load(ref/'{i}.mask.u8','u1')
    refs.append(load(last/'results/refs-001/raw/64_{i}.i32','<i4'))
    pairs.append(load(ref/'{i}.pairs.i32','<i4'))
    lengths.append(dict(full=np.full(len(masks),4,'u1'),mask=np.bitwise_count(masks),span=span[masks]))
    assert masks.min()>0 and np.bitwise_count(masks).sum()==d[ix,21].sum()
    assert len(masks)==len(refs[-1])==len(pairs[-1])==d[ix,13].sum()
    assert refs[-1].sum()==d[ix,15].sum() and pairs[-1].sum()==sum(batches[i]['pairs'] for i in ix)
so=out/'paths.so'
subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(E/'code/buffered.cpp'),str(E/'code/direct.cpp'),'-o',str(so)],check=True)
lib=ctypes.CDLL(str(so.resolve()))
for fn in [lib.buffered,lib.direct]:
    fn.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*7;fn.restype=ctypes.c_int
tot=t['totals'];N=tot['n'];U=tot['distinct'];L=tot['records'];P=tot['pairs']
wire={k:sum(int(a[k].sum()) for a in lengths)*1024 for k in lengths[0]}
assert wire['full']==N*4096 and wire['mask']==U*1024
def simulate(job):
    path,policy,buf,rho,extra,speed=job
    label=f'{path}_{policy}_{buf}_{rho:g}_{extra}_{speed:g}'
    direct=path not in ('full','mask','span')
    separate=path=='engine'
    credit=buf*1024 if direct else 4096*256
    readout=extra
    kind='full' if path in ('full','direct_full') else 'span' if path in ('span','direct_span') else 'mask'
    staged=path in ('landed_free','landed_busy')
    stat=[];timing=[];inputs=[];latency=[];tariff=[]
    for rep,ix in enumerate(ids):
        meta=[];work=[]
        for i in ix:
            f=fit[i];b=batches[i]
            front0=p[i,0]+.010;post0=p[i,2]
            if direct:
                # Measured hot path has fanout + distance + sharded Top-K.
                # Remaining SMs pay for queue construction and the final merge.
                den=1. if separate else 1.-rho
                base_f,base_t=service[i]
                setup=f['owner_ms']+f['reset_ms'];merge=f['merge_ms']
                if policy=='no_setup':setup=0.
                if policy=='half_setup':setup*=.5
                if policy=='fused_owner':setup=f['reset_ms']
                front=front0+base_f*(1/den-1)+setup/den
                tail=post0+base_t*(1/den-1)+merge/den+f['fence_ms']
                if policy=='perfect_share':
                    front=front0+setup;tail=post0+merge+f['fence_ms']
                score=f['hot_ms']/speed/(1. if separate else rho)
                if staged:
                    score=max(score,f['cold_mb']/(1800 if path=='landed_busy' else 4800))
                meta.append([i,b['n'],b['pairs'],d[i,20],front,tail,score,setup/den,merge/den+f['fence_ms'],den])
                tariff.append([setup/den+merge/den+f['fence_ms'],front-front0+tail-post0,front,tail,score])
            else:
                v=pieces[pieces[:,0]==i];assert len(v)==2
                add=f['mask_ms'] if path!='full' else 0.
                if policy=='no_setup':add=0.
                if policy=='double_setup':add*=2
                assert abs(v[0,2]-p[i,0]-v[0,3])<1e-9
                meta.append([i,b['n'],b['records'],d[i,20],v[0,2]+.010+add,p[i,3],p[i,4],v[0,3],add,len(work)])
                for u in v:work.append([u[6],u[16],u[9],0,u[13]+u[14],u[15]])
                fee=add+v[0,3]+v[:,12].sum()
                tariff.append([fee,fee,v[0,2]+.010+add,v[:,6].sum()+v[:,9].sum(),v[:,7].sum()])
        m=np.ascontiguousarray(meta,dtype='f8');w=np.ascontiguousarray(work,dtype='f8')
        s=np.zeros(10);a=np.zeros((len(ix),16) if direct else (len(work),26))
        args=[r.ctypes.data for r in (m,w,pages,pairs[rep] if direct else refs[rep],lengths[rep][kind],a,s)]
        num=lib.direct(len(ix),credit,readout,0,*args) if direct else lib.buffered(len(ix),2048*256,credit,readout,*args)
        assert len(a)==num and 0<s[6]<=credit and 0<s[7]<=20000 and s[8]==d[ix,13].sum()
        assert abs(s[0]-sum(s[2:5]))<1.e-6 and abs(s[9]-lengths[rep][kind].sum()*1024/3e9)<1e-8
        if direct:
            assert np.array_equal(a[:,0],ix) and np.array_equal(a[:,12:14],m[:,1:3])
            assert np.all(np.diff(a[:,1:10],axis=1)>=-1.e-9)
            assert abs(a[:,[10,14,15]].sum()-s[0])<1e-6
            assert abs(a[:,11].sum()-m[:,6].sum())<1e-6
            assert np.array_equal(a[:,1],np.r_[0.,0.,np.sort(a[:,9])[:-2]])
            lat=a[:,9]-a[:,1]
        else:
            assert np.array_equal(a[:,0],np.repeat(ix,2)) and np.array_equal(a[:,1],np.tile([0,1],len(ix)))
            assert np.array_equal(a[:,15],np.concatenate([pieces[pieces[:,0]==i,11] for i in ix]))
            assert abs(s[0]-p[ix,:4].sum()-.010*len(ix)-a[:,18:24].sum()-a[:,11:13].sum())<1e-6
            lat=a[1::2,10]-a[::2,2]
        latency.extend(np.repeat(lat,64));stat.append(s);timing.append(a);inputs.append(m)
    a=np.concatenate(timing);st=np.array(stat);s=st.sum(0);ms=s[0]
    assert len(latency)==2048 and min(latency)>0
    sched,inc,front,post,core=np.mean(tariff,axis=0)*1000
    contention=0 if direct else a[:,12].sum()*1000/32
    wait=a[:,10 if direct else 11].sum()*1000/32
    scratch=((4<<20)+2*(36*peak+64*10*shards*8+(1<<20))+credit*1024) if direct else ((32+4096)<<20)+(0 if path=='full' else 8*peak)
    vram=(resident+scratch)/2**30
    status='+'.join(k for k,bad in [('memory',vram>7),('mean',np.mean(latency)>10)] if bad) or 'ok'
    writes=wire[kind] if not direct or staged else 0
    reads=L*1024 if not direct else (U*1024 if staged else 0)
    r=dict(key=label,path=path,policy=policy,fifo_mib=buf,sm_fraction=rho,readout_us=extra,score_speed=speed,
       status=status,vram_gib=vram,resident_bytes=resident,scratch_bytes=scratch,shards=shards if direct else 0,
       recall=19470/20480,qps=2048000/ms,qps0=1024000/st[0,0],qps1=1024000/st[1,0],
       mean_ms=np.mean(latency),p99_ms=np.percentile(latency,99),elapsed_ms=ms,
       useful_gbs=U*1024/ms/1e6,wire_gbs=wire[kind]/ms/1e6,
       wire_MB_q=wire[kind]/2048e6,hbm_write_MB_q=writes/2048e6,hbm_read_MB_q=reads/2048e6,
       hbm_payload_gbs=(reads+writes)/ms/1e6,hbm_payload_MB_q=(reads+writes)/2048e6,
       pages_q=N/2048,pairs_q=(P if direct else L)/2048,avg_qd=s[5]/ms,peak_qd=st[:,7].max(),
       occupancy_mib=st[:,6].max()/(1024 if direct else 256),
       blocked_pct=100*s[2]/ms,dry_pct=100*s[3]/ms,full_pct=100*s[4]/ms,hbf_active_pct=100*s[1]/ms,
       control_us=sched,increment_us=inc,front_us=front,post_us=post,score_us=core,
       contention_us=contention,front_idle_us=wait,score_util_pct=core*32/(10*ms),batch_us=ms*1000/32)
    if path=='full':
        for k in ('qps','qps0','qps1','mean_ms','p99_ms','useful_gbs','wire_gbs','vram_gib'):
            assert abs(r[k]-float(old[k]))<1.e-7,(k,r[k],old[k])
    return r,a,st,np.concatenate(inputs)
if run=='bounds':
    jobs=[(k,'no_setup',0,0,0,1) for k in ('full','mask','span')]
elif run=='primary':
    jobs=[(k,'main',0,0,0,1) for k in ('full','mask','span')]
    jobs+=[('direct','main',m,r,0,1) for m in reversed(cfg['fifo_MiB']) for r in cfg['SM_fraction']]
    jobs+=[('engine','extra_hw',m,0,0,1) for m in cfg['fifo_MiB']]
else:
    archive=E/'results'/sys.argv[5]/'raw'
    points=list(csv.DictReader((archive/'grid.csv').open()))
    win=max((x for x in points if x['path']=='direct' and x['status']=='ok'),key=lambda x:float(x['qps']))
    r=float(win['sm_fraction']);m=int(win['fifo_mib'])
    jobs=[(k,'paired',m,r,0,1) for k in ('direct_full','direct_span','landed_free','landed_busy')]
    jobs+=[('mask','double_setup',0,0,0,1)]
    jobs+=[('direct',k,m,r,0,1) for k in ('no_setup','half_setup','fused_owner','perfect_share')]
    jobs+=[('direct','fine',m,x/132,0,1) for x in range(52,83,2)]
    jobs+=[(k,'readout',0 if k=='mask' else m,r if k=='direct' else 0,ex,1)
           for ex in cfg['readout_us'][1:] for k in ('mask','direct','engine')]
    jobs+=[('direct','faster',m,f,0,speed) for speed in (1.1,1.25,1.5,2.) for f in (.375,.4375,.5)]
    jobs+=[('engine','rate',m,0,0,speed) for speed in (.4,.5,.6,.7,.8,1.25)]
    jobs+=[('engine','fifo',buf,0,0,1) for buf in (20,24,28,40,48)]
    jobs+=[('direct','fifo',buf,r,0,1) for buf in (20,24,28,40,48)]
start=time.monotonic()
traces=dict(stats='elapsed active blocked dry saturated depth_ms high maxqd ack receiver'.split(),
 direct='row admit front publish first_issue first_ack last_ack scored merge_start ret wait score_ms pages pairs front_ms tail_ms'.split(),
 buffered='row j admit front publish first_issue ready gpu_start core_start core_end release idle contention held pages records free busy prep dispatch list_top fence growth extra_front qd returned'.split())
with (out/'grid.csv').open('x') as f,ThreadPoolExecutor(2) as ex:
    for j,(r,a,s,m) in enumerate(ex.map(simulate,jobs)):
        if not j:
            writer=csv.DictWriter(f,fieldnames=r.keys());writer.writeheader()
        writer.writerow(r);f.flush()
        k=r['key'];traces[k]=a;traces[k+'_stat']=s;traces[k+'_inputs']=m
        print(j+1,len(jobs),k,round(r['qps']),round(r['mean_ms'],3),round(r['useful_gbs'],2),r['status'],round(time.monotonic()-start,2),flush=True)
np.savez_compressed(out/'timeline.npz',**traces)
