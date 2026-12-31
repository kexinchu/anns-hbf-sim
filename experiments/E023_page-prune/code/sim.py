"""Matched per-slab GPU service and issued-page replay. Run under reserve.sh."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import csv, hashlib, json, sys
import numpy as np
from gate import GRAIN, call, compile_engine

E=Path(__file__).resolve().parents[1]
def exp(n):return next(E.parent.glob('E%03d_*'%n))
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
out=Path(sys.argv[1])
gpu=E/'results'/sys.argv[2]/'raw'
cfg=json.loads((E/'configs/grid.json').read_text())
modes=cfg['modes'];R=cfg['tflops'][1]/cfg['tflops'][0]
assert json.loads((gpu.parent/'run.json').read_text())['status']=='completed'
old=exp(22)/'results/parallel-001/raw'
prior={(r['ref_run'],r['path'],int(r['i']),int(r['j'])):r for r in read(old/'bills.csv') if r['case']=='parallel_cold'}
oldgrid={(r['ref_run'],r['path']):r for r in read(old/'grid.csv') if r['case']=='parallel_cold'}
oldlogs=dict(np.load(old/'timeline.npz'))
batches=json.loads((exp(20)/'results/owners-001/raw/summary.json').read_text())['batches']
src=exp(16)/'results/gpu-001/raw'
d=np.load(src/'trace.npz')['data'].astype('i8')
pages=np.memmap(src/'pages.i32','<i4','r')
z=np.load(gpu/'trace.npz');cuts=z['cuts'];keys=z['keys']
assert list(z['modes'])==modes and z['peak']<=7<<30 and cuts[-1]==31143678
assert keys.shape==(32,5,3,64,10) and (keys==keys[:,:1]).all()
ans=keys[:,0,2].reshape(2048,10).astype('i4')
assert np.array_equal(ans,np.load('build/tier30/spann/staged/p35.npz')['answers'])
truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
hits=(ans.reshape(2,1024,10,1)==truth[None,:,None]).any(3).sum((1,2))
assert (hits==9735).all()
masks=np.memmap(gpu/'masks.u8','u1','r').reshape(len(modes),-1)
refs=np.memmap(gpu/'refs.u16','<u2','r').reshape(masks.shape)
assert masks.shape[1]==cuts[-1]
width=np.array([0]+[x.bit_length()-(x&-x).bit_length()+1 for x in range(1,16)],'u1')
counts={}
for r in read(gpu/'counts.csv'):
    b=int(r['b']);j=int(r['j']);name=r['mode'];k=modes.index(name)
    ix=slice(cuts[b]+GRAIN*j,min(cuts[b+1],cuts[b]+GRAIN*(j+1)))
    a=masks[k,ix];v=refs[k,ix];assert np.array_equal(a==0,v==0)
    assert sha(a)==r['masks_sha'] and sha(v)==r['refs_sha']
    assert (a&~masks[0,ix]==0).all() and (v<=refs[0,ix]).all()
    if name.endswith('_fb'):
        l=modes.index(name[:-3])
        assert (a&~masks[l,ix]==0).all() and (v<=refs[l,ix]).all()
        if j==0:assert np.array_equal(a,masks[l,ix]) and np.array_equal(v,refs[l,ix])
    actual=[np.count_nonzero(a),np.bitwise_count(a).sum(),v.sum(),width[a].sum()]
    assert actual==[int(r[c]) for c in ('pages','rows','records','span_rows')]
    counts[b,name,j]=list(map(int,actual))
assert len(counts)==320
times=defaultdict(list)
for r in read(gpu/'timing.csv'):
    b,j,m=int(r['b']),int(r['j']),r['mode']
    assert int(r['i'])==batches[b]['i'] and int(r['records'])==counts[b,m,j][2]
    assert int(r['jobs'])==(1 if m.endswith('_fb') else (0 if j else 2))
    times[b,m,j].append(r)
assert len(times)==320
def summarize(group):
    assert sorted(int(x['trial']) for x in group)==list(range(cfg['repeats']))
    return {k:median(float(r[k]) for r in group) for k in group[0] if k.endswith(('_ms','_wall')) or k=='tiles'}
t={k:summarize(v) for k,v in times.items()}
def scale(ms,grid):
    speed=np.clip(R*24/132*min(grid,132)/min(grid,24),1,R)
    return min(ms,max(.001,ms/speed))
def final(x,n):return scale(x['list_ms'],n)+scale(x['merge_ms'],64)+x['release_ms']
def memory(mode,path):
    if mode=='base':return 0,0
    index=(82527928*2 if mode.startswith('tri') else 30000000*56+96*512*4)
    scratch=2*2240*4096*4+(2<<20)+(2*GRAIN*2*4 if path=='full' else 0)
    if mode.startswith('pca'):scratch+=2*64*96*4
    return index,scratch
def fee(b,mode,path,j):
    x=t[b,'base',j];y=t[b,mode,j]
    step=y[path+'_ms']-x[path+'_ms']
    wall=y[path+'_wall']-x[path+'_wall']
    residual=max(0.,wall-step)
    prep=max(0.,y['prep_wall']-x['prep_wall'])
    pad=(.002*(1 if mode.endswith('_fb') else 2)+.001*(mode.startswith('tri') and not j)) if mode!='base' and (not j or mode.endswith('_fb')) else 0.
    return step,residual,prep,pad
def bills_for(run,path,mode,case):
    gate=mode.endswith('_fb') or case=='barrier';index,scratch=memory(mode,path)
    bills=[]
    for b,row in enumerate(batches):
        i=row['i'];nl=row['lists']
        for j in range(2):
            old=prior[run,path,i,j]
            front,prep,free,busy,cq,tail=[float(old[x+'_ms']) for x in ['front','prep','free','busy','cq','tail']]
            n,rows,nr,span_rows=counts[b,mode,j]
            prev=counts[b,'base',j][2]
            assert prev==int(old['scored'])
            a=t[b,'base',j];y=t[b,mode,j]
            cold=y['cold_ms']/a['cold_ms'];hot=y['hot_ms']/a['hot_ms']
            step,host,dp,pad=fee(b,mode,path,j)
            extra=step/R+host+pad
            if case in ('no_fee','linear'):extra=dp=0.
            dt=0.
            if mode!='base':
                if case=='linear':
                    free*=nr/prev;busy*=nr/prev
                else:
                    free=max(free*max(hot,cold),nr*1040/4.8e9)
                    busy=max(free,nr*1040/1.8e9)
                    dt=final(y,nl)-final(a,nl)
            bills.append(dict(ref_run=run,path=path,mode=mode,case=case,b=b,i=i,j=j,gated=int(gate),
                pages=n,scored=nr,rows=rows,lanes=span_rows if path=='span' else 4*n,
                index_bytes=index,workspace_bytes=scratch,graph_delta=step,host_delta=host,pad=pad,prep_delta=dp,
                cold_ratio=cold,hot_ratio=hot,tail_delta=dt,extra_ms=extra+dp,
                front_ms=front+(extra if not j else 0.),prep_ms=prep+(dp if not j else 0.),
                feedback_ms=(extra+dp if j else 0.),free_ms=free,busy_ms=busy,cq_ms=cq,tail_ms=tail+dt))
    return bills
def pack(mode,rep):
    k=modes.index(mode);start=16*rep;chunks=[]
    for b in range(start,start+16):
        row=batches[b];i=row['i'];ix=slice(cuts[b],cuts[b+1]);p=pages[d[i,20]:d[i,20]+row['n']]
        assert sha(p)==row['page_sha256']
        live=masks[k,ix]!=0
        chunks.append((p[live],refs[k,ix][live].astype('i4'),width[masks[k,ix][live]]))
    pp,v,w=[np.concatenate(ls) for ls in zip(*chunks)]
    return pp,v,dict(full=np.full_like(w,4),span=w)
def replay(arg):
    run,path,mode,case,streams=arg
    bills=bills_for(run,path,mode,case)
    logs=[];stats=[];lat=[];metas=[];works=[];payload=[]
    for rep,(p,v,w) in enumerate(streams):
        meta=[];work=[];off=0
        for b in range(rep*16,rep*16+16):
            a,b1=bills[b*2:b*2+2]
            meta.append([a['i'],a['pages'],b1['pages'],off,a['front_ms']+a['prep_ms']+.010,
                         a['gated'],b1['feedback_ms'],a['prep_ms'],0,len(work)])
            for r in (a,b1):
                off+=r['pages']
                work.append([r['cq_ms'],r['free_ms'],r['tail_ms'],0.,r['busy_ms'],0.])
        assert off==len(p)
        m=np.asarray(meta,'f8');work=np.asarray(work,'f8')
        log,stat=call(engine,m,work,p,v,w[path])
        metas.append(m);works.append(work);logs.append(log);stats.append(stat)
        part=[]
        for i in m[:,0]:
            rows=log[log[:,0]==i];part.append(rows[1,10]-rows[0,2])
        lat.append(part);payload.append(sum(r['rows'] for r in bills[rep*32:rep*32+32])*1024)
    log=np.concatenate(logs);st=np.array(stats);s=st.sum(0);lat=np.array(lat);ms=s[0]
    o=oldgrid[run,path];base=o['key']
    if case=='base':
        np.testing.assert_array_equal(log[:,:26],oldlogs[base])
        np.testing.assert_array_equal(st,oldlogs[base+'_stat'])
    index,scratch=memory(mode,path)
    gib=float(o['vram_gib'])+(index+scratch)/2**30
    name=run+'_'+mode+'_'+case+'_'+path
    def us(field):return 1000*sum(r[field] for r in bills)/32
    score=us('free_ms');wait,cont=log[:,11:13].sum(0)*1000/32
    wall=ms*1000/32
    assert abs(wall-(us('front_ms')/2+us('prep_ms')/2+(us('extra_ms')-us('feedback_ms'))/2+10+
                     us('feedback_ms')+us('cq_ms')+us('tail_ms')+score+wait+cont))<1e-4
    assert sum(x['lanes'] for x in bills)*1024==round(s[9]*3e9)
    means=lat.mean(1);bw=np.array(payload)/st[:,0]/1.e6
    row=dict(key=name,ref_run=run,path=path,mode=mode,case=case,status='ok' if max(means)<=10 and gib<=7 else 'fail',
        vram_gib=gib,index_bytes=index,workspace_bytes=scratch,recall=hits.sum()/20480,
        pages_q=s[8]/2048,scored_q=log[:,15].sum()/2048,rows_q=sum(payload)/1024/2048,
        qps=2048000/ms,qps0=1024000/st[0,0],qps1=1024000/st[1,0],mean_ms=lat.mean(),
        mean0=means[0],mean1=means[1],p99_ms=np.percentile(np.repeat(lat,64),99),
        wire_gbs=s[9]*3000/ms,useful_gbs=sum(payload)/ms/1e6,bw0=bw[0],bw1=bw[1],
        equiv_gbs=68008274*1024/ms/1e6,avg_qd=s[5]/ms,max_qd=st[:,7].max(),
        front_us=(us('front_ms')+us('prep_ms')+us('extra_ms')-us('feedback_ms'))/2,
        extra_us=us('extra_ms'),feedback_us=us('feedback_ms'),cq_us=us('cq_ms'),tail_us=us('tail_ms'),
        score_us=score,wait_us=wait,contention_us=cont,wall_us=wall)
    for field in ('qps','mean_ms','p99_ms','useful_gbs','wire_gbs','pages_q'):
        if case=='base':assert abs(float(o[field])-row[field])<1e-7
    print(name,round(row['qps'],2),round(row['useful_gbs'],3),round(row['extra_us'],3),flush=True)
    return row,bills,{name:log,name+'_stat':st,name+'_meta':np.concatenate(metas),name+'_work':np.concatenate(works)}
engine=compile_engine(out)
grid=[];bills=[];timelines={}
with ThreadPoolExecutor(2) as pool:
    for mode in modes:
        streams=[pack(mode,r) for r in range(2)]
        jobs=[(run,p,mode,mode,streams) for run in ('confirm-001','main-001') for p in ('span','full')]
        for case in (['barrier'] if mode=='base' else ['no_fee','linear']):
            jobs.append(('confirm-001','span',mode,case,streams))
        for row,part,log in pool.map(replay,jobs):
            grid.append(row);bills+=part;timelines.update(log)
        del jobs,streams
save('grid.csv',grid);save('bills.csv',bills)
np.savez_compressed(out/'timeline.npz',**timelines)
print('checked',len(grid),'cases,',len(bills),'bills',int(sum(x['pages_q'] for x in grid)*2048),'issued pages')
