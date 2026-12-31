"""Replay continuous and feedback requests. Paths are relative to repository root."""
from pathlib import Path
import sys,ctypes as ct,subprocess as sp,json,csv,time,concurrent.futures
import numpy as np
out=Path(sys.argv[1]);mode=sys.argv[2]
here=Path(__file__).parent
cfg=json.loads((here/'grid.json').read_text())
e=Path('experiments/E028_bank-feedback')
def raw(i):return e/'results'/i/'raw'
def read(p):return np.genfromtxt(p,names=True,delimiter=',',encoding='utf8')
def write(name,rows):
    with (out/name).open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
sp.run(['g++','-std=c++17','-march=native','-O3','-shared','-fPIC','-Wall','-Wextra','-o',str(out/'clock.so'),str(here/'clock.cpp')],check=True)
lib=ct.CDLL(str((out/'clock.so').resolve()))
kernel=lib.run
kernel.restype=None
kernel.argtypes=[ct.c_int]*4+[ct.c_double]+[ct.c_void_p]*9
src=Path('experiments/E025_shared-page/results/gpu-001/raw')
tt=np.load('experiments/E027_bandwidth-accounting/results/replay-001/raw/timeline.npz')
t=np.load(src/'trace.npz')
cuts=t['cuts']; N=int(cuts[-1]); assert N==31143678
meta=np.ascontiguousarray(tt['parallel_span_meta'],dtype='f8')
work=tt['parallel_span_work']
assert np.array_equal(cuts[:-1],meta[:,3]) and np.array_equal(np.diff(cuts),meta[:,1])
def mem(d,f,dtype):return np.memmap(d/f,dtype,'r',shape=N)
pages=mem(src,'old.pages.i32','<i4'); mask=mem(src,'masks.u8','u1'); refs=mem(src,'refs.u16','<u2')
cap=cfg['slot_pages']
bounds=[(a,min(a+cap,z)) for a0,z in zip(cuts,cuts[1:]) for a in range(a0,z,cap)]
r0=np.array([refs[a:b].sum() for a,b in bounds],dtype='i8')
assert r0.sum()==80870579 and np.array_equal(r0.reshape(-1,2).sum(1),meta[:,2])
assert np.bitwise_count(mask).sum()==68008274 and not np.any(mask>15) and mask.min()>0
W=np.ascontiguousarray(np.column_stack([work[:,0]+work[:,3],work[:,1],work[:,4],work[:,2],np.zeros((64,2)),r0]))
assert W.shape==(64,7)
base_vram=5.19135599956
# Two complete W2 sets of extra masks, CQ, SQ, per-list packed positions and flags,
# plus 64 MiB for scratch, per-tile boundaries/counters and launch state.
extra=2*(2*cap*(4+4+16)+2240*4096*5)+(64<<20)
timings={1024:W};masks={1024:mask};survivors={1024:refs}
G=cfg['grains'];P=cfg['P']
dispatch={0:0}
bills=[]
if mode!='base':
    d=raw(sys.argv[3]);dg=read(raw(sys.argv[4])/'dispatch.csv')
    for g in G:
        dispatch[g]=np.median(dg['charge_us'][(dg['grain']==g)&(dg['trial']>=0)])
    assert np.array_equal(np.load(d/'cuts.npy'),cuts)
    assert np.all(np.load(d/'keys.npy')==t['keys'][:,0,None])
    cold=read(d/'timing.csv')
    R=cfg['tflops'][1]/cfg['tflops'][0]
    V=256.032/4800
    def med(table):
        return {(b,j,p):{k:np.median(table[k][f]) for k in table.dtype.names} for b in range(32) for j in range(2) for p in [0]+P
                if np.count_nonzero(f:=(table['batch']==b)&(table['seg']==j)&(table['P']==p))>=1}
    cm=med(cold)
    hm=med(read(raw(sys.argv[5])/'hot.csv')) if len(sys.argv)>5 else None
    if hm:
        for key,x in hm.items():assert x['refs']==cm[key]['refs'] and x['tiles']==cm[key]['tiles']
    previous=mask
    for p in P:
        live=masks[p]=mem(d,f'p{p}.u8','u1')
        sr=survivors[p]=mem(d,f'r{p}.u16','<u2')
        assert not np.any(live & ~previous) and np.array_equal(live>0,sr>0) and not np.any(sr>refs)
        previous=live
        w=timings[p]=W.copy()
        for i,(lo,hi) in enumerate(bounds):
            b,j=divmod(i,2)
            z,a=cm[b,j,p],cm[b,j,0]
            nr=int(sr[lo:hi].sum());n=int(np.count_nonzero(live[lo:hi]))
            assert nr==z['refs'] and n==z['pages'] and r0[i]==a['refs']
            cold_ratio=z['distance_us']/a['distance_us']
            hot_ratio=hm[b,j,p]['distance_us']/hm[b,j,0]['distance_us'] if hm else cold_ratio
            free=max(W[i,1]*max(hot_ratio,cold_ratio),nr*1040/4.8e9)
            busy=max(free,nr*1040/1.8e9)
            # E025 tail model. All real batches have at least 1,912 lists.
            def tail_us(y):
                scale=lambda us,speed:min(us,max(1.,us/speed))
                return scale(y['list_us'],R)+scale(y['merge_us'],R*64/132)+y['release_us']
            tail=W[i,3]+(tail_us(z)-tail_us(a))/1000
            assert tail>0
            h=hm[b,j,p]['bound_us'] if hm else z['bound_us']
            estimate=max(h/R,z['bound_us']*V)/1000
            other=(z['compact_us']+z['publish_us'])/1000/R
            traffic=r0[i]*(p+16)
            f0=max(estimate,traffic/4.8e9)+other
            f1=max(estimate,traffic/1.8e9)+other
            w[i,1:6]=free,busy,tail,f0,f1
            bills.append(dict(P=p,batch=b,seg=j,lo=lo,hi=hi,original_refs=r0[i],surviving_refs=nr,followups=n,
                cold_ratio=cold_ratio,hot_ratio=hot_ratio,score_ms=free,busy_score_ms=busy,tail_ms=tail,
                predicate_ms=estimate,pack_publish_ms=other,feedback_ms=f0,busy_feedback_ms=f1))
    write('bills.csv',bills)
    write('dispatch_cost.csv',[dict(grain=g,us=dispatch[g]) for g in G])
fields='admit front publish first ready0 ready1 finish pages first_hits supplements hits refs wire useful equivalent groups lag decision scheduling score other stall ack_to_issue qd_wait'.split()
def case(task):
    p,g,slots,name=task;w=timings[p].copy()
    rate=dispatch[g];charged=name!='free'
    if not charged:
        w[:,4:6]=0; rate=0.
    log=np.zeros((32,len(fields)));stats=np.zeros((2,8))
    for b in [0,1]:
        inputs=[meta[b*16:],w[b*32:],pages,mask,refs,masks[p],survivors[p],log[b*16:],stats[b]]
        for x in inputs:assert x.flags.c_contiguous
        kernel(16,p,g or cap,slots,rate,*[x.ctypes.data for x in inputs])
    iden=dict(case=name,P=p,grain=g,slots=slots)
    batches=[dict(**iden,batch=k,**dict(zip(fields,row))) for k,row in enumerate(log)]
    vram=base_vram+(extra/(1<<30) if p<1024 else 0.)
    def summarize(rep,lines,st):
        nb=len(lines); ms,front,wait=st[:,:3].sum(0)
        v=dict(zip(fields,lines.sum(0)));lat=lines[:,6]-lines[:,0]
        wall=ms*1000/nb
        costs={k+'_us':v[k]*1000/nb for k in ['decision','scheduling','score','other','stall']}
        assert abs(wall-sum(costs.values())-(front+wait)*1000/nb)<1.e-7
        assert v['pages']+v['supplements']==st[:,6].sum() and v['groups']==st[:,7].sum()
        assert v['hits']<=v['supplements'] and v['useful']<=v['wire'] and v['wire']<=v['pages']*4096
        assert st[:,4].max()==2 and st[:,5].max()==20000
        return dict(**iden,rep=rep,ms=ms,qps=nb*64000/ms,mean_ms=np.mean(lat),p99_ms=np.percentile(np.repeat(lat,64),99),
            useful_gbs=v['useful']/ms/1e6,wire_gbs=v['wire']/ms/1e6,equiv_gbs=v['equivalent']/ms/1e6,
            pages=int(v['pages']),first_hits=int(v['first_hits']),supplements=int(v['supplements']),hits=int(v['hits']),
            hit_pct=100*v['hits']/max(v['supplements'],1),re_sense=int(v['supplements']-v['hits']),
            sense=int(v['pages']-v['first_hits']+v['supplements']-v['hits']),surviving_refs=int(v['refs']) if g else int(meta[16*rep:16*rep+16,2].sum() if rep>=0 else meta[:,2].sum()),
            useful_bytes=int(v['useful']),wire_bytes=int(v['wire']),initial_bytes=int(v['equivalent']),
            groups=int(v['groups']),ack_to_issue_us=v['ack_to_issue']*1000/max(1,v['supplements']),qd_wait_us=v['qd_wait']*1000/max(1,v['supplements']),ready_to_feedback_us=v['lag']*1000/max(1,v['groups']),dispatch_per_group_us=rate,
            avg_qd=np.average(st[:,3],weights=st[:,0]),front_us=front*1000/nb,wait_us=wait*1000/nb,
            **costs,wall_us=wall,recall=9735/10240,vram_gib=vram)
    passes=[summarize(b,log[16*b:16*(b+1)],stats[b:b+1]) for b in [0,1]]
    row=summarize(-1,log,stats)
    row.update(passed=int(vram<=7 and max(x['mean_ms'] for x in passes)<=10),qps0=passes[0]['qps'],qps1=passes[1]['qps'],mean0=passes[0]['mean_ms'],mean1=passes[1]['mean_ms'])
    if g:
        assert row['surviving_refs']==int(survivors[p].sum()) and row['supplements']==np.count_nonzero(masks[p])
        if slots==3:assert row['re_sense']==0
        if slots==0:assert row['hits']==0
    if p==1024 and slots==0:
        assert np.allclose(stats[:,0],tt['parallel_span_stat'][:,0],rtol=0,atol=1.e-10)
        for b,r in enumerate(log):
            old=tt['parallel_span'][32*(b//16):32*(b//16+1)]
            old=old[old[:,0]==meta[b,0]]
            assert np.max(abs(r[:7]-np.r_[old[0,2:6],old[:,6],old[1,10]]))<1.e-10
        assert abs(row['qps']-34942.36011683243)<1e-6
    print(p,g,slots,name,round(row['qps']),round(row['mean_ms'],3),round(row['useful_gbs'],1),round(row['hit_pct'],2),row['passed'],flush=True)
    return row,passes,batches
jobs=[(1024,0,i,'span') for i in [0,2]]
if mode in ('grid','cold'):jobs+=[(p,g,2,'feedback') for p in [512,640,384,768,960,256,64] for g in G[::-1]]
if mode=='diag':
    jobs=[(512,g,i,'ablation') for g in G for i in [0,1,3]]+[(512,g,2,'free') for g in G]
if mode=='selected':
    # Isolate cache effects at the two winners and the point with most hits.
    with (raw(sys.argv[6])/'grid.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['case']=='feedback' and int(r['passed'])]
    take=lambda key:max(rows,key=lambda r:float(r[key]))
    choices={(int(take(k)['P']),int(take(k)['grain'])) for k in ['qps','useful_gbs','hit_pct']}
    jobs=[(p,g,i,'ablation') for p,g in sorted(choices) if p!=512 for i in [0,1,3]]
    jobs.extend((p,g,2,'free') for p,g in sorted(choices) if p!=512)
    jobs.extend((p,65536,3,'ablation') for p in P if p!=512 and (p,65536) not in choices)
if mode=='base':jobs+=[(1024,0,1,'span')]
assert mode in ['grid','diag','base','cold','selected'] and jobs
print('numpy',np.__version__,mode,len(jobs),flush=True)
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    rows=list(pool.map(case,jobs))
write('grid.csv',[x[0] for x in rows])
write('passes.csv',[r for x in rows for r in x[1]])
write('batches.csv',[r for x in rows for r in x[2]])
