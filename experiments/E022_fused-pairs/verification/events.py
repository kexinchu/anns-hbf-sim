"""T061. Verify service accounting with T057 dispatch and T053 independent heap clock."""
from reference import *
import ctypes as ct,subprocess,tempfile,os
from collections import defaultdict
sys.path.insert(0,str(O/'verification'))
import clock_check as ticklib
from schedule import dispatch
from clock_check import eqt
@lru_cache(maxsize=1)
def local_clock():
    # Only the build location differs from the independent T057 clock.
    with tempfile.TemporaryDirectory(dir=V) as folder:
        lib=Path(folder)/'clock.so'
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(O/'verification/clock.cpp'),'-o',str(lib)],
                       check=True,env=dict(os.environ,TMPDIR=folder))
        fn=ct.CDLL(str(lib)).inspect
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*4+[ct.c_int]+[ct.c_void_p]*3
    fn.restype=None
    return fn
ticklib.inspect_fn=local_clock
def oracle():
    data=rows(V/'reference.csv');test=rows(E/'analysis/pairs.csv')
    assert len(data)==len(test)==64
    for a,b in zip(data,test):
        assert all(a[k]==b[k] for k in 'i j records pairs distinct owners_sha pairs_sha'.split())
        assert int(b['pages'])*4096==int(a['page_bytes'])
        assert int(b['once'])+int(b['twice'])+int(b['thrice'])==int(b['pairs'])
        assert int(b['twice'])+2*int(b['thrice'])==int(b['records'])-int(b['pairs'])
    return data
def getv(rows,key):return np.array([float(x[key]) for x in rows])
def metrics(raw,billname,targets):
    totals=0
    data=oracle()
    grid=rows(guard(raw/'grid.csv'))
    timing=np.load(guard(raw/'timeline.npz'))
    fees=defaultdict(dict)
    for b in rows(guard(raw/billname)):
        k=(b['ref_run'],b['case'],b['path'])
        tag=(int(b['i']),int(b['j']))
        assert tag not in fees[k]
        fees[k][tag]=b
    assert set(fees)=={(r['ref_run'],r['case'],r['path']) for r in grid}
    assert set(timing.files)=={r['key']+s for r in grid for s in ['','_stat','_work','_meta']}
    assert len(grid)==len(fees)
    assert set(targets)-set(r['case'] for r in grid)<=set(r['key'] for r in grid)|{'all'}
    samples=set()
    for r in grid:
        key,run,path,case=(r[k] for k in ('key','ref_run','path','case'))
        assert path in ('span','full')
        inc=fees[run,case,path]
        assert len(inc)==64
        seq=[inc[i,j] for i in ix for j in range(2)]
        front,prep,free,busy,cq,tail,plus,scored=[getv(seq,k) for k in 'front_ms prep_ms free_ms busy_ms cq_ms tail_ms extra_bytes scored'.split()]
        np.testing.assert_array_equal(front[0::2],front[1::2]);np.testing.assert_array_equal(prep[0::2],prep[1::2])
        assert np.array_equal(scored,getv(data,'records')) or np.array_equal(scored,getv(data,'pairs'))
        assert np.all(plus==plus[0]) and (plus>=0).all()
        y,s,m,w=[timing[key+k] for k in ('','_stat','_meta','_work')]
        assert y.shape==(64,26) and s.shape==(2,10) and m.shape==(32,10) and w.shape==(64,6)
        assert np.array_equal(m[:,0],ix) and np.array_equal(m[:,1:4],d[ix][:,[13,15,20]])
        eqt(m[:,4],front[0::2]+prep[0::2]+.010);eqt(m[:,5:7],0.)
        eqt(m[:,7],prep[0::2]);eqt(m[:,8],0.);eqt(m[:,9],np.tile(np.arange(0,32,2),2))
        eqt(w,np.column_stack((cq,free,tail,0*cq,busy,0*cq)))
        if case=='control':
            old=np.load(guard(O/'results'/run/'raw/timeline.npz'))
            k0='graph_'+path+'_2048_2_2_0_0'
            keep=list(range(20))+[23,24,25]
            np.testing.assert_array_equal(y[:,keep],old[k0][:,keep])
            np.testing.assert_array_equal(s,old[k0+'_stat'])
        elapsed=[];times=[];lat=[]
        for rep in (0,1):
            sl=slice(32*rep,32*rep+32)
            a=y[sl]
            l,t,ordered=dispatch(rep,2048,4096,2,a,m[rep*16:rep*16+16,4])
            eqt(ordered[:,7]+cq[sl],ordered[:,8]);eqt(ordered[:,9]+tail[sl],ordered[:,10])
            eqt(ordered[:,16],free[sl]);eqt(ordered[:,17],np.maximum(free[sl],busy[sl]))
            eqt(ordered[:,9]-ordered[:,8],free[sl]+ordered[:,12],2)
            np.testing.assert_array_equal(ordered[:,15],getv(data[sl],'records'))
            np.testing.assert_array_equal(4096*ordered[:,14],getv(data[sl],'page_bytes'))
            eqt(t,s[rep,0]);eqt(t,s[rep,2:5].sum())
            assert np.all(s[rep,6:8]<=[2*C,20000]) and s[rep,8]==d[ix[rep*16:rep*16+16],13].sum()
            if case in targets or key in targets or 'all' in targets:
                totals+=ticklib.media(rep,2048,4096,path,a,s[rep])
                samples.add(key)
            lat.append(np.repeat(l,64));elapsed.append(t)
        spent=sum(elapsed);avg=np.mean(lat,axis=1)
        useful=(getv(data,'distinct')*1024).reshape(2,32).sum(1)
        wire=getv(data,'span_bytes' if path=='span' else 'page_bytes').reshape(2,32).sum(1)
        assert np.max(np.abs(wire-s[:,9]*3.e9))<.01
        bw=useful/elapsed/1.e6
        oldz=np.load(FIX/'trace.npz')
        mandatory=int(d[:,18].max()-oldz['fixed_buffers'].sum())
        peak=d[ix,13].max()
        size=mandatory+4096*2**20+(30000000+28*peak+4*2**20)+40*2**20+2*(30000000+28*(2*C-peak))
        size+=int(path=='span')*60000000+plus.max()
        status='ok' if max(avg)<=10 and size<=7*2**30 else 'fail'
        assert r['status']==status and int(r['passed'])==int(status=='ok' and min(bw)>1000)
        by_us=1000/32
        volume=wire.sum()/1.e6
        rate=useful.sum()/1.e6
        expected=dict(vram_gib=size/2**30,recall=19470/20480,extra_bytes=plus.max(),qps=2048000/spent,mean_ms=np.mean(lat),
            qps0=1024000/elapsed[0],qps1=1024000/elapsed[1],mean0=avg[0],mean1=avg[1],p99_ms=np.percentile(lat,99),
            wire_gbs=volume/spent,useful_gbs=rate/spent,bw0=bw[0],bw1=bw[1],avg_qd=s[:,5].sum()/spent,max_qd=s[:,7].max(),
            active_pct=s[:,1].sum()*100/spent,blocked_pct=s[:,2].sum()*100/spent,dry_pct=s[:,3].sum()*100/spent,
            full_pct=s[:,4].sum()*100/spent,active_util_pct=100*volume/(3072*s[:,1].sum()),payload_pct=100*rate/volume,
            link_useful_pct=100*rate/spent/3072,front_us=front.mean()*1000,prep_us=prep.mean()*1000,
            cq_us=cq.sum()*by_us,tail_us=tail.sum()*by_us,post_us=(cq+tail).sum()*by_us,score_us=free.sum()*by_us,
            busy_score_us=np.maximum(free,busy).sum()*by_us,wait_us=y[:,11].sum()*by_us,
            contention_us=y[:,12].sum()*by_us,wall_us=spent*by_us,pages_q=31143678/2048,wire_MB_q=volume/2048,useful_MB_q=rate/2048,
            scored=scored.sum(),hbm_payload_gbs=(volume+scored.sum()*1024/1.e6)/spent)
        assert abs(expected['wall_us']-10-sum(expected[x+'_us'] for x in ['front','prep','post','score','wait','contention']))<1.e-4
        for k,v in expected.items():
            assert np.isclose(v,float(r[k]),rtol=1.e-11,atol=1.e-6),(key,k,v,r[k])
        print(key,'QPS / mean / P99 / effective',*(round(expected[k],4) for k in ('qps','mean_ms','p99_ms','useful_gbs')),flush=True)
    print('PASS all',len(grid),'billed rows, independent per-page samples',sorted(samples),'reads',totals)
if __name__=='__main__':
    metrics(E/'results'/sys.argv[1]/'raw',sys.argv[2],sys.argv[3:])
