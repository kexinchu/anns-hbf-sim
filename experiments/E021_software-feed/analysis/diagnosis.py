"""T055. Decompose the old front end and B64/W2 software targets, entirely offline."""
from pathlib import Path
import csv
from hashlib import file_digest
import json
import sqlite3
from contextlib import closing
from statistics import median
import numpy as np

A=Path(__file__).resolve().parent
X=A.parents[1]
source=X/'E016_batch-flow/results/gpu-001'
model=X/'E017_accelerator-scaling'
fitdir=model/'results/ticks-001'
last=X/'E020_return-path/results/primary-001'
cfg=json.loads((model/'configs/model.json').read_text())
R=cfg['fp32_tflops']/cfg['source_fp32_tflops']
stages=['route1','map1','sq1']
def raw(folder,name):
    p=folder/'raw'/name
    m=json.loads((folder/'run.json').read_text())
    assert m['status']=='completed' and m['exit_code']==0
    with p.open('rb') as f:
        assert file_digest(f,'sha256').hexdigest()==m['raw_sha256'][str(p.relative_to(X.parent))]
    return p
def read(folder,name):
    with raw(folder,name).open() as f:
        return list(csv.DictReader(f))
def write(name,rows):
    with (A/f'diagnosis_{name}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def scale(old,n,name):
    speed=min(R,max(1,R*24/132*min(132,n)/min(24,n))) if name!='ring_doorbell' else 1
    return min(old,max(1.,old/speed))
def profile():
    fees=[]
    kernels=[]
    for number in (1,2):
        rid=f'profile-{number:03d}'
        sql=raw(model/'results'/rid,'gpu.sqlite')
        with closing(sqlite3.connect(f'file:{sql}?mode=ro&immutable=1',uri=True)) as db:
            for rep in (0,1):
                for stage in stages:
                    [(a,b)]=db.execute('select start,end from NVTX_EVENTS where text=?',
                                       (f'p{rep}b64s0.{stage}',)).fetchall()
                    events=db.execute('''select s.value, k.end-k.start, k.gridX*k.gridY*k.gridZ,
                        k.blockX*k.blockY*k.blockZ from CUPTI_ACTIVITY_KIND_KERNEL k
                        join StringIds s on s.id=k.shortName where k.start>=? and k.end<=? order by k.start''',
                        (a,b)).fetchall()
                    copies=db.execute('''select copyKind,bytes,end-start from CUPTI_ACTIVITY_KIND_MEMCPY
                            where start>=? and end<=?''',(a,b)).fetchall()
                    memset=db.execute('''select coalesce(sum(end-start),0) from CUPTI_ACTIVITY_KIND_MEMSET
                            where start>=? and end<=?''',(a,b)).fetchone()[0]/1000
                    assert len(events) and (stage!='route1' or [k[0] for k in events[:2]]==['search_single_cta','head_scores'])
                    meta=dict(run=rid,rep=rep,stage=stage)
                    for j,(name,ns,g,t) in enumerate(events):
                        kernels.append(dict(**meta,j=j,name=name,grid=g,threads=t,source_us=ns/1000,
                                            projected_us=scale(ns/1000,g,name)))
                    this=kernels[-len(events):]
                    cpus=sum(ns for _,_,ns in copies)/1000
                    active=memset+sum(v['source_us'] for v in this)
                    projected=memset/R+sum(v['projected_us'] for v in this)
                    gap=(b-a)/1000-active-cpus
                    assert gap>=0
                    fees.append(dict(**meta,nvtx_us=(b-a)/1000,device_us=active,projected_us=projected,
                        memcpy_us=cpus,memset_us=memset,gap_us=gap,
                        h2d_bytes=sum(n for k,n,ns in copies if k==1),
                        d2h_bytes=sum(n for k,n,ns in copies if k==2)))
    fit={}
    for tag in stages:
        rows=[v for v in fees if v['stage']==tag]
        assert len(rows)==4
        src,new=[median(r[k] for r in rows) for k in ['device_us','projected_us']]
        [v]=[x for x in read(fitdir,'fit.csv') if (x['stage'],x['b'],x['split'])==(tag,'64','0')]
        np.testing.assert_allclose([src,new],[1000*float(v[k]) for k in ['other_device_ms','scaled_other_ms']])
        fit[tag]=src,new
    write('kernels',kernels)
    write('profile',fees)
    for name in ('search_single_cta','head_scores','sort_index','mark_pages','emit_pages'):
        if name=='sort_index':
            values=[[sum(v[k] for v in kernels if v['run']==r['run'] and v['rep']==r['rep']
                       and v['stage']=='route1' and v['j']>1) for k in ['source_us','projected_us']]
                       for r in fees if r['stage']=='route1']
        else:
            values=[[v[k] for k in ['source_us','projected_us']] for v in kernels if v['name']==name]
        assert len(values)==4
        print(name,'median µs raw / projected',np.median(values,axis=0))
    return fit

def report(fit):
    with np.load(raw(source,'trace.npz')) as z:
        data=z['data']
        idx=np.flatnonzero((data[:,2]==64)&(data[:,3]==0))
        idx=idx[np.argsort(1024*data[idx,0]+data[idx,1])]
        d=data[idx]
        assert len(idx)==32 and d[:,16].sum()==19470 and d[:,21].sum()==68008274
        np.testing.assert_array_equal(1024*d[:,0]+d[:,1],np.arange(0,2048,64))
    with np.load(raw(fitdir,'projections.npz')) as z:
        p=z['geometric'][idx]
    costs={}
    for j,stage in enumerate(stages):
        old,new=fit[stage]
        t=d[:,4+j]*1000
        costs[stage+'_raw_us']=t
        costs[stage+'_other_us']=np.maximum(0,t-old)
        costs[stage+'_device_us']=new*np.minimum(1,t/old)
    rem=sum(v for k,v in costs.items() if k.endswith('other_us'))
    dev=sum(v for k,v in costs.items() if k.endswith('device_us'))
    np.testing.assert_allclose(rem+dev,p[:,0]*1000)
    np.testing.assert_allclose(costs['route1_other_us'],p[:,15]*1000)
    write('front',[dict(i=i,rep=int(d[k,0]),lo=int(d[k,1]),**{name:v[k] for name,v in costs.items()},
                        other_us=rem[k],device_us=dev[k],total_us=rem[k]+dev[k]) for k,i in enumerate(idx)])
    print('mean µs',dict((k,round(v.mean(),3)) for k,v in costs.items()))
    grid=read(last,'grid.csv')
    ledger=[]
    trace=np.load(raw(last,'timeline.npz'))
    for path in ('full','span'):
        [summary]=[v for v in grid if v['path']==path]
        key=summary['key']
        t=trace[key]
        m=trace[key+'_inputs']
        stats=trace[key+'_stat']
        np.testing.assert_array_equal(t[:,0],np.repeat(idx,2))
        np.testing.assert_array_equal(m[:,0],idx)
        for label,sl,which in [('all',slice(None),[0,1]),('pass0',slice(16),[0]),('pass1',slice(16,None),[1])]:
            n=len(idx[sl])
            z=t.reshape(32,2,-1)[sl].reshape(2*n,-1)
            elapsed,active,blocked,dry,sat,depth,_,_,pages,rx_ms=stats[which].sum(axis=0)
            assert pages==d[sl,13].sum() and pages==z[:,14].sum()
            np.testing.assert_allclose(blocked+dry+sat,elapsed)
            actual_us=elapsed*1000/n
            target_us=d[sl,21].sum()*1024/1e6/n
            wire_MB=rx_ms*cfg['hbf_receive_gbs']/n
            useful=1000*target_us/actual_us
            wire=1000*wire_MB/actual_us
            link=cfg['hbf_link_gbs']
            if label=='all':
                np.testing.assert_allclose([wire,useful,actual_us],
                    [float(summary[k]) for k in ('wire_gbs','useful_gbs','batch_us')])
            if path=='full':np.testing.assert_allclose(wire_MB,pages*4096/1e6/n)
            # Incoming work leaves GPU postprocessing and exposed HBM contention intact.
            front=(dev+rem)[sl].mean()
            overhead=(m[sl,4].mean()*1000-front)
            post=((z[:,8]-z[:,7])+(z[:,10]-z[:,9])).sum()*1000/n
            free=z[:,16].sum()*1000/n
            loss=z[:,12].sum()*1000/n
            idle=z[:,11].sum()*1000/n
            np.testing.assert_allclose(front+overhead+post+free+loss+idle,actual_us,atol=1e-5)
            eff=target_us/wire_MB
            duty=active/elapsed
            active_wire=wire/duty
            np.testing.assert_allclose(link*duty*(active_wire/link)*eff,useful)
            item=dict(path=path,scope=label,old_batch_us=actual_us,goal_batch_us=target_us,
                need_net_saving_us=actual_us-target_us,need_qps=64e6/target_us,
                front_device_us=dev[sl].mean(),front_unattributed_us=rem[sl].mean(),front_us=front,
                window_prep_range_us=overhead,post_us=post,score_free_us=free,
                contention_us=loss,wait_us=idle,
                front_allow_if_same_loss_us=front-(actual_us-target_us),
                front_allow_if_no_loss_us=target_us-overhead-post-free,
                no_wait_and_no_contention_gbs=1000*target_us/(actual_us-loss-idle),
                no_unattributed_gpu_ceiling_gbs=1000*target_us/(actual_us-loss-idle-rem[sl].mean()),
                wire_gbs=wire,useful_gbs=useful,wire_link_pct=100*wire/link,
                useful_link_pct=100*useful/link,active_pct=100*duty,
                active_wire_gbs=active_wire,active_link_pct=100*active_wire/link,
                active_useful_gbs=useful/duty,active_needed_if_rate_held_pct=100000*duty/useful,
                payload_pct=100*eff,avg_qd=depth/elapsed,saturated_pct=100*sat/elapsed,
                no_request_pct=100*dry/elapsed,no_slots_pct=100*blocked/elapsed,
                rx_busy_pct=100*rx_ms/elapsed)
            ledger.append(item)
            if label=='all':print(path,{k:round(v,4) for k,v in item.items() if isinstance(v,float)})
    trace.close()
    write('budget',ledger)
if __name__=='__main__':
    report(profile())
