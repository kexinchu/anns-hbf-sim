"""Read-only T188 audit of H200-class BANG B160. No benchmark code is run."""
import hashlib
import math
from pathlib import Path
import re
import statistics
import sys

import numpy as np

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[1]
P50 = E.parent/'E050_serial-sharing'
sys.path.insert(0,str(P50/'verification'))
import inputs as review
from inputs import archived, check, csvrows, digest, eq, near, npz, prior, read

assert __debug__
R = E/'results'
A = E/'analysis'
P47 = review.P47
N = 1024
B = 160
WIDTHS = [160]*6 + [64]
SCALE = 67/14.56128


def provenance(rid):
    run = R/rid
    rec = read(run/'run.json')
    assert rec['run_id']==rid and rec['experiment_id']=='E052'
    assert rec['status']=='completed' and rec['exit_code']==0
    raw = {str(f.relative_to(ROOT)) for f in (run/'raw').rglob('*') if f.is_file()}
    assert raw==set(rec['raw_sha256'])
    for fn,sha in rec['raw_sha256'].items():
        assert digest(ROOT/fn)==sha
    if rec['environment']['resource']=='gpu':
        assert rec['environment']['processes']==''
        assert rec['environment']['lock'].endswith('30m.gpu.lock')
    print('receipt',rid,len(raw),rec['environment']['resource'],rec['status'])
    return len(raw)


def profile(f,b):
    """Read the kernel activity stream for one instrumented full-width group."""
    events=np.fromfile(f,dtype='<u8').reshape(-1,4).astype('i8')
    events=events[np.argsort(events[:,0],kind='stable')]
    pattern=[9]*7+[10,0,9,1,2,3]
    repeat=[4,5,10,9,1,9,2,6]
    n,rem=divmod(len(events)-len(pattern)-2,len(repeat))
    assert not rem and n>1
    eq(events[:,2],pattern+repeat*n+[7,8])
    totals=np.zeros((n+1,3,2))
    for i,(start,end,kind,blocks) in enumerate(events):
        assert end>=start
        assert blocks==(0 if kind==9 else b)
        us=(end-start)/1000
        # The B160 profile saturates the grid-scaling rule. Memsets have no launch floor.
        target=us/SCALE if kind==9 else min(us,max(1.,us/SCALE))
        if i<7:
            phase=(0,0)
        elif i<13:
            phase=(1,0)
        else:
            j,k=divmod(i-13,8)
            if j>=n:
                phase=(n,2)
            elif k<2:
                phase=(j+1,1)
            elif j==n-1:
                phase=(n,2)
            else:
                phase=(j+2,0)
        totals[phase]+=(us,target)
    near(totals[:,:,0].sum(),((events[:,1]-events[:,0])/1000).sum())
    return totals


def aligned(v,n):
    if len(v)==n:return v
    # Leave initialization, seed and last expansion untouched.
    return v[[0,1]+[round(2+i*(len(v)-4)/(n-4)) for i in range(n-3)]+[len(v)-1]]


def native(run,b=160):
    """Rebuild the foreground windows and CUPTI prices for each non-tail batch."""
    full=N//b
    shapes=np.fromfile(run/f'b{b}.m2.spans',dtype='<i8').reshape(full,2)
    cuts=np.fromfile(run/f'b{b}.m2.cuts',dtype='<i8').reshape(-1,b+3)
    ids=np.fromfile(run/f'b{b}.m2.ids',dtype='<u8').reshape(full*b,10)
    kernels=profile(run/f'b{b}.m1.kernels',b)
    data=[]
    pages=[]
    used=[]
    seen_rounds=0
    for j,(start,end) in enumerate(shapes):
        row=cuts[(cuts[:,0]>=start)&(cuts[:,0]<end)]
        assert row[0,0]>=start and row[-1,2]<=end
        assert np.all(row[:,0]<=row[:,1]) and np.all(row[:,1]<=row[:,2])
        assert np.all(row[:-1,2]<=row[1:,0])
        seen_rounds+=len(row)
        for result,walk in zip(ids[j*b:(j+1)*b],row[:,3:].T):
            assert walk[0]==143640 and set(result)<=set(walk)
            assert (walk>=-1).all() and (walk<30000000).all()
        # Charge all app intervals except the functional host copy to the emulated device.
        working=np.zeros((len(row),3))
        cursor=start
        for r,(ready,middle,finish) in enumerate(row[:,:3]):
            working[r,:2]=(ready-cursor,middle-ready)
            cursor=finish
        working[-1,2]=end-cursor
        assert working.sum()+(row[:,2]-row[:,1]).sum()==end-start
        requests=review.paths[j*b:(j+1)*b]
        n=max(map(len,requests))
        active=np.array([sum(len(path)>k for path in requests) for k in range(n)])
        original=aligned(working/1000,n)
        dev=aligned(kernels,n)
        host=(original-dev[:,:,0]).clip(min=0)
        price=original.copy()
        positive=dev[:,:,0]>0
        factor=dev[:,:,1][positive]/dev[:,:,0][positive]
        price[positive]=host[positive]+(original-host)[positive]*factor
        traffic=np.zeros_like(price)
        traffic[0,0]=b*(131072+399888+16+260)+4
        per_parent=1284+2048+260+65*128
        traffic[1:,0]=active[:-1]*per_parent
        traffic[1,0]+=b*(131072+2048)+524288
        traffic[-1,2]=active[-1]*per_parent+active.sum()*2048
        used.append(len(set().union(*map(set,requests)))*1024)
        seen=set()
        for t in range(n):
            fresh={path[t]//3 for path in requests if t<len(path)}-seen
            entry=np.stack((price[t],host[t],traffic[t]))
            if not fresh:
                data[-1][2][:,-1]+=entry.sum(axis=1)
                continue
            data.append((j,len(fresh),entry))
            pages.extend(sorted(fresh))
            seen.update(fresh)
    assert seen_rounds==len(cuts)
    costs=np.stack([item[2] for item in data])
    fraction=sum(len(set(v)&set(t)) for v,t in zip(ids,review.truth))/(len(ids)*10)
    mem=[int(s) for s in re.findall('device_(?:used|final)_bytes ([0-9]+)',(run/f'b{b}.m2.log').read_text())]
    assert len(mem)==2
    return dict(prices=costs,group=np.array([i[0] for i in data]),sizes=[i[1] for i in data],
                pages=pages,useful=used,recall=fraction,observed=max(mem))


def stage_matrix(z):
    result=[]
    for suffix in ('_us','_host_us','_bytes'):
        result.append(np.column_stack([z[k+suffix] for k in ('pre','overlap','post')]))
    return np.stack(result,axis=1)


def application():
    raw=R/'app-001/raw'
    chosen=npz(raw/'traces/bang_b160.npz')
    tail=npz(P47/'graph-final-001/raw/traces/bang_b64.npz')
    eq(chosen['B'],B)
    eq(chosen['recall'],9737/10240)
    eq(chosen['useful_bytes'][-1],tail['useful_bytes'][-1])
    assert len(chosen['useful_bytes'])==7
    nm=stage_matrix(chosen)
    tail_cost=stage_matrix(tail)[tail['batch']==15]
    near(nm[chosen['batch']==6],tail_cost)
    eq(chosen['pages'][chosen['cuts'][np.searchsorted(chosen['batch'],6)]:],
       tail['pages'][tail['cuts'][np.searchsorted(tail['batch'],15)]:])
    rows={r['rep']:r for r in csvrows(raw/'repeats.csv')}
    assert len(rows)==3
    best={}
    observed=[]
    for i in range(3):
        rep=f'repeat{i}'
        res=native(R/'native-001/raw'/rep)
        observed.append(res['observed'])
        eq(chosen['useful_bytes'][:6],res['useful'])
        eq(chosen['batch'][chosen['batch']<6],res['group'])
        eq(np.diff(chosen['cuts'])[chosen['batch']<6],res['sizes'])
        eq(chosen['pages'][:len(res['pages'])],res['pages'])
        totals=np.bincount(res['group'],res['prices'][:,0].sum(1))
        batch_app=np.r_[totals,tail_cost[:,0].sum()]
        check(rows[rep],B=B,full_queries=960,tail_queries=64,native_prefix_recall=res['recall'],
              prefix_mean_us=totals.mean(),app_us=batch_app.mean(),tail_us=batch_app[-1],
              app_query_weighted_us=batch_app.dot(WIDTHS)/N,no_ftl_gpu_qps=N*1e6/batch_app.sum())
        best[rep]=(batch_app.mean(),res)
        print('native',rep,'prefix_recall',res['recall'],'app_us',round(batch_app.mean(),6),'tail_us',round(batch_app[-1],6))
    winner=sorted(best,key=lambda k:best[k][0])[1]
    assert [k for k,r in rows.items() if int(r['chosen'])]==[winner]
    near(nm[chosen['batch']<6],best[winner][1]['prices'])
    peak=max(np.bincount(chosen['batch'],weights=np.diff(chosen['cuts'])))
    assert chosen['private_bytes']==801337*B+5+peak*4112
    base=read(P47/'graph-final-001/raw/inputs.json')
    assert chosen['shared_bytes']==max(base['pq_and_pivots']+base['runtime_and_slack'],max(observed)-801337*B-5)
    print('selected',winner,'median projected application price. Prefix and tail match E047 cost model.')
    return chosen,best,winner


def timing(durations):
    # One response time per admitted query. The final 64 queries each receive the last completion.
    samples=[us for width,us in zip(WIDTHS,durations) for _ in range(width)]
    return dict(qps=N*1e6/math.fsum(durations),mean_ms=statistics.fmean(samples)/1000,
                p99_ms=sorted(samples)[math.ceil(.99*(N-1))]/1000, full_mean_ms=statistics.fmean(durations[:6])/1000)


def service(h, old=None):
    m,lbl,lv=h['method'],h['name'],h['level']
    bang=m=='bang'
    assert h['B']==B and h['nb']==7 and h['status']=='ready'
    assert lbl==f'{m}_b160_{lv}'
    folder=R/'clock-001/raw' if bang else P50/'results/clock-spann-001/raw'
    data=npz(ROOT/h['source'])
    assert digest(ROOT/h['source'])==h['source_sha']
    cuts=data['cuts']
    batch=data['batch']
    lengths=np.diff(cuts)
    assert cuts[0]==0 and np.min(lengths)>0
    eq(np.unique(batch),np.arange(7))
    assert np.all(np.diff(batch)>=0)
    n=int(cuts[-1])
    assert h['npages']==n and h['rounds']==len(lengths)
    near(h['recall'],float(data['recall']))
    assert h['recall']==(9737 if bang else 9735)/10240
    if bang:
        for k in ('useful_bytes','shared_bytes','recall'):
            eq(old[k],data[k])
        if lv=='L1':
            for k in ('pages','batch','cuts'):
                eq(old[k],data[k])
        waves,planner,fenced=review.graph(data,h,old,B,lv)
        print(lbl,'directory waves',waves,'plan us/wave',planner.sum()/waves.sum())
    else:
        review.lists(data,h,review.previous('spann',B),m,B,lv,False)
        eq(review.previous('spann',B)['useful_bytes'],data['useful_bytes'])
    assert h['private']==data['private_bytes'] and h['shared']==data['shared_bytes']
    assert h['sqcq']==32*max(lengths)
    vram=int(data['shared_bytes'])+int(data['private_bytes'])+32*int(max(lengths))
    assert h['vram']==vram<=7*2**30
    recfile=ROOT/h['sq_input']
    rec=read(recfile)
    assert rec['source_sha']==h['source_sha'] and rec['source']==h['source']
    assert rec['gpu_kernel']==digest(E.parent/'E046_motivation-sg3/code/queue.cu')
    assert rec['gpu_header']==digest(E.parent/'E039_gpu-ftl-sg3/results/stable-001/raw/source/src/gpu_ftl.hpp')
    prior.verify_queue(dict(h,sq_sha=archived(recfile)),data)
    assert archived(prior.PRICES)==h['price_sha']
    prices=read(prior.PRICES)
    assert archived(folder/(lbl+'.txt'))==h['table_sha']
    table=np.loadtxt(folder/(lbl+'.txt'),dtype='i8',ndmin=2)
    eq(table[:,0],lengths)
    eq(table[:,1],batch)
    assert not table[:,4:6].any()
    eq(table[:,2::2],table[:,3::2])
    for key,fee,col in [('pre_us','sq',2),('post_us','cq',6)]:
        billed=prior.ftl_prices(prices,fee,lengths)
        near(h[fee+'_us'],billed.sum())
        eq(table[:,col],np.rint((data[key]+billed)*3e6))
    assert (data['planner_us']>=0).all()
    assert (data['planner_us']<=data['pre_us']+1e-7).all()
    near(data['planner_us'].sum(),h['planner_us'])
    app=data['pre_us']+data['post_us']
    near(app.sum(),h['app_us'])
    raw=folder/(lbl+'.json')
    archived(raw)
    d=read(raw)
    if bang:
        cross=R/'full-001/raw'
        assert raw.read_bytes()==(cross/(lbl+'.full.json')).read_bytes()==(cross/(lbl+'.fast.json')).read_bytes()
    wall=d['wall']
    assert n==d['pages']==d['hits']+d['sense'] and d['rx']==4096*n
    assert d['wire_sum_ps']==n*21334 and d['wire_sum_ps']<=16*d['wire_any_ps']<=16*d['live_time']/3
    assert 0<d['peak_qd']<=min(20000,max(lengths))
    assert d['gpu']==d['nominal']==int((table[:,2]+table[:,6]).sum())
    assert 0<=wall-d['gpu']-d['live_time']<=2*len(batch)
    endpoints=[0]+[t[1] for t in d['batches']]
    assert len(endpoints)==8 and endpoints[-1]==wall and endpoints[:-1]==[t[0] for t in d['batches']]
    lat=np.diff(endpoints)/3e6
    work=np.bincount(batch,weights=app)
    planned=np.bincount(batch,weights=data['planner_us'])
    total=np.bincount(batch,weights=table[:,2]+table[:,6])/3e6
    assert (lat>total).all()
    useful=int(data['useful_bytes'].sum())
    assert h['useful']==useful
    stats=timing(lat)
    stats.update(vram_GiB=vram/2**30,recall=h['recall'],pages_q=n/N,sense_q=d['sense']/N,
                 useful_GBs=useful*3000/wall,wire_GBs=4096*n*3000/wall,
                 any_pct=300*d['wire_any_ps']/wall,channel_pct=300*d['wire_sum_ps']/(16*wall),
                 planner_us_batch=planned.mean(),app_us_batch=work.mean(),ftl_us_batch=(h['sq_us']+h['cq_us'])/7,
                 hbf_us_batch=d['live_time']/3e6/7,rounds_batch=len(lengths)/7,
                 wall_ms=wall/3e9,any_ms=d['wire_any_ps']/1e9,peak_qd=d['peak_qd'],hits=d['hits'],
                 gpu_ms=d['gpu']/3e9,exposed_ms=(wall-d['gpu'])/3e9,ack_hash=str(d['ack_hash']))
    if bang:
        stats.update(planner_us_wave=planner.sum()/waves.sum(),waves=waves.sum(),
                     waves_weighted=np.dot(waves,WIDTHS)/N)
    print(lbl,'QPS',round(stats['qps'],3),'mean/full/P99 ms',
          *(round(stats[k],6) for k in ('mean_ms','full_mean_ms','p99_ms')),
          'pages',n,'GB/s',round(stats['useful_GBs'],4),'any %',round(stats['any_pct'],4))
    batches=[]
    for j in range(7):
        batches.append(dict(label=lbl,batch=j,size=WIDTHS[j],rounds=np.count_nonzero(batch==j),latency_us=lat[j],
                            app_us=work[j],planner_us=planned[j],ftl_us=total[j]-work[j],hbf_us=lat[j]-total[j]))
    return stats,batches,lat,planned


def batch_cost(matrix):
    return np.maximum(matrix[:,0,:],matrix[:,1,:]+matrix[:,2,:]/4.8e6).sum(axis=1)


def summary(rows,old,states,selected):
    repeats=csvrows(A/'repeats.csv')
    assert len(repeats)==6
    for row in repeats:
        level=row['level']
        key='bang_b160_'+level
        stats,batches,lat,planner=rows[key]
        raw=row['rep']
        rep=raw if raw.startswith('repeat') else 'repeat'+raw
        alternative=states[rep][1]
        saved=npz(R/'app-001/raw'/(rep+'.npz'))
        for k in ('batch','pages','cuts','useful_bytes'):
            eq(saved[k],old[k])
        actual=stage_matrix(saved)
        near(actual[saved['batch']<6],alternative['prices'])
        near(actual[saved['batch']==6],stage_matrix(old)[old['batch']==6])
        new=np.bincount(saved['batch'],batch_cost(actual))
        baseline=np.bincount(old['batch'],batch_cost(stage_matrix(old)))
        adjusted=lat+new-baseline
        point=timing(adjusted)
        if rep==selected:
            near(adjusted,lat)
        factor=point['qps']/stats['qps']
        check(row, chosen=int(rep==selected), **point, useful_GBs=stats['useful_GBs']*factor, any_pct=stats['any_pct']*factor)
        print('sensitivity',rep,level,'QPS',round(point['qps'],3),'mean',round(point['mean_ms'],6),
              'complete batches QPS',round(160000/point['full_mean_ms'],3))
    data=csvrows(A/'main.csv')
    assert len(data)==len(rows)==4
    seen=set()
    for r in data:
        label=r['method']+'_b160_'+r['level']
        assert label not in seen
        seen.add(label)
        s,bat,lat,planner=rows[label]
        must={'qps','mean_ms','full_mean_ms','p99_ms','recall','vram_GiB','useful_GBs','wire_GBs','any_pct'}
        assert must<=r.keys()
        check(r,B=B,W=1,**{k:v for k,v in s.items() if k in r})
        assert r['status']=='pass' and s['mean_ms']<=10 and s['vram_GiB']<=7
        print('complete batches',label,round(160000/s['full_mean_ms'],3),'QPS; last batch ms',round(lat[-1]/1000,6))
    if (A/'batches.csv').exists():
        records=csvrows(A/'batches.csv')
        assert len(records) in (14,28)
        keys=set()
        for r in records:
            key=r['label']
            j=int(r['batch'])
            assert (key,j) not in keys
            keys.add((key,j))
            check(r,**rows[key][1][j])
        print('batch rows verified:',len(keys))
    full=csvrows(A/'full_batches.csv')
    assert {r['label'] for r in full}==set(rows) and len(full)==4
    for r in full:
        s,_,lat,_=rows[r['label']]
        check(r,B=B,full_batches=6,full_mean_ms=s['full_mean_ms'],full_qps=960e6/sum(lat[:-1]),
              tail_ms=lat[-1]/1000,all_qps=s['qps'])
    paired=review.indexed(A/'paired.csv','level')
    sensitivity=review.indexed(A/'planner.csv','level','mode')
    for l in ('L0','L1'):
        bang,spann=(rows[k+'_b160_'+l][0] for k in ('bang','spann'))
        ratio=bang['qps']/spann['qps']
        check(paired.pop((l,)),B=B,bang_qps=bang['qps'],spann_qps=spann['qps'],
              spann_advantage_pct=100*(1/ratio-1),bang_change_pct=100*(ratio-1))
        label='bang_b160_'+l
        _,_,lat,normal=rows[label]
        sync=npz(R/'online-001/raw/traces'/(label+'.npz'))['sync_batch_us']
        for mode,extra in [('online',normal),('no_plan',normal*0),('host_fence',sync)]:
            durations=lat-normal+extra
            vals=timing(durations)
            ratio=lat.sum()/durations.sum()
            check(sensitivity.pop((l,mode)),B=B,planner_us_batch=extra.mean(),
                  planner_us_wave=extra.sum()/bang['waves'],**vals,pass_10ms=bool(vals['mean_ms']<=10),
                  any_pct=bang['any_pct']*ratio,useful_GBs=bang['useful_GBs']*ratio)
        print('H082',l,'BANG/SPANN',round(bang['qps']/spann['qps'],6),
              'BANG faster',bang['qps']>spann['qps'])
    assert not sensitivity and not paired


def main():
    review.inputs()
    runs={'native-001','app-001','online-001','sq-001','clock-001','full-001'}
    assert runs=={p.parent.name for p in R.glob('*/run.json')}
    print('verified sealed files',sum(provenance(rid) for rid in sorted(runs)))
    records=csvrows(A/'runs.csv')
    assert len(records)==6 and {r['run_id'] for r in records}==runs
    for r in records:
        rec=read(R/r['run_id']/'run.json')
        check(r,**{k:rec[k] for k in r})
    for folder,field in [('native-001','source_sha256'),('app-001','sha256'),('online-001',None)]:
        inputs=read(R/folder/'raw/inputs.json')
        for f,h in (inputs[field] if field else inputs).items():
            assert digest(ROOT/f)==h, f
    archived(P47/'graph-build-002/raw/src/bang')
    archived(P50/'results/bang-build-001/raw/planner.so')
    old,states,selected=application()
    rows={}
    for folder in (R/'clock-001/raw',P50/'results/clock-spann-001/raw'):
        archived(folder/'manifest.json')
        manifest=read(folder/'manifest.json')
        assert manifest['exe']=='experiments/E047_h200-comparison/results/build-001/raw/replay'
        assert archived(ROOT/manifest['exe'])==manifest['executable']
        for h in manifest['jobs']:
            if h['B']!=160: continue
            name=h['name']
            assert read(folder/(name+'.meta.json'))==h and name not in rows
            rows[name]=service(h,old)
    print('BANG',dict(review.C))
    summary(rows,old,states,selected)
    print('PASS: three native calibrations, six full batches and one tail, L0/L1 issue and directory costs, GPU FTL, serial SG3 and matched SPANN.')


if __name__=='__main__':
    main()
