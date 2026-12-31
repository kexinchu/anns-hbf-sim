"""T174, independent checks from E047 receipts, frozen membership and raw clocks.
No performance run and no import from the experiment's modeling code.
Run from the repository root with .venv/bin/python -B.
"""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import median
from bisect import bisect_left
import hashlib, csv, json, math, sys
import numpy as np
E=Path('experiments/E047_h200-comparison')
R=E/'results'
U=E.parent/'E046_motivation-sg3'
A=E/'analysis/main'
N=1024
GiB=1024**3
LIMIT=7*GiB
TICKS=3*10**12
def read(p):
    return json.loads(Path(p).read_bytes())
def rows(p):
    with Path(p).open() as f:
        return list(csv.DictReader(f))
def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def cmp(x,y):
    assert math.isclose(float(x),float(y),rel_tol=5e-11,abs_tol=1e-10),(x,y)
def match(row,values):
    for k,v in values.items():
        assert k in row,(k,row.keys())
        if isinstance(v,str):
            assert v==row[k],(k,v,row[k])
        else:
            try:cmp(v,row[k])
            except Exception as ex:raise AssertionError((k,v,row[k])) from ex
def inputs():
    global truth,answers,cands,bang,sp,sd,rr,sids,price,cold
    truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280,:10]
    q=np.load('build/laion-ivf/graph-v1/query.npy',mmap_mode='r')[:N]
    assert hashlib.sha256(q.tobytes()).hexdigest()=='cbd05e552a87abbca24c724a1acb84d5595d83b5c4afca688c648d967779f05b'
    assert hashlib.sha256(truth.tobytes()).hexdigest()=='e5892f7430bd2faeb52c1b38b36b6899739d012e6964efd9117001b354c0ca16'
    graph=Path('build/tier30/graph')
    cuts=np.fromfile(graph/'test.L77.r3.m2.cuts','<i8').reshape(-1,7)
    groups=np.fromfile(graph/'test.L77.r3.m2.spans','<i8').reshape(-1,2)
    bang=np.full((N,127),-1,np.int32)
    for j,(begin,end) in enumerate(groups):
        wave=cuts[(cuts[:,0]>=begin)&(cuts[:,0]<end),3:]
        bang[4*j:4*j+4,:len(wave)]=wave.T
    sp=dict(np.load('build/tier30/spann/staged/p35.npz'))
    sd=dict(np.load('build/tier30/spann/directory.npz'))
    sids=np.memmap('build/tier30/spann/posting_ids.i32','<i4','r')
    rr=dict(np.load(U/'results/rummyroute-001/raw/route.npz'))
    answers={'bang':np.fromfile(graph/'test.L77.r3.m2.ids','<u8').reshape(-1,10),
             'spann':sp['answers'][:N],
             'rummy':np.load(U/'results/actual-rummy-002/raw/p300.npz')['answers']}
    cold={}
    cands={}
    for m,width,cap in [('ivf',256,256),('fusion',32,96)]:
        old=np.load(U/f'results/ivf-001/raw/traces/{m}_p350_r0.npz')
        idx=np.r_[0,np.flatnonzero(np.diff(old['batch']))+1]
        assert len(idx)==N//4
        c=old['cuts'];pg=old['pages']
        cold[m]=[pg[c[i]:c[i+1]] for i in idx]
        inp=np.load(f'build/tier-frontier/ivf/30m.p350.w{width}.n1024.npz')
        assert np.all(inp['scanned'][:N]==cap)
        cands[m]=inp['candidates'][:N,:cap]
        answers[m]=inp['answers'][:N]
        np.testing.assert_array_equal(answers[m],np.load(R/'ivf-app-002/raw/verified.npz')['answer'+str(width)])
        assert all(set(x)<=set(y) for x,y in zip(answers[m],cands[m]))
    assert all(set(x)<=set(y) for x,y in zip(answers['bang'],bang))
    for m,expected in [('bang',9737),('spann',9735),('rummy',9745),('ivf',9758),('fusion',9758)]:
        assert len(answers[m])==N and all(len(set(x))==10 for x in answers[m])
        hits=sum(len(set(x)&set(y)) for x,y in zip(answers[m],truth))
        print(m,'hits',hits,'of',10*N)
        assert hits==expected
    fee=read(U/'results/price-002/raw/prices.json')
    price={}
    for side in ('sq','cq'):
        bysize={}
        for r in fee:
            size=r['n']
            blocks=math.ceil(size/256)
            ratio=67/14.56128
            speed=max(1,min(ratio,ratio*(min(1,blocks/132)/min(1,blocks/24))))
            raw=median(r[side]);bysize[size]=min(raw,max(1,raw/speed))
        price[side]=bysize
def fee(sizes,side):
    f=price[side];keys=sorted(f);width=max(keys)
    def one(count):
        full,last=divmod(int(count),width)
        base=full*f[width]
        if not last:return base
        if last in f:return base+f[last]
        i=bisect_left(keys,last);a,b=keys[i-1:i+1]
        return base+((b-last)*f[a]+(last-a)*f[b])/(b-a)
    cache={n:one(n) for n in set(sizes)}
    return np.array([cache[n] for n in sizes])
def quality(z,m,B):
    assert int(z['B'])==B and str(z['method'])==m
    if 'answers' in z:np.testing.assert_array_equal(z['answers'],answers[m])
    elif m!='bang':assert m=='spann' and z['capacity_only']
    recall=sum(len(set(x)&set(y)) for x,y in zip(answers[m],truth))/(10*N)
    cmp(recall,z['recall']);assert .95<=recall<=.953
    return recall
def layout(z,m,B,deep):
    batch=z['batch'];cuts=z['cuts'];nb=math.ceil(N/B)
    lengths=np.diff(cuts)
    assert cuts[0]==0 and min(lengths)>0 and len(batch)==len(lengths)
    assert (np.diff(batch)>=0).all() and np.array_equal(np.unique(batch),np.arange(nb))
    assert len(z['useful_bytes'])==nb and np.all(z['useful_bytes']%1024==0)
    assert np.all(np.bincount(batch,weights=lengths)*4096>=z['useful_bytes'])
    if 'spans' in z:
        assert z['spans'][:,1].sum()==cuts[-1]
    else:
        assert len(z['pages'])==cuts[-1] and z['pages'].max()<(1<<27)
    if m=='spann':
        assert len(lengths)==nb and int(z['private_bytes'])>=int(lengths.max())*4096
    if m=='rummy':
        assert lengths.max()<=8192 and int(z['private_bytes'])>=2*4096*8192
    if m in cands:
        assert len(lengths)==nb*(2 if m=='ivf' else 4)
        assert int(z['private_bytes'])>=int(z['landing_pages'])*4096
    if m=='bang':
        assert abs(z['private_bytes']-(801337*B+5+int(max(np.bincount(batch,weights=lengths)))*4112))==0
    lo=np.searchsorted(batch,np.arange(nb+1))
    if m in cands and B>=4:
        assert B%4==0
        for j in range(nb):
            first=j*B//4
            required=np.unique(np.concatenate(cold[m][first:first+B//4]))
            a=lo[j]
            np.testing.assert_array_equal(required,z['pages'][cuts[a]:cuts[a+1]])
    for j in range(nb):
        if not deep and j not in (0,nb//2,nb-1):continue
        ix=slice(j*B,min(N,(j+1)*B));a,b=lo[j:j+2]
        if m=='bang':
            g=bang[ix];v=g[g>=0];size=len(set(v))
            seen=set()
            for wave in g.T:
                take={int(i)//3 for i in wave if i>=0}-seen
                if not take:continue
                np.testing.assert_array_equal(sorted(take),z['pages'][cuts[a]:cuts[a+1]])
                a+=1;seen.update(take)
            assert a==b
        elif m in cands:
            v=cands[m][ix];size=len(set(v.flat))
            assert (z['pages'][cuts[a]:cuts[a+1]]>=7_500_000).all()
            seen=set();step=256 if m=='ivf' else 32
            for i in range(a+1,b):
                k=i-a-1
                fresh={int(x)//4 for x in v[:,k*step:(k+1)*step].flat}-seen
                np.testing.assert_array_equal(sorted(fresh),z['pages'][cuts[i]:cuts[i+1]])
                seen.update(fresh)
        elif m=='spann':
            heads=np.unique(sp['selected_heads'][ix][sp['active'][ix]])
            rec=sd['record_offsets']
            current=np.concatenate([sids[rec[i]:rec[i+1]] for i in heads])
            # A bitmap counts each physical posting ID once in this batch.
            assert np.min(current)>=0 and np.max(current)<30_000_000
            bitmap=np.zeros(30_000_000,dtype=bool)
            bitmap[current]=True
            size=np.count_nonzero(bitmap)
            assert size<=len(current) and np.diff(sd['offsets'])[heads].sum()==lengths[j]
        elif m=='rummy':
            h=np.unique(rr['p300'][ix])
            size=int(rr['lens'][h].sum())
            assert int(((rr['lens'][h]+3)//4).sum())==cuts[b]-cuts[a]
        else:raise AssertionError(m)
        assert size*1024==z['useful_bytes'][j],(m,B,j,size,z['useful_bytes'][j])
def check_shape(o,name,deep):
    h=read(o/(name+'.json'))
    src=Path(h['source'])
    assert digest(src)==h['source_sha'] and digest(h['sq_input'])==h['sq_sha'] and digest(o/(name+'.txt'))==h['table_sha']
    with np.load(src) as inp:z=dict(inp)
    m=h['method'];B=h['B'];nb=math.ceil(N/B)
    recall=quality(z,m,B)
    if 'paired_route' in z:
        for key,measured in [('route','paired_route'),('scores','paired_score')]:
            rep=o.name
            if rep in ('repeat1','repeat2'):val=np.median(z[measured][:,int(rep[-1])-1],axis=1)
            else:val=np.median(z[measured],axis=(1,2))
            np.testing.assert_array_equal(z[key],val)
    layout(z,m,B,deep)
    pages=np.diff(z['cuts']).astype('i8')
    assert h['nb']==nb and int(z['cuts'][-1])==h['npages'] and int(z['useful_bytes'].sum())==h['useful']
    assert h['shared']==int(z['shared_bytes']) and h['private']==int(z['private_bytes'])
    assert h['sqcq']==int(max(pages))*32
    sq=read(h['sq_input'])
    path=Path(sq['path']);assert path==Path(h['sq_file']) and path.stat().st_size==int(sum(pages))*4
    assert sq['packed']==h['packed'] and sq['cuts']==hashlib.sha256(z['cuts'].astype('<i8').tobytes()).hexdigest()
    if deep:assert digest(path)==h['packed']
    at=np.linspace(0,int(pages.sum())-1,num=min(2048,int(pages.sum())),dtype='i8')
    cmd=np.memmap(path,'<u4','r')[at]
    logical=cmd%16+cmd//64*16
    if 'spans' in z:
        idx=np.r_[0,z['spans'][:,1].cumsum(dtype='i8')]
        pos=np.searchsorted(idx,at,side='right')-1
        expected=z['spans'][pos,0]+at-idx[pos]
    else:expected=z['pages'][at]
    np.testing.assert_array_equal(logical,expected)
    a=np.loadtxt(o/(name+'.txt'),dtype='i8',ndmin=2)
    np.testing.assert_array_equal(a[:,0],pages);np.testing.assert_array_equal(a[:,1],z['batch'])
    for i,(stage,charge) in enumerate([('pre',fee(pages,'sq')),('overlap',0.),('post',fee(pages,'cq'))]):
        t=z[stage+'_us'];host=z[stage+'_host_us'];traffic=z[stage+'_bytes']
        assert np.all(t>=host-1e-7) and np.min(host)>=0 and np.min(traffic)>=0
        for j,limit in enumerate([4800,1800]):
            exp=np.maximum(t,host+traffic/1000/limit)+charge
            assert np.max(abs(np.rint(exp*3e6)-a[:,2+i*2+j]))<=1
    assert np.all(a[:,2::2]<=a[:,3::2])
    return dict(m=m,B=B,nb=nb,useful=h['useful'],recall=recall,n=int(pages.sum()),
                rounds=len(pages),shared=h['shared'],per=h['private']+h['sqcq'],
                nom=int(a[:,2::2].sum()),slow=int(a[:,3::2].sum()),
                long=int(pages[np.searchsorted(z['batch'],np.arange(nb))].sum())*4096 if m in cands else 0)
def timed(h,w,v):
    n=h['n'];b=h['B'];nb=h['nb']
    assert n==v['pages']==v['sense']+v['hits']
    assert v['rx']==n*4096 and 0<v['peak_qd']<=min(n,20_000)
    assert v['wire_sum_ps']==n*math.ceil(4096*1000/192)
    wall=v['wall'];gmt=v['gpu'];wire=v['wire_sum_ps']
    assert h['nom']==v['nominal']<=gmt<=h['slow']+3*h['rounds']
    assert abs(gmt)<=wall and v['rx']<=wall
    active=v['wire_any_ps']
    assert 0<wire<=16*active and active<=wire and 3*active<=v['live_time']<=wall
    batches=v['batches']
    assert len(batches)==nb and max(a[1] for a in batches)==wall
    arrivals=[x[0] for x in batches]
    assert arrivals==[0]*w+sorted(y for x,y in batches)[:nb-w]
    assert all(y>x for x,y in batches)
    sizes=[min(N-x,b) for x in range(0,N,b)]
    lat=sorted((y-x)/(TICKS/1e3) for (x,y),k in zip(batches,sizes) for _ in range(k))
    assert len(lat)==N
    elapsed=wall/TICKS
    avg=math.fsum(lat)/N
    result=dict(qps=N/elapsed,mean_ms=avg,p99_ms=lat[math.ceil(.99*(N-1))],interval_ms=elapsed*1000/nb,
                useful_GBs=h['useful']/elapsed/1e9,wire_GBs=n*4096/elapsed/1e9,
                long_GBs=h['long']/elapsed/1e9,any_pct=active/1e12/elapsed*100,channel_pct=wire/1e12/elapsed/16*100,
                channels_when_active=wire/active,wall_ms=elapsed*1000,peak_qd=v['peak_qd'],
                gpu_and_control_pct=gmt/wall*100,no_wait_qps=N/(h['nom']/TICKS),
                rx_pct=v['rx']/wall*100,inflight_pct=v['live_time']/wall*100,any_ms=active/1e9,
                gpu_ms=gmt/(TICKS/1e3),exposed_ms=(wall-gmt)/(TICKS/1e3),
                status='latency' if avg>10 else 'pass')
    assert result['useful_GBs']+result['long_GBs']<=result['wire_GBs']+1e-8
    assert result['wire_GBs']<=3000 and result['qps']<=result['no_wait_qps']+1e-9
    assert result['any_pct']+1e-10>=result['channel_pct'] and result['channels_when_active']<=16
    assert abs(result['channel_pct']/100*3072-result['wire_GBs'])<.1
    return result
def check_anchor():
    c=read(E.parent/'E038_anns-sg3-replay/input/contract.json')
    assert c['batch_size']==64 and c['batches']==16 and c['repetitions']==2
    ticks=any_ps=sending=pages=0;lat=[]
    for rep in [0,1]:
        cur=R/f'anchor-001/raw/r{rep}'
        old=U/f'results/wire64-001/raw/r{rep}'
        for what in ('groups.csv','stats.json'):
            assert digest(cur/what)==digest(old/what)
        old_sha=read(old/'receipt.json')['sha256']
        new_sha=read(cur/'receipt.json')['sha256']
        assert {Path(p).name:d for p,d in old_sha.items()}=={Path(p).name:d for p,d in new_sha.items()}
        v=read(cur/'stats.json');a=rows(cur/'groups.csv')
        assert len(a)==32 and v['drained'] and v['tr_us']==2 and v['strict']==0 and v['gpu_sq']
        assert v['pages']==v['cq_retired']==v['delivered']==c['pages_per_pass']==sum(int(j['pages']) for j in a)
        assert v['peak_qd']<=20_000 and v['peak_slots']==2
        assert int(a[-1]['end'])==v['wall_ticks']
        for i in range(0,32,2):
            assert a[i]['admit']==a[i+1]['admit']
            lat.append((int(a[i+1]['end'])-int(a[i]['admit']))/3e9)
        ticks+=v['wall_ticks'];any_ps+=v['wire_any_ps'];sending+=v['link_busy_ps'];pages+=v['pages']
    sec=ticks/TICKS
    return dict(method='strong',B=64,W=2,recall=c['hits_per_pass']/N/10,qps=N*2/sec,
                mean_ms=math.fsum(lat)/len(lat),p99_ms=max(lat),any_pct=100*(any_ps*1e-12)/sec,
                channel_pct=100*(sending*1e-12)/sec/16,channels_when_active=sending/any_ps,
                useful_GBs=2*c['useful_bytes_per_pass']/sec/1e9,wire_GBs=pages*4096/sec/1e9)
def receipts(metas):
    checked=0;size=0
    for obj in metas:
        assert obj['experiment_id']=='E047' and obj['command'] and obj['created_at']<=obj['started_at']<=obj['finished_at']
        if obj['status']=='completed':
            assert obj['exit_code']==0 and obj['raw_paths'] and obj['environment']['lock']
            assert all(p in obj['raw_sha256'] for p in obj['raw_paths'])
        else:assert obj['status'] in ('failed','invalid')
        for p,d in obj.get('raw_sha256',{}).items():
            assert digest(p)==d,p
            size+=Path(p).stat().st_size;checked+=1
    print('receipt files checked',checked,'bytes',size,flush=True)
def parity(metas):
    tests=0;total=0;production=[]
    for obj in metas:
        if obj['status']!='completed':continue
        raw=R/obj['run_id']/'raw'
        for ref in sorted(raw.glob('*.full.json')):
            stem=ref.name.removesuffix('.full.json')
            assert ref.read_bytes()==(raw/(stem+'.fast.json')).read_bytes(),ref
            d=read(ref)
            tests+=1;total+=d['pages']
            if obj['run_id']!='parity-001':production.append((stem,d['pages'],len(d['batches'])))
    print('calendar parity',tests,'samples',total,'pages','production',production,flush=True)
    assert tests>=5
    return production
def bang_sensitivity():
    folder=R/'graph-sensitivity-001/raw'
    traces=rows(folder/'runs.csv')
    options=[]
    for b in (384,448):
        times=[]
        for r in [r for r in traces if int(r['B'])==b]:
            values=read(folder/f"bang_b{b}_r{r['rep']}/w1.json")
            ticks=values['wall'];group=values['batches']
            assert len(group)==3 and group[2][1]==ticks
            perf=N*TICKS/ticks
            weighted=sum((y-x)*k for (x,y),k in zip(group,(b,b,N-2*b)))/(N*3e9)
            prefix=group[1][1]/(2*3e9)
            cmp(r['qps'],perf);cmp(r['mean_ms'],weighted)
            times.append((perf,weighted,prefix))
            if int(r['chosen']):options.append((b,perf,weighted))
        assert len(times)==3
        print('BANG',b,'three (qps, mean_ms, full_batch_mean_ms) trials',times)
    return options
def extra_tables(obs,opt,strong):
    def verify(row,v):
        keys=['method','B','W','qps','recall','mean_ms','p99_ms','useful_GBs','wire_GBs','any_pct','channel_pct']
        match(row,{k:v[k] for k in keys})
        cmp(row['active_GBs'],v['wire_GBs']/(v['any_pct']*.01))
        cmp(row['payload_pct'],100*v['useful_GBs']/v['wire_GBs'])
        cmp(row['MB_q'],1000*v['useful_GBs']/v['qps'])
    for r in rows(A/'delivery.csv'):
        verify(r,strong if r['method']=='strong' else opt[r['view'],r['method']])
    for r in rows(A/'tails.csv'):
        v=opt[r['view'],r['method']]
        verify(r,v)
        timed_batches=read(R/v['run']/'raw'/(v['label']+'.json'))['batches']
        lat=[(y-x)/3e9 for x,y in timed_batches]
        n,tail=divmod(N,v['B'])
        match(r,dict(full_batches=n,tail=tail,full_mean_ms=math.fsum(lat[:n])/n,
                     tail_ms=lat[-1] if tail else '',wall_max_ms=max(lat)))
    for r in rows(A/'coverage.csv'):
        group=[x for x in obs.values() if x['method']==r['method']]
        counts=Counter(x['status'] for x in group)
        match(r,dict(shapes=len({x['B'] for x in group}),configs=len(group),
                     **{k:counts[k] for k in ['pass','latency','window','vram']}))
    limits=rows(A/'latency_budget.csv')
    for r in limits:
        selected=max((v for v in obs.values() if v['method']==r['method'] and 'qps' in v
                      and v['mean_ms']<=float(r['limit_ms'])), key=lambda v:v['qps'])
        verify(r,selected)
    print('checked',len(limits),'latency-budget optima, delivery and tail tables')
    for name in ('profile_crosscheck','paired','paired_profile'):
        path=A/(name+'.csv')
        if not path.exists():continue
        cache={}
        for r in rows(path):
            folder=(R/'cross-001/raw' if name=='profile_crosscheck' else (R/'validate-nsys-001/raw' if name=='paired_profile' else R/'sweep-pair-001/raw'/r['run']))
            m=r.get('method','spann')
            stem=f"{m}_b{r['B']}"
            key=(folder,stem)
            if key not in cache:cache[key]=check_shape(folder,stem,False)
            v=timed(cache[key],int(r['W']),read(folder/f"{stem}_w{r['W']}.json"))
            match(r,{k:v[k] for k in ('qps','mean_ms','p99_ms','any_pct','useful_GBs','channel_pct','wire_GBs')})
        print(name,len(cache),'supplementary shapes')
def basic(formatted):
    return f"{formatted['qps']:,.2f} QPS  {formatted['mean_ms']:.6f} ms  {formatted['useful_GBs']:.5f} GB/s  {formatted['any_pct']:.6f}%"
def main():
    assert __debug__
    partial='--partial' in sys.argv
    inputs()
    all_runs=[read(p) for p in sorted(R.glob('*/run.json'))]
    print('run counts',Counter(obj['status'] for obj in all_runs))
    print('excluded failed runs',[a['run_id'] for a in all_runs if a['status']=='failed'])
    if not partial:
        if '--draft' not in sys.argv:assert all(x['status'] in ('failed','invalid','completed') for x in all_runs)
        receipts([x for x in all_runs if x['status'] in ('completed','failed','invalid')])
    validation=parity(all_runs)
    strong=check_anchor()
    sens=bang_sensitivity()
    print('E039 reference',basic(strong))
    chosen=defaultdict(set)
    if not partial:
        match(rows(A/'strong.csv')[0],strong)
        grid=rows(A/'grid.csv')
        bykey={r['label']:r for r in grid}
        assert len(bykey)==len(grid)
        runids=set(r['run'] for r in grid)
        for what in ['best','unconstrained','b4w1','b64w2']:
            for r in rows(A/(what+'.csv')):chosen[r['method']].add(int(r['B']))
        assert {x[0].split('_')[0] for x in validation}>=set(answers)
        print('grid runs',sorted(runids))
        assert {'sweep-graph-001','sweep-mixed-001','sweep-rummy-001','sweep-spann-001'}<=runids
        if (A/'initial_pairs.csv').exists():
            prior=rows(A/'initial_pairs.csv')
            assert len(set(x['label'] for x in prior))==len(prior)
            for x in prior:
                y=bykey[x['label']]
                assert x['method']=='spann' and y['run'].startswith('sweep-pair') and x['run']!=y['run']
                assert all(x[k]==y[k] for k in ('B','W','recall','pages_q','useful_Bq','rounds_batch'))
                stem=x['label'].rsplit('_w',1)[0]
                old=read(R/x['run']/'raw'/(stem+'.json'))
                new=read(R/y['run']/'raw'/(stem+'.json'))
                assert old['private']==new['private'] and old['sqcq']==new['sqcq'] and old['packed']==new['packed']
                change=new['shared']-old['shared']
                assert change==2*1024**2
                cmp(float(y['vram_GiB'])-float(x['vram_GiB']),change/GiB)
                assert (float(y['vram_GiB'])<=7)==(float(x['vram_GiB'])<=7)
            assert set(x['label'] for x in prior)==set(y['label'] for y in grid if y['run'].startswith('sweep-pair'))
            print('superseded calibrations',len(prior))

    else:runids={p['run_id'] for p in all_runs if p['run_id'] in ('sweep-graph-001','sweep-spann-001','sweep-rummy-001','sweep-mixed-001') and p['status']=='completed'}
    obs={};widths=defaultdict(set);shapes=0
    for rid in sorted(runids):
        raw=R/rid/'raw'
        manifest=read(raw/'manifest.json')
        if not partial:
            approved=[entry for entry in manifest if bykey[entry['label']]['run']==rid]
            removed=[entry for entry in manifest if bykey[entry['label']]['run']!=rid]
            # A superseded calibration must be replaced for every W of its B.
            assert {x['name'] for x in removed}.isdisjoint({x['name'] for x in approved})
            print(rid,'replaced shapes',sorted({x['name'] for x in removed}))
            manifest=approved
        for name in sorted(set(x['name'] for x in manifest)):
            m,b=name.split('_b');b=int(b)
            h=check_shape(raw,name,b in chosen[m]);shapes+=1
            items=[j for j in manifest if j['name']==name]
            for j in items:
                label=j['label'];w=j['W']
                assert w>=1 and label==name+'_w'+str(w) and label not in obs
                capacity=h['shared']+w*h['per']
                invalid='vram' if capacity>LIMIT else 'window' if h['nb']<w else ''
                assert j['vram']==capacity and j['invalid']==invalid
                obj=dict(method=m,B=b,W=w,status=invalid,recall=h['recall'],vram_GiB=capacity/GiB,
                         pages_q=h['n']/N,rounds_batch=h['rounds']/h['nb'],codes_Bq=h['long']/N,
                         useful_Bq=h['useful']/N,run=rid,label=label)
                path=raw/(label+'.json')
                assert path.exists()==(not invalid)
                if not invalid:obj.update(timed(h,w,read(path)))
                obs[label]=obj
                widths[m].add((b,w))
                if not partial:
                    match(bykey[label],obj)
                    if invalid:assert bykey[label]['qps']=='' and bykey[label]['any_pct']==''
        print(rid,len(manifest),'points',flush=True)
    print('shapes',shapes,'points',len(obs),Counter(j['status'] for j in obs.values()))
    if not partial:
        assert len(bykey)==len(obs)
        assert set(widths)==set(answers)
        if '--draft' not in sys.argv and any(i.startswith('sweep-ivfedge') for i in runids):
            for m in ('ivf','fusion'):
                assert all((b,w) in widths[m] for b in (96,112,120) for w in (1,2,4,8))

        for m in widths:
            assert all((b,w) in widths[m] for b in (1,4,8,16,32,64,128,256) for w in (1,2,4,8))
    opt={}
    for name in ['best','unconstrained','b4w1','b64w2']:
        if not partial:
            csvsel={r['method']:r for r in rows(A/(name+'.csv'))}; assert set(csvsel)==set(answers)
        for m in sorted(widths):
            p=[r for r in obs.values() if r['method']==m]
            if name in ('best','unconstrained'):
                eligible=[r for r in p if r['status']=='pass' or name=='unconstrained' and 'qps' in r]
                if partial and not eligible:continue
                chosenrow=max(eligible,key=lambda q:q['qps'])
            else:
                code='b4_w1' if name=='b4w1' else 'b64_w2'
                if partial and m+'_'+code not in obs:continue
                chosenrow=obs[m+'_'+code]
            if not partial:match(csvsel[m],chosenrow)
            opt[name,m]=chosenrow
            print(name,chosenrow['label'],basic(chosenrow) if 'qps' in chosenrow else chosenrow['status'])
    if not partial:
        extra_tables(obs,opt,strong)
        for b,perf,mean_ms in sens:
            match(obs[f'bang_b{b}_w1'],dict(qps=perf,mean_ms=mean_ms))
        if '--draft' not in sys.argv:
            for m in sorted(answers):
                selected=opt['best',m];label=selected['label']
                master=R/selected['run']/'raw'/(label+'.json')
                exact=[p for p in R.glob('*/raw/'+label+'.full.json') if digest(p)==digest(master)]
                assert exact,(label,'missing full reference match')
                print('winner equals detailed output',label,exact[0])
        winner=opt['best','spann']
        others=max(opt['best',m]['qps'] for m in answers if m!='spann')
        delta=winner['any_pct']-opt['b4w1','spann']['any_pct']
        print('H066',winner['qps']>others,'H067',abs(delta)<=10,'delta percentage points',delta)
        print('PASS scoped to frozen trace audit and simulation metrics')
if __name__=='__main__':main()
