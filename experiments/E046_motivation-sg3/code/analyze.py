"""Rebuild interval, transfer and application metrics from the drained SG3 shards."""
from record import *
import score_ledger
import numpy as np
import csv
from collections import defaultdict
R=E/'results'
LABELS={'spann':'SPANN','ivf':'IVF–RaBitQ Top-256','bang':'BANG','fusion':'FusionANNS stopping','rummy':'RUMMY-style'}
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,rows):
    assert rows and not p.exists()
    with p.open('x') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def root(name):
    p=R/name
    meta=json.loads((p/'run.json').read_text());assert meta['status']=='completed',name
    return p/'raw'
def lookup(meta,actual):
    for k in ['sq','cq']:
        n=np.array([r['n'] for r in meta]);cost=np.array([np.median(r[k]) for r in meta])
        assert (np.diff(n)>0).all() and actual.min()>=n.min() and actual.max()<=n.max()
        yield np.interp(actual,n,cost)
def load_clock(name):
    src=root(name)
    idx=json.loads((src/'index.json').read_text())
    sizes={}
    for path,tags in idx['groups'].items():
        with np.load(path) as zz:nums=np.bincount(zz['batch'],minlength=256)
        for tag,n in zip(tags,nums,strict=True):
            assert sizes.setdefault(tag,n)==n
    table={}
    for order in sorted(src.glob('order*.txt')):
        tags=order.read_text().splitlines()
        if not tags:continue
        raw=np.loadtxt(src/order.name.replace('order','time'),dtype=np.int64,ndmin=2)
        assert raw.shape==(sum(sizes[tag] for tag in tags),6)
        total=0
        for tag in tags:
            assert tag not in table
            table[tag]=raw[total:total+sizes[tag]];total+=sizes[tag]
    assert sizes.keys()==table.keys()
    for path,tags in idx['groups'].items():
        yield Path(path),np.concatenate([table[key] for key in tags]),idx['sink']
def compact(d):
    def total(k):return sum(a[k] for a in d)
    tt=total('us'); n=total('queries'); b=total('batches')
    assert all(0<=a['channel_us']<=a['any_us']<=a['us'] and a['receive_us']<=a['us'] for a in d)
    exact=not any(a['estimated'] for a in d)
    return dict(method=d[0]['method'],config=d[0]['config'],basis=d[0]['basis'],passes=len(d),
        recall=sum(a['recall']*a['queries'] for a in d)/n,qps=n*1e6/tt,
        mean_ms=float(np.concatenate([a['lat'] for a in d]).mean()/1000),completion_interval_ms=tt/b/1e3,p99_ms=float(np.percentile(np.concatenate([a['lat'] for a in d]),99)/1e3) if exact else '',
        pages_q=total('pages')/n,rounds_batch=total('rounds')/b,
        unique_Bq=total('useful')/n if total('useful') else '',
        useful_GBs=total('useful')/tt/1e3 if total('useful') else '',wire_GBs=total('pages')*4.096/tt,
        any_pct=100*total('any_us')/tt,channel_pct=100*total('channel_us')/tt,
        receiver_pct=100*total('receive_us')/tt,any_us_batch=total('any_us')/b,
        rx_us_batch=total('receive_us')/b,wall_us=tt,wire_any_us=total('any_us'),channels_sum_us=16*total('channel_us'),
        gpu_FTL_us_batch=total('queue')/b,read_us_batch=total('read')/b,
        exposed_us_batch=total('exposed')/b,app_us_batch=total('app')/b,
        route_us_batch=total('route')/b,score_us_batch=total('score')/b,estimated=int(not exact),
        qps_pass_min=min(a['queries']*1e6/a['us'] for a in d),qps_pass_max=max(a['queries']*1e6/a['us'] for a in d))
def stage(path,rounds,sink,price,*,route=None,actual=None):
    with np.load(path) as z:
        bat=z['batch'];sizes=np.diff(z['cuts']); assert np.array_equal(sizes,rounds[:,0])
        alg=z['base_us']; other=z['overlap_us']; useful=float(z['useful_bytes'].sum())
        method,config=str(z['method']),str(z['config'])
        recall=float(z['recall']);rt=float(z['route_us'].sum()) if 'route_us' in z else 0.
        sc=float(z['score_us'].sum()) if 'score_us' in z else 0.
        est=bool(z['estimated']) if 'estimated' in z else False
    assert 0<=recall<=1 and bat.max()==255 and len(alg)==256
    basis='B4'
    if est and actual and path.stem in actual:
        fingerprint,front,back,work=actual[path.stem]
        assert sha(path)==fingerprint and np.all(front>0) and np.all(back>0)
        if work is None:
            assert method=='spann'
            alg=front+back;rt=front.sum();sc=back.sum()
            if config=='lists=35':basis='B4-split'
        else:
            assert method=='rummy' and len(work)==len(bat) and np.all(work>0)
            starts=np.r_[0,np.bincount(bat).cumsum()]
            alg=front+back+work[starts[1:]-1]
            other=np.roll(work,1);other[starts[:-1]]=0
            if config=='nprobe=320':basis='B4-split'
        est=False
    if 'CUPTI' in config:basis='CUPTI'
    if route:
        with np.load(route) as v:
            assert str(v['trace_sha'])==sha(path) and int(v['n'])==sizes.sum()
            alg=v['base_us'];rt=float(v['route_us'].sum())
        basis='device-plan'
    if sink==4096:basis='B4-fast-rx'
    n,ticks,wire,channels,senses,qd=rounds.T
    assert (n==senses).all() and (qd<=20000).all() and (wire<=channels).all() and (channels<=16*wire).all()
    assert (channels==n*21334).all()
    sq,cq=lookup(price,n)
    read=ticks/3e6
    critical=np.maximum(sq+cq+read,other)
    lat=alg+np.bincount(bat,weights=critical,minlength=256)
    app=alg.sum()+other.sum()
    assert app<=lat.sum()+1.e-6
    return dict(method=method,config=config,basis=basis,queries=1024,batches=256,recall=recall,
        us=lat.sum(),lat=lat,pages=n.sum(),rounds=len(n),useful=useful,any_us=wire.sum()/1e6,
        channel_us=channels.sum()/16e6,receive_us=n.sum()*sink/3e6,queue=(sq+cq).sum(),read=read.sum(),
        exposed=lat.sum()-app,app=app,route=rt,score=sc,estimated=est,src=rel(path))
def b64(name):
    d=[]
    for r in (0,1):
        p=root('wire64-001')/f'r{r}' if name=='w2s2' else root('serial64-001')/f'{name}-r{r}'
        a=json.loads((p/'stats.json').read_text())
        assert a['pages']==a['delivered']==a['cq_retired']==11559448 and a['drained'] and a['gpu_sq']
        gs=readcsv(p/'groups.csv')
        end=[row for row in gs if row['group']=='1']
        lat=np.array([int(i['end'])-int(i['admit']) for i in end])/3e6
        assert len(lat)==16 and int(end[-1]['end'])==a['wall_ticks']
        fee=json.loads((ROOT/'experiments/E038_anns-sg3-replay/input/contract.json').read_text())['useful_bytes_per_pass']
        d.append(dict(method='spann',config=name,basis='B64',queries=1024,batches=16,recall=9742/10240,
            us=a['wall_ticks']/3e6,lat=lat,pages=a['pages'],rounds=32,useful=fee,any_us=a['wire_any_ps']/1e6,
            channel_us=a['link_busy_ps']/16e6,receive_us=a['rx_ticks']/3e6,queue=0,read=0,app=0,
            route=0,score=0,exposed=sum(int(y['wait']) for y in gs)/3e6,estimated=False,src=rel(p)))
    return d
def map_config(row):
    return next(k for k,v in LABELS.items() if v==row['method']), (row['variant']+',' if row['variant'] else '')+row['setting']
def blank(row):
    if row['basis']=='B64':
        for k in ['rounds_batch','gpu_FTL_us_batch','read_us_batch','app_us_batch','route_us_batch','score_us_batch']:row[k]=''
    elif row['method']!='spann' or row['estimated']:
        for k in ['route_us_batch','score_us_batch']:row[k]=''
    return row
def report(dest,clocks,route_files=(),estimated=(),include64=True,actual_runs=(None,None)):
    actual=score_ledger.load(root,*actual_runs)
    dest.mkdir(parents=True,exist_ok=False)
    price=json.loads((root('price-002')/'prices.json').read_text())
    old={map_config(r):r for r in readcsv(E/'configs/screenshot.csv')};assert len(old)==84
    all_data=[]; use={}
    for route in route_files:
        for f in root(route).rglob('spann_*.npz'):
            if 'source' not in f.parts:
                with np.load(f) as z:
                    if 'trace_sha' in z:use[str(z['trace_sha'])]=f
    for clock in clocks:
        for path,rounds,sink in load_clock(clock):
            a=stage(path,rounds,sink,price,actual=actual)
            if any(n in str(path) for n in estimated):a['estimated']=True
            all_data.append(a)
            if a['basis']=='B4' and a['method']=='spann' and sha(path) in use:
                all_data.append(stage(path,rounds,sink,price,route=use[sha(path)]))
    if include64:
        for name in ('w1s1','w1s2','w2s2'):all_data+=b64(name)
    passes=[];ds=defaultdict(list)
    for a in all_data:
        row=blank(compact([a]));row['source']=a['src'];passes.append(row)
        ds[a['basis'],a['method'],a['config'],a['estimated']].append(a)
    save(dest/'passes.csv',passes)
    summary=[blank(compact(d)) for k,d in sorted(ds.items())]
    save(dest/'all.csv',summary)
    rows=[];matched=set()
    for a in sorted(summary,key=lambda r:(r['method'],r['estimated'],r['recall'])):
        if a['basis']!='B4':continue
        key=a['method'],a['config']
        assert key in old,key
        if key in matched: continue
        matched.add(key);o=old[key]
        rows.append(dict(**a,old_recall=o['recall_at_10'],old_qps=o['qps'],old_repeats=o['repeats'],segmented_gpu=int(key in [('spann',f'lists={p}') for p in (15,19,20,27,68)]+[('rummy',f'nprobe={p}') for p in (200,260,300,365)] and not a['estimated'])))
    save(dest/'curve.csv',rows)
    selected=[]
    for t in [.90,.92,.94,.95,.96,.97]:
        for method in LABELS:
            eligible=[x for x in rows if not x['estimated'] and x['method']==method and x['recall']>=t]
            if not eligible:continue
            selected.append(dict(target=t,**max(eligible,key=lambda x:x['qps'])))
    save(dest/'targets.csv',selected)
    for x in summary:
        if x['basis']=='B64' or x['config'] in ['lists=35','PQ128,L=76','PQ128,L=76,CUPTI','nprobe=350','nprobe=320','nprobe=300']:
            print(*(x[k] for k in ('basis','method','config','passes','estimated','recall','qps','useful_GBs','wire_GBs','any_pct','channel_pct')))
    print('covered',len(matched),'missing',sorted(old.keys()-matched))
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('dest',type=Path);cli.add_argument('clock',nargs='+');cli.add_argument('--route',nargs='*',default=[])
    cli.add_argument('--actual',nargs=2,default=[None,None])
    cli.add_argument('--estimate',nargs='*',default=[]);cli.add_argument('--no64',action='store_true')
    args=cli.parse_args();report(args.dest,args.clock,args.route,args.estimate,not args.no64,args.actual)
