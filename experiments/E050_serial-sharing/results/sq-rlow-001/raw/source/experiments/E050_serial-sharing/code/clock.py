"""Build replay inputs and sweep independent method/B/W points on one shared clock per point."""
from record import *
import numpy as np,concurrent.futures as cf,time
U=ROOT/'experiments/E046_motivation-sg3'
prices=U/'results/price-002/raw/prices.json'
p=json.loads(prices.read_text());sizes=np.array([x['n'] for x in p])
def price(n,name):
    local=np.array([np.median(z[name]) for z in p])
    # Control-sized kernels retain the small grid floor. Charge measured bytes as well.
    ratio=np.clip((67/14.56128)*24/132*np.minimum((sizes+255)//256,132)/np.minimum((sizes+255)//256,24),1,67/14.56128)
    cost=np.minimum(local,np.maximum(1,local/ratio))
    rem=n%524288
    return n//524288*cost[-1]+(rem!=0)*np.interp(rem,sizes,cost)
import csv
from functools import lru_cache
D=ROOT/'experiments/E047_h200-comparison'
old={r['label'][:-3]:r for r in csv.DictReader((ROOT/'experiments/E049_original-serial/analysis/grid.csv').open())}
exe=D/'results/build-001/raw/replay'
@lru_cache(None)
def logs(f):
    m=json.loads(f.read_text());assert m['status']=='completed';return m['raw_sha256']
def verified(path):
    root=next(p for p in path.parents if (p/'run.json').exists())
    assert sha(path)==logs(root/'run.json')[rel(path)],path
    return path
def prepare(out,f,sqrun):
    f=verified(f)
    with np.load(f) as z:d=dict(z)
    name=f.stem
    b=int(d['B']);m=str(d['method']);lvl=str(d['level'])
    assert name==f'{m}_b{b}_{lvl}' and lvl in ('L0','L1')
    ancestor=old[name[:-3]]
    assert abs(float(d['recall'])-float(ancestor['recall']))<1e-12 and .95<=float(d['recall'])<=.953
    h=dict(name=name,method=m,B=b,level=lvl,recall=float(d['recall']),source=rel(f),source_sha=sha(f),nb=(1023+b)//b,
           shared=int(d['shared_bytes']),private=int(d['private_bytes']),price_sha=sha(prices),status='vram')
    assert min(h['shared'],h['private'])>=0
    invalid=int(d.get('invalid',0))
    if not invalid:
        c=d['cuts'].astype('i8');n=np.diff(c);batch=d['batch']
        assert len(c)==len(batch)+1 and n.min()>0 and c[0]==0
        assert np.array_equal(np.unique(batch),np.arange(h['nb'])) and np.all(np.diff(batch.astype('i8'))>=0)
        peak=int(n.max())
    else:peak=int(d.get('max_pages',0))
    h['sqcq']=32*peak;h['vram']=h['shared']+h['private']+h['sqcq']
    if h['vram']<=7*2**30:
        assert not invalid
        ref=verified(E/'results'/sqrun/'raw'/(name+'.json'))
        rec=json.loads(ref.read_text())
        path=ROOT/rec['path']
        assert rec['source_sha']==h['source_sha'] and path.stat().st_size==4*c[-1] and sha(path)==rec['packed']
        assert rec['cuts']==hashlib.sha256(c.tobytes()).hexdigest()
        sq=price(n,'sq');cq=price(n,'cq')
        assert len(d['useful_bytes'])==h['nb']
        useful=int(d['useful_bytes'].sum())
        assert useful==int(float(ancestor['useful_Bq'])*1024),(name,useful,ancestor['useful_Bq'])
        pre,post,planner=[d[k].astype('f8') for k in ('pre_us','post_us','planner_us')]
        assert all(len(t)==len(n) and (t>=0).all() and np.isfinite(t).all() for t in (pre,post,planner))
        assert planner.sum()<=(pre+post).sum()+1e-5
        fields=[n,batch]
        for x in [pre+sq,np.zeros_like(n),post+cq]:
            ticks=np.rint(x*3e6).astype('i8');fields.extend([ticks,ticks])
        tab=out/(name+'.txt');np.savetxt(tab,np.column_stack(fields),fmt='%d')
        h.update(status='ready',sq_input=rel(ref),packed=rec['packed'],sq_file=rel(path),rounds=len(n),
                 npages=int(c[-1]),useful=useful,long_bytes=int(n[np.r_[True,np.diff(batch)!=0]].sum())*4096 if m in ('ivf','fusion') else 0,
                 app_us=float((pre+post).sum()),sq_us=float(sq.sum()),cq_us=float(cq.sum()),planner_us=float(planner.sum()),table_sha=sha(tab))
        if lvl=='L1':
            assert h['npages']==int(float(ancestor['pages_q'])*1024),(name,h['npages'],ancestor['pages_q'])
        else:assert h['npages']>=int(float(ancestor['pages_q'])*1024)
        assert tuple(c[[0,-1]])==(0,h['npages'])
    (out/(name+'.meta.json')).write_text(json.dumps(h,indent=2))
    return h
def main():
    out=Path(sys.argv[1]);sqrun=sys.argv[2]
    verified(exe);verified(prices)
    jobs=[prepare(out,f,sqrun) for rid in sys.argv[3:] for f in sorted((E/'results'/rid/'raw/traces').glob('*_b*.npz'))]
    assert jobs and len(jobs)==len({h['name'] for h in jobs})
    (out/'manifest.json').write_text(json.dumps(dict(exe=rel(exe),executable=sha(exe),jobs=jobs),indent=2))
    def replay(h):
        name=h['name']
        if h['status']=='vram':
            print('vram',name,h['vram'],flush=True);return
        t=time.monotonic()
        payload=subprocess.check_output([exe,out/(name+'.txt'),ROOT/h['sq_file'],'1','fast'])
        (out/(name+'.json')).write_bytes(payload)
        d=json.loads(payload)
        assert d['pages']==d['sense']+d['hits']==h['npages'] and d['nominal']==d['gpu']
        assert 0<=d['wall']-d['gpu']-d['live_time']<=2*h['rounds']
        print(name,d['pages'],round(1024*3e12/d['wall'],3),'QPS',round(time.monotonic()-t,2),'s',flush=True)
    with cf.ThreadPoolExecutor(10) as pool:list(pool.map(replay,sorted(jobs,key=lambda h:-h.get('npages',0))))
if __name__=='__main__':main()
