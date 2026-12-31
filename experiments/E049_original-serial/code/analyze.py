"""Reprice serial clocks with E047's query weights and byte definitions."""
from record import E as A, ROOT, rel, sha
from pathlib import Path
import csv,json,sys,numpy as np
D=ROOT/'experiments/E047_h200-comparison'
sys.path.insert(0,str(D/'code'))
from analyze47 import analyze,save
rid=sys.argv[1] if len(sys.argv)>1 else 'serial-001'
raw=A/'results'/rid/'raw'
manifest=json.loads((raw/'manifest.json').read_text())
run=json.loads((raw.parent/'run.json').read_text())
assert run['status']=='completed' and all(sha(ROOT/p)==v for p,v in run['raw_sha256'].items())
shapes={e['label']:e for e in manifest['shapes']}
assert sha(raw/'parent.csv')==manifest['parent_sha']
a=A/'analysis'
grid=[]
for r in csv.DictReader((raw/'parent.csv').open()):
    if r['W']!='1':continue
    label=r['label'];u=shapes[label];src=ROOT/u['source'];B=int(r['B'])
    assert sha(src)==u['header'] and B==u['B']
    h=json.loads(src.read_text())
    r.update(action=u['action'],parent_run=r['run'],native_w1_qps=r['qps'],tail=1024%B)
    if r['method']=='rummy':
        r['vram_GiB']=float(r['vram_GiB'])-1/32
    if u['action']!='vram':
        if u['action']=='replay':r['run']=rid
        d=json.loads(((raw if r['run']==rid else src.parent)/(label+'.json')).read_text())
        assert d['wall']==u['wall'] and float(r['vram_GiB'])<=7
        r.update(analyze(h,1,d))
        r['status']='pass' if r['mean_ms']<=10 else 'latency'
        r['full_mean_ms']=np.diff(d['batches'],axis=1)[:1024//B].mean()/3e9
        r['qps_change_pct']=(r['qps']/float(r['native_w1_qps'])-1)*100
    else:assert float(r['vram_GiB'])>7
    grid.append(r)
assert len(grid)==len(shapes)==73
save(a/'grid.csv',grid)
for name,f in [('best',lambda r:r['status']=='pass'),('full_fit',lambda r:r['status']=='pass' and r['full_mean_ms']<=10),('b64',lambda r:r['B']=='64'),('b4',lambda r:r['B']=='4')]:
    rr=[max((r for r in grid if r['method']==m and f(r)),key=lambda r:r['qps']) for m in sorted({r['method'] for r in grid})]
    rr.sort(key=lambda r:-r['qps'])
    save(a/(name+'.csv'),rr)
    print(name)
    for r in rr:print(r['label'],r['status'],*(round(float(r[k]),4) for k in ('qps','mean_ms','full_mean_ms','p99_ms','useful_GBs','wire_GBs','any_pct','channel_pct','native_w1_qps','qps_change_pct')))
from collections import Counter
print(Counter(r['action'] for r in grid),Counter(r['status'] for r in grid))
# The separate SPANN ladder distinguishes algorithm changes from scheduling changes.
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
ladder=[]
def add(name,r,b,w,s,heads):
    ladder.append(dict(path=name,B=b,W=w,active_slots=s,heads=heads,**{k:r[k] for k in ('recall','qps','mean_ms','pages_q','useful_GBs','wire_GBs','any_pct')}))
for b,w in [(64,1),(160,1),(64,2),(80,2)]:
    r=next(r for r in read(raw/'parent.csv') if r['label']==f'spann_b{b}_w{w}')
    add('E047',r,b,w,'one per batch','35')
G=ROOT/'experiments/E039_gpu-ftl-sg3'
U=ROOT/'experiments/E046_motivation-sg3'
prices={r['policy']:float(r['qps']) for r in read(G/'analysis/pipeline-001/qps.csv')}
for cfg,w,s in [('w1s1',1,1),('w1s2',1,2),('w2s2',2,2)]:
    r=next(r for r in read(U/'analysis/main/all.csv') if r['config']==cfg and r['basis']=='B64')
    assert abs(prices[cfg]-float(r['qps']))<1e-6
    add('E039',r,64,w,s,'93/38')
for rep in (0,1):
    p=D/f'results/anchor-001/raw/r{rep}/stats.json'
    assert sha(p)==json.loads((D/'results/anchor-001/run.json').read_text())['raw_sha256'][rel(p)]
    d=json.loads(p.read_text())
    assert d['gpu_sq'] and d['peak_slots']==2 and d['pages']==11559448 and d['rx_ticks']==d['pages']*4096
    assert d['link_busy_ps']==d['pages']*21334 and d['cache_hits']==0
save(a/'spann_paths.csv',ladder)
