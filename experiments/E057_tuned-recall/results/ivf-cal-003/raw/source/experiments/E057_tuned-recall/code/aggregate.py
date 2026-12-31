"""Select actual configurations, keeping latency and capacity failures. Audit E050/E052 clocks."""
from record import *
from replay import checked
import numpy as np, csv, collections, functools
R=E/'results'
H=ROOT/'experiments/E055_recall-h200'
S=ROOT/'experiments/E050_serial-sharing'
order=['spann','bang','ivf','fusion','rummy','cagra']
refs={'spann':('spann_p35',160),'bang':('bang_pq128_l077',160),'rummy':('rummy_p300',16),
      'ivf':('ivf_p350',120),'fusion':('fusion_p350',96)}
traces={ (r['method'],int(r['B'])):S/'results'/r['run']/'raw'/(r['label']+'.json')
         for r in csv.DictReader((S/'analysis/grid.csv').open()) if r['level']=='L0' }
traces['bang',160]=ROOT/'experiments/E052_bang-b160/results/clock-001/raw/bang_b160_L0.json'
def export(f,rows):
    with f.open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
@functools.lru_cache(None)
def manifest(run):
    info=json.loads((run/'run.json').read_text())
    assert info['status']=='completed' and info['exit_code']==0,run
    return info['raw_sha256']
def load_result(f):
    assert sha(f)==manifest(f.parents[1])[rel(f)]
    return json.loads(f.read_text())
def process(f,controls):
    m=load_result(f)
    source=ROOT/m['input']
    assert m['input_sha']==manifest(source.parents[1])[rel(source)]
    name=source.stem
    B=m['b'];a=m['method'];ts=m['point']
    assert name==f'{ts}_b{B}' and f.name==name+'.meta.json' and a==ts.split('_')[0]
    assert m['w']==1 and (a!='bang' or B==160)
    assert m['hits10']/10240==m['recall']
    assert m['shared']+m['private']+m['sqcq']==m['bytes']
    d=dict(method=a,point=ts,setting=m['config'],batch=B,hits=m['hits10'],recall_at_10_pct=m['recall']*100,
           status=m['status'],qps='',mean_ms='',full_mean_ms='',p99_ms='',peak_gib=m['bytes']/2**30,
           tail=1024%B,batches=(1023+B)//B,rounds='',pages='',wall_us='',app_us='',queue_us='',hbf_us='',
           hbf_any_pct='',qps_app_plus20='',mean_app_plus20_ms='',qps_app_minus20='',mean_app_minus20_ms='',
           source=rel(source),metadata=rel(f),clock='')
    raw=f.with_name(name+'.json')
    if m['status']=='vram':
        assert d['peak_gib']>7 and not raw.exists()
        return d
    v=load_result(raw)
    ticks=v['wall'];wall=ticks/3e6
    assert d['peak_gib']<=7 and v['rx']==4096*m['pages'] and v['sense']+v['hits']==m['pages']
    mat=np.asarray(v['batches'],dtype='i8')
    weights=np.minimum(B,1024-B*np.arange(len(mat)))
    durations=mat[:,1]-mat[:,0]
    assert durations.sum()==ticks and len(mat)==d['batches'] and weights.sum()==1024
    lat=np.repeat(durations,weights)/3e9
    assert (lat.mean()<=10)==(m['status']=='pass') and abs(lat.mean()-m['mean_ms'])<1.e-9
    assert abs(m['qps']-1024e6/wall)<1.e-7 and abs(m['app_us']+m['sq_us']+m['cq_us']-v['gpu']/3e6)<.025
    d.update(qps=m['qps'],mean_ms=m['mean_ms'],full_mean_ms=m['full_mean_ms'],p99_ms=np.quantile(lat,.99,method='higher'),
             rounds=m['rounds'],pages=m['pages'],wall_us=wall,app_us=m['app_us'],queue_us=m['sq_us']+m['cq_us'],
             hbf_us=m['device_us'],hbf_any_pct=300*v['wire_any_ps']/ticks,clock=rel(raw))
    with np.load(source) as z:
        bill=np.bincount(z['batch'],weights=z['pre_us']+z['post_us'])
        assert len(bill)==len(weights) and abs(bill.sum()-m['app_us'])<1.e-6
    for suffix,factor in [('plus20',.2),('minus20',-.2)]:
        new=durations/3e6+factor*bill
        d['qps_app_'+suffix]=1024e6/new.sum()
        d['mean_app_'+suffix+'_ms']=np.average(new,weights=weights)/1000
    if a in refs and ts==refs[a][0]:
        ref=checked(traces[a,B])
        base=json.loads(checked(ref.with_suffix('.meta.json')).read_text())
        assert sha(raw)==sha(ref) and m['table_sha']==base['table_sha'] and m['packed_sha']==base['packed']
        assert m['bytes']==base['vram'] and m['recall']==base['recall']
        controls.append(dict(method=a,point=ts,batch=B,reference=int(B==refs[a][1]),recall_at_10_pct=d['recall_at_10_pct'],
                            qps=d['qps'],mean_ms=d['mean_ms'],useful_GBs=base['useful']/(wall*1000),hbf_any_pct=d['hbf_any_pct'],
                            clock=rel(raw),previous=rel(ref),same_sha256=sha(raw),table_sha256=m['table_sha'],page_sha256=m['packed_sha']))
    return d
def select(items,field='qps'):
    return max(items,key=lambda r:(r[field],-r['batch'],r['hits'],r['point']))
def main(out):
    hist={r['point']:int(r['hits']) for r in csv.DictReader((H/'analysis/points.csv').open())}
    jobs=[d for d in sorted(R.glob('clock-*')) if json.loads((d/'run.json').read_text())['status']=='completed']
    controls=[]
    rows=[process(f,controls) for run in jobs for f in sorted((run/'raw').glob('*.meta.json'))]
    assert len(rows)==len(set((x['point'],x['batch']) for x in rows))==960,len(rows)
    rows.sort(key=lambda x:(order.index(x['method']),x['hits'],x['point'],x['batch']))
    assert {r['point'] for r in rows}==set(hist) and all(r['hits']==hist[r['point']] for r in rows)
    clean=[r for r in rows if r['status']=='pass']
    pts=[];front=[];thresholds=[];sensitivity=[]
    for a in order:
        pool=[r for r in clean if r['method']==a]
        allconfigs=sorted(set(r['point'] for r in pool))
        opt=sorted([select([r for r in pool if r['point']==pt]) for pt in allconfigs],key=lambda r:(r['hits'],r['point']))
        pts.extend(opt)
        assert len(set(r['hits'] for r in opt))>=3
        assert max(r['hits'] for r in opt)>=9728
        for x in opt:
            if not any(y['hits']>=x['hits'] and y['qps']>=x['qps'] and (y['hits']>x['hits'] or y['qps']>x['qps']) for y in opt):
                front.append(x)
        for t in (70,75,80,85,90,92,94,95,96,97,98):
            options=[r for r in opt if r['hits']*100>=t*10240]
            if options:thresholds.append(dict(min_recall_pct=t,**select(options)))
        for title,qcol,lcol in [('standard','qps','mean_ms'),('full_batches_also_fit','qps','full_mean_ms'),
                                ('app_plus20','qps_app_plus20','mean_app_plus20_ms'),('app_minus20','qps_app_minus20','mean_app_minus20_ms')]:
            options=[r for r in rows if r['method']==a and r['hits']>=9728 and r['status']!='vram' and r[lcol]<=10
                     and (title!='full_batches_also_fit' or r['status']=='pass')]
            if options:
                x=select(options,qcol)
                sensitivity.append(dict(method=a,scenario=title,point=x['point'],batch=x['batch'],qps=x[qcol],gate_ms=x[lcol]))
        print(a,collections.Counter(r['status'] for r in rows if r['method']==a),len(opt),len([r for r in front if r['method']==a]))
    at95=sorted([x for x in thresholds if x['min_recall_pct']==95],key=lambda x:-x['qps'])
    anchors=sorted([x for x in controls if x['reference']],key=lambda x:-x['qps'])
    assert len(at95)==6 and len(anchors)==5 and len(controls)==34
    for f,t in [('grid',rows),('points',pts),('frontier',front),('thresholds',thresholds),('at95',at95),('controls',controls),('anchors',anchors),('sensitivity',sensitivity)]:
        export(out/(f+'.csv'),t)
    print('queries',1024,'candidates',len(rows),'feasible',len(clean),'points',len(pts),'frontier',len(front),'pages',sum(r['pages'] or 0 for r in rows))
    for x in at95:print(x['point'],x['batch'],x['recall_at_10_pct'],x['qps'],x['mean_ms'])
if __name__=='__main__':main(Path(sys.argv[1]))
