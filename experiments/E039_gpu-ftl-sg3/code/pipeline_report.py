"""Rebuild the additive QPS path and preserve the different maintenance denominators."""
import csv
import json
import math
from pathlib import Path
import sys
from record import E, ROOT, sha

def data(p):
    with p.open() as f:
        return list(csv.DictReader(f))
def output(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def load(p):return json.loads(p.read_text())
def checkrun(path):
    meta=load(path/'run.json')
    assert meta['status']=='completed' and meta['exit_code']==0
    for name,digest in meta['raw_sha256'].items():
        assert sha(ROOT/name)==digest,name

def replay(raw,w,s):
    fees=data(E/'results/order-clock-001/raw/list_fp32/fees.csv')
    windows=[]
    for rep in range(2):
        r=raw/f'w{w}s{s}-r{rep}'
        stats=load(r/'stats.json')
        receipt=load(r/'receipt.json')
        assert receipt['rc']==0 and receipt['env']==dict(E039_BATCHES=str(w),E039_GROUPS=str(s))
        assert stats['drained'] and stats['peak_slots']==s and stats['delivered']==stats['cq_retired']==11559448
        rows=[{k:int(x) for k,x in row.items()} for row in data(r/'groups.csv')]
        assert len(rows)==32 and sum(a['pages'] for a in rows)==11559448
        span=stats['wall_ticks']
        assert rows[-1]['end']==span
        cost={k:0 for k in ('front','wait','core','contention','pre_post')}
        lats=[]
        for i,a in enumerate(rows):
            f={k:int(x) for k,x in fees[rep*32+i].items()}
            assert (a['batch'],a['group'])==divmod(i,2)
            assert a['admit']==(0 if i//2<w else rows[2*(i//2-w)+1]['end'])
            assert a['admit']<=a['front']<=a['publish']<=a['first']<=a['last']<=a['ready']<=a['start']<=a['core']<=a['done']<=a['end']
            assert a['core']-a['start']==f['pre_ticks'] and a['end']-a['done']==f['post_ticks']
            if s==1 and i:
                assert a['first']>=rows[i-1]['end']+f['publish_ticks'] and a['overlap']==0
            if i%2:lats.append((a['end']-a['admit'])/3e9)
            cost['front']+=f['front_ticks']
            cost['wait']+=a['wait']
            cost['core']+=f['free_ticks']
            cost['contention']+=a['done']-a['core']-f['free_ticks']
            cost['pre_post']+=f['pre_ticks']+f['post_ticks']
        assert sum(cost.values())==span
        windows.append(dict(policy=f'w{w}s{s}',rep=rep,wall_ticks=span,qps=1024*3e12/span,mean_ms=sum(lats)/16,max_ms=max(lats),**{k+'_us':v/(3e6*16) for k,v in cost.items()}))
    return windows

def main():
    run,companion,out=map(Path,sys.argv[1:])
    checkrun(run)
    arms=[replay(run/'raw',w,s) for w,s in [(1,1),(1,2),(2,2)]]
    win=E/'analysis/order-001/windows.csv'
    old=data(win)
    for arm in ('list_fp32','list_half','list_gemm','tile_gemm'):
        rows=[dict(policy=arm,wall_ticks=int(r['wall_ticks']),mean_ms=float(r['mean_ms']),max_ms=float(r['p99_ms'])) for r in old if r['case']==arm]
        if arm=='list_fp32':
            assert [r['wall_ticks'] for r in rows]==[r['wall_ticks'] for r in arms[-1]]
        else:arms.append(rows)
    result=[]
    for arm in arms:
        assert len(arm)==2
        q=2048*3e12/sum(r['wall_ticks'] for r in arm)
        before=result[-1]['qps'] if result else q
        result.append(dict(policy=arm[0]['policy'],qps=q,delta=q-before,delta_pct=100*(q/before-1),
                           mean_ms=sum(r['mean_ms'] for r in arm)/2,max_ms=max(r['max_ms'] for r in arm),cycle_us=64e6/q))
    m=E.parent/'E040_sg3-sustain/analysis/result-002/pooled.json'
    j=load(m)['cases']
    assert math.isclose(j['base']['qps'],result[-1]['qps'],rel_tol=1e-12)
    a=companion/'experiments/E041_sg3-maintenance/analysis/pooled.csv'
    b=companion/'experiments/E042_sg3-die-service/analysis/pooled.csv'
    d=companion/'experiments/E036_locality-service/verification/spill.csv'
    items={(r['run'],r['case']):r for r in data(a)}
    for k in ('base','meta','slice8'):
        assert math.isclose(float(items['parity-001',k]['foreground_qps']),j[k]['qps'],rel_tol=1e-12)
    mrows=[]
    def add(src,name,fg,paid):
        mrows.append(dict(source=src,policy=name,qps=float(fg),drained_qps=float(paid)))
    for k in ['base','meta','batch8','slice8','slice1','auto8']:
        add('E040',k,j[k]['qps'],j[k]['drained_qps'])
    for (rr,k),r in items.items():
        if rr in ('controls-001','slack-001','physical-001','mapping-001','continuous-001'):
            add('2b70/E041/'+rr,k,r['foreground_qps'],r['settled_qps'])
    for r in data(b):add('2b70/E042',r['mode'],r['qps'],r['paid_qps'])
    spills=data(d)
    p=next(r for r in spills if r['p']=='128' and r['selector']=='primary')
    v=next(r for r in spills if r['p']=='93' and r['s']=='38' and r['selector']=='border')
    merged=load(E/'analysis/order-context.json')['batch_sharing'][0]
    assert float(v['p0_pages_q'])*1024==merged['merged']
    out.mkdir(exist_ok=False)
    output(out/'clock.csv',sum(arms[:3],[]))
    output(out/'qps.csv',result)
    output(out/'maintenance.csv',mrows)
    files=[win,m,a,b,d,E/'analysis/order-context.json',run/'run.json',Path(__file__)]
    (out/'sources.json').write_text(json.dumps(dict(files={str(x.resolve()):sha(x) for x in files},single=p,replicated=v,merged=merged),indent=2)+'\n')
    print((out/'qps.csv').read_text())
if __name__=='__main__':main()
