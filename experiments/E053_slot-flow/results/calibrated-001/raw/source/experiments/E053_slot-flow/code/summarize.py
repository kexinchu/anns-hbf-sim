"""Build a non-overlapping wall ledger and independent GPU ledger per replay."""
import csv, json, math, sys
from pathlib import Path
from record import E,ROOT,sha,rel
from statistics import fmean
T=3_000_000
Q=1024
USE=int(json.loads((ROOT/'experiments/E038_anns-sg3-replay/input/contract.json').read_text())['useful_bytes_per_pass'])
assert USE==45773152256

def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(path,data):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)

def batch_pass(c,r,detail):
    p=c/f'r{r}'
    raw=json.loads((p/'stats.json').read_text())
    cfg=json.loads((c/'config.json').read_text())
    checks=json.loads((E/'results/gpu-cut-001/raw/checks.json').read_text())
    gpu=checks['gpu'][f"{cfg['cut']}_{r}"]
    receipt=json.loads((p/'receipt.json').read_text())
    assert gpu['sha256']==receipt['inputs'][cfg['external']+f'/commands{r}.bin']
    assert raw['pages']==gpu['pages']==raw['cq_retired']==raw['delivered']==11559448
    assert raw['drained'] and raw['peak_slots']==2 and raw['peak_qd']==20000
    def integer(x):return {k:int(v) for k,v in x.items()}
    g=[integer(x) for x in rows(p/'groups.csv')]
    fees=[integer(x) for x in rows(c/'fees.csv')][r*32:r*32+32]
    assert len(g)==len(fees)==32
    d=dict(wall=raw['wall_ticks'],wire=raw['wire_any_ps']*3,wire_sum=raw['link_busy_ps']*3,
           slot=0,front_gap=0,issue=0,active=0,wait=0,contention=0,base=0,control=0,route=0,priority=0)
    assert g[0]['admit']==0 and g[-1]['end']==d['wall']
    d.update(startup=g[0]['first'],drain=d['wall']-max(x['ready'] for x in g))
    latest=0; lat=[]
    for i,(x,f) in enumerate(zip(g,fees)):
        assert x['batch']==f['batch']==i//2 and x['group']==f['group']==i%2
        assert x['pages']==f['pages'] and x['ready']<=x['start']
        assert x['core']-x['start']==f['pre_ticks'] and x['end']-x['done']==f['post_ticks']
        assert x['publish']-x['front']==fees[i-i%2]['front_ticks']
        if i>=2:assert x['first']>=g[i-2]['end']
        gap=max(0,x['first']-latest) if i else 0
        occupied=g[i-2]['end'] if i>=2 else 0
        slot=max(0,occupied-max(latest,x['publish']))
        front=max(0,x['publish']-latest) if i else 0
        issue=gap-slot-front
        assert min(slot,front,issue)>=0
        d['slot']+=slot;d['front_gap']+=front;d['issue']+=issue
        d['active']+=max(0,x['ready']-max(latest,x['first']))
        latest=max(latest,x['ready'])
        d['wait']+=x['wait'];d['route']+=f['front_ticks']
        d['base']+=f['free_ticks'];d['control']+=f['pre_ticks']+f['post_ticks']
        d['contention']+=x['done']-x['core']-f['free_ticks']
        if i%2:lat.append((x['end']-x['admit'])/T/1000)
        interrupted=bool(not i%2 and i>=4 and x['front']>x['admit'])
        d['priority']+=int(interrupted)
        detail.append(dict(case=cfg['name'],rep=r,batch=i//2,group=i%2,slot_us=slot/T,
                           front_gap_us=front/T,issue_gap_us=issue/T,wait_us=x['wait']/T,
                           contention_us=(x['done']-x['core']-f['free_ticks'])/T,
                           prep_delay_us=(x['front']-x['admit'])/T if i>=4 and not i%2 else 0,
                           delayed_front=interrupted))
    d['within']=d['active']-d['wire']
    assert d['within']>=0 and d['wall']==sum(d[k] for k in ['active','slot','front_gap','issue','startup','drain'])
    assert d['wall']==sum(d[k] for k in ['wait','route','control','base','contention'])
    return d,lat

def line(c,rlist,rep):
    cfg=json.loads((c/'config.json').read_text())
    d={k:sum(item[0][k] for item in rlist) for k in rlist[0][0]}
    lat=[x for item in rlist for x in item[1]]
    n=len(lat)
    qps=Q*len(rlist)*3e12/d['wall']
    data=dict(run=c.parent.parent.name,name=cfg['name'],rep=rep,route=cfg['route'],cut=cfg['cut'],
              tax_us=cfg['tax_us'],qps=qps,mean_ms=fmean(lat),p99_ms=max(lat),useful_GBs=USE/Q*qps/1e9,
              wire_GBs=11559448*4096/Q*qps/1e9,any_pct=100*d['wire']/d['wall'],
              channel_pct=100*d['wire_sum']/16/d['wall'])
    for key in ['slot','front_gap','issue','startup','drain','within','route','base','control','wait','contention']:
        data[key+'_us']=d[key]/T/n
    data.update(cycle_us=d['wall']/T/n,delayed_front=d['priority']/len(rlist))
    return data

def main():
    detail=[];summary=[];passes=[];runs=[]
    for run in sorted((E/'results').glob('*/run.json')):
        meta=json.loads(run.read_text());r=run.parent
        runs.append(dict(run=r.name,status=meta['status'],exit_code=meta['exit_code'],command=meta['command']))
        if meta['status']!='completed':continue
        for path in sorted((r/'raw').glob('*/config.json')):
            c=path.parent
            q=[batch_pass(c,rep,detail) for rep in range(2)]
            passes.extend(line(c,[q[i]],i) for i in (0,1))
            summary.append(line(c,q,'pooled'))
    base={a['name']:a for a in summary}
    assert math.isclose(base['fp32']['qps'],38955.223974425004)
    assert math.isclose(base['gemm']['qps'],39461.78975046862)
    assert math.isclose(base['fp32']['slot_us'],356.417770,abs_tol=1e-5)
    for row in summary:
        row['vs_fp32_pct']=100*(row['qps']/base['fp32']['qps']-1)
        row['vs_gemm_pct']=100*(row['qps']/base['gemm']['qps']-1)
        print(row['name'],*[round(row[k],3) for k in ['qps','mean_ms','p99_ms','useful_GBs','any_pct','slot_us','front_gap_us','wait_us','contention_us','delayed_front']])
    for f,d in [('main',summary),('passes',passes),('gaps',detail),('runs',runs)]:save(E/f'analysis/{f}.csv',d)
if __name__=='__main__':main()
