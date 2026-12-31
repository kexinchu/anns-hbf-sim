"""Conserved GPU and page-flow ledgers, in 1/3 ps ticks until display."""
import math, json
from common import *
from statistics import fmean
USE=json.loads((ROOT/'experiments/E038_anns-sg3-replay/input/contract.json').read_text())['useful_bytes_per_pass']
assert USE==45773152256
def one(c,rep,cfg,gaps):
    def ints(p):return [{k:int(v) for k,v in x.items()} for x in rows(p)]
    g=ints(c/f'r{rep}/groups.csv')
    fee=[a for a in ints(c/'fees.csv') if a['rep']==rep]
    raw=json.loads((c/f'r{rep}/stats.json').read_text())
    assert raw['pages']==raw['delivered']==raw['cq_retired']==N and raw['peak_qd']==20000 and raw['drained']
    assert raw['rx_ticks']==4096*N
    slots=cfg['slots'];lead=cfg['lead'];gate=cfg.get('gate',0)
    assert raw['peak_slots']<=lead<=slots
    d=dict(wall=raw['wall_ticks'],wire=raw['wire_any_ps']*3,wire_sum=raw['link_busy_ps']*3,
           slot=0,lead_gap=0,gate_gap=0,front_gap=0,issue=0,active=0,wait=0,contention=0,base=0,
           control=0,route=0,rx_core=0,ng=len(fee),peak=raw['peak_slots'],bells=raw['bells'])
    assert g[0]['admit']==0 and g[-1]['end']==d['wall']
    d.update(startup=g[0]['first'],drain=d['wall']-max(x['ready'] for x in g))
    latest=0;lat=[];offset=0
    for i,(x,f) in enumerate(zip(g,fee,strict=True)):
        assert all(x[k]==f[k] for k in ('batch','group','pages'))
        b,j=x['batch'],x['group']
        assert x['ready']<=x['start'] and x['first']>=x['visible'] and x['slot']==i%slots
        assert x['dest']==x['slot']*(TOTAL//slots) and x['epoch']==i+1 and x['offset']==offset
        offset+=x['pages']
        assert x['core']-x['start']==f['pre_ticks'] and x['end']-x['done']==f['post_ticks']
        assert x['publish']-x['front']==fee[i-j]['front_ticks']
        occupied=g[i-slots]['end'] if i>=slots else 0
        limited=g[i-lead]['end'] if i>=lead else 0
        gated=g[i-j-1]['end'] if b and gate and j>=gate else 0
        p=x['publish'];prev=g[i-1]['visible'] if i else 0
        assert x['visible']==max(occupied,limited,gated,p,prev)+f['publish_ticks']
        front=max(0,p-latest) if i else 0
        slot=max(0,occupied-max(latest,p))
        lim=max(0,limited-max(latest,p,occupied))
        gate_gap=max(0,gated-max(latest,p,occupied,limited))
        gap=max(0,x['first']-latest) if i else 0
        issue=gap-slot-front-lim-gate_gap
        assert min(slot,front,lim,gate_gap,issue)>=0
        d['slot']+=slot;d['lead_gap']+=lim;d['gate_gap']+=gate_gap;d['front_gap']+=front;d['issue']+=issue
        d['active']+=max(0,x['ready']-max(latest,x['first']))
        latest=max(latest,x['ready'])
        d['wait']+=x['wait'];d['route']+=f['front_ticks']
        d['base']+=f['free_ticks'];d['control']+=f['pre_ticks']+f['post_ticks'];d['rx_core']+=x['overlap']
        loss=x['done']-x['core']-f['free_ticks']
        assert abs(loss-(1-f['free_ticks']/f['busy_ticks'])*x['overlap'])<=1
        d['contention']+=loss
        if i+1==len(g) or g[i+1]['batch']!=b:lat.append((x['end']-x['admit'])/TICKS/1000)
        gaps.append(dict(case=cfg['name'],rep=rep,batch=b,group=j,slot_us=slot/TICKS,
                          front_gap_us=front/TICKS,lead_gap_us=lim/TICKS,gate_gap_us=gate_gap/TICKS,
                          issue_gap_us=issue/TICKS,wait_us=x['wait']/TICKS,contention_us=loss/TICKS))
    assert len(lat)==16 and offset==N
    d['within']=d['active']-d['wire']
    assert d['within']>=0 and d['wall']==sum(d[k] for k in ['active','slot','lead_gap','gate_gap','front_gap','issue','startup','drain'])
    assert d['wall']==sum(d[k] for k in ['wait','route','control','base','contention'])
    return d,lat

def line(c,cfg,rlist,rep):
    d={k:sum(item[0][k] for item in rlist) for k in rlist[0][0]}
    lat=[x for item in rlist for x in item[1]]
    n=len(lat)
    qps=1024*len(rlist)*3e12/d['wall']
    data=dict(run=c.parent.parent.name,name=cfg['name'],rep=rep,slots=cfg['slots'],lead=cfg['lead'],
              gate=cfg.get('gate',0),calibrated=cfg['calibrated'],tax_us=cfg['extra_us'],
              qps=qps,mean_ms=fmean(lat),p99_ms=max(lat),useful_GBs=USE/1024*qps/1e9,
              wire_GBs=N*4096/1024*qps/1e9,any_pct=100*d['wire']/d['wall'],
              channel_pct=100*d['wire_sum']/16/d['wall'],peak_slots=max(a[0]['peak'] for a in rlist),
              groups=d['ng']/n,bells=d['bells']/n)
    for key in ['slot','lead_gap','gate_gap','front_gap','issue','startup','drain','within','route','base','control','wait','contention','rx_core']:
        data[key+'_us']=d[key]/TICKS/n
    data.update(cycle_us=d['wall']/TICKS/n)
    costs=[a for a in rows(c/'deltas.csv') if rep=='pooled' or int(a['rep'])==rep] if (c/'deltas.csv').exists() else []
    for col in ['control_us','gate_us','score_extra_us','control_est_us']:
        data['extra_'+col]=sum(float(a.get(col,0)) for a in costs)/n
    data.update(peak_GiB=data['peak_slots']*(TOTAL//cfg["slots"])*4096/2**30,active_GBs=data['wire_GBs']*100/data['any_pct'])
    return data

def main():
    gaps=[];summary=[];passes=[];runs=[]
    for run in sorted((E/'results').glob('*/run.json')):
        m=json.loads(run.read_text())
        runs.append(dict(run=run.parent.name,status=m['status'],command=m['command']))
        if m['status']!='completed':continue
        for f in sorted((run.parent/'raw').glob('*/config.json')):
            c=f.parent;cfg=json.loads(f.read_text())
            if cfg['backend']!='calendar' or run.parent.name.startswith('parity-'):continue
            sample=[one(c,r,cfg,gaps) for r in (0,1)]
            passes.extend(line(c,cfg,[sample[i]],i) for i in (0,1))
            summary.append(line(c,cfg,sample,'pooled'))
    base={a['name']:a for a in summary};assert len(base)==len(summary)
    assert math.isclose(base['fp32']['qps'],38955.223974425004)
    assert math.isclose(base['fit320']['qps'],43039.876,abs_tol=0.001)
    for row in summary:
        for ref in ('fp32','fit320'):
            row['vs_'+ref+'_pct']=100*(row['qps']/base[ref]['qps']-1)
        print(row['name'],*[round(row[k],3) for k in ['qps','mean_ms','p99_ms','useful_GBs','any_pct','slot_us','lead_gap_us','gate_gap_us','wait_us','contention_us']])
    for f,d in [('main',summary),('passes',passes),('gaps',gaps),('runs',runs)]:save(E/f'analysis/{f}.csv',d)
if __name__=='__main__':main()
