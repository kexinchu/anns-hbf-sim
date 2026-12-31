"""Reconstruct both independent ledgers and split actual reception by GPU stage."""
from collections import Counter
from statistics import fmean
from common import *
USE=json.loads((ROOT/'experiments/E038_anns-sg3-replay/input/contract.json').read_text())['useful_bytes_per_pass']
assert USE==45_773_152_256
def ints(path):return [{k:int(v) for k,v in a.items()} for a in rows(path)]
def one(c,cfg,rep):
    p=c/f'r{rep}'
    raw=json.loads((p/'stats.json').read_text());budget=json.loads((p/'budget.json').read_text())
    assert raw['drained'] and raw['cq_retired']==raw['delivered']==raw['pages']==N
    assert raw['rx_ticks']==N*4096 and raw['peak_slots']<=3 and raw['peak_qd']<=20_000
    tr=rows(p/'phase.csv');g=ints(p/'groups.csv')
    f=[a for a in ints(c/'fees.csv') if a['rep']==rep]
    assert len(g)==len(f)==48 and len(tr)==16+48*5
    d=Counter(wall=raw['wall_ticks'],wire=raw['wire_any_ps']*3,wire_sum=raw['link_busy_ps']*3,
              reserve=budget['reservation_ticks'],slow=budget['slow_pages'])
    lat=[];last=issued=acked=0
    for w in tr:
        role=w['phase'];v={a:int(b) for a,b in w.items() if a!='phase'}
        duration=v['end']-v['begin']
        assert v['begin']==last and 0<=v['rx']<=duration and v['issued0']==issued and v['acked0']==acked
        assert v['live0']==issued-acked and v['live1']==v['issued1']-v['acked1']
        assert v['late_acks']<=min(v['live0'],v['acked1']-acked)
        if role=='front':
            if v['batch']:d['eligible_front']+=duration
            else:assert v['rx']==0
        d[role]+=duration;d['rx_'+role]+=v['rx'];d['late_'+role]+=v['late_acks']
        d['pages_'+role]+=v['issued1']-issued
        last=v['end'];issued=v['issued1'];acked=v['acked1']
    assert last==d['wall'] and issued==acked==N
    assert sum(d['rx_'+a] for a in ('front','pre','fee','post','score','wait'))==N*4096
    extra=[q['fee_ticks'] for q in ints(c/'extra.csv') if q['rep']==rep] if cfg.get('paired') else [cfg['fee_ticks']]*len(g)
    for a,q,tax in zip(g,f,extra,strict=True):
        assert (a['batch'],a['group'],a['pages'])==(q['batch'],q['group'],q['pages'])
        assert a['core']-a['start']==q['pre_ticks']+tax and a['end']-a['done']==q['post_ticks']
        loss=a['done']-a['core']-q['free_ticks']
        assert abs(loss-(1-q['free_ticks']/q['busy_ticks'])*a['overlap'])<=1
        d['base']+=q['free_ticks'];d['loss']+=loss
        if a['group']==2:lat.append((a['end']-a['admit'])/TICKS/1000)
    assert len(lat)==16 and d['score']==d['base']+d['loss']
    assert d['rx_score']==sum(a['overlap'] for a in g) and d['wait']==sum(a['wait'] for a in g)
    assert d['fee']==sum(extra)
    assert d['wall']==sum(d[k] for k in ('loss','base','front','wait','pre','post','fee'))
    return d,lat,raw
def report(c,cfg,obs,r):
    n=len(obs)*16
    d=Counter()
    for q,_,_ in obs:d.update(q)
    lat=[v for _,vs,_ in obs for v in vs]
    qps=3e12*len(obs)*1024/d['wall']
    data=dict(run=c.parent.parent.name,name=c.name,rep=r,mode=cfg['mode'],fee_per_group_us=d['fee']/n/TICKS/3,
              threshold_pct=cfg['watermark'],interval_ns=fmean(cfg['periods'])/3000 if r=='pooled' else cfg['periods'][r]/3000,
              qps=qps,useful_GBs=qps*USE/1024/1e9,wire_GBs=qps*N*4096/1024/1e9,mean_ms=fmean(lat),p99_ms=max(lat),
              any_pct=100*d['wire']/d['wall'],channel_pct=100*d['wire_sum']/16/d['wall'],
              active_GBs=N*4096*len(obs)*3000/d['wire'],slow_pct=100*d['slow']/N/len(obs),
              reserved_ns=d['reserve']/3000/N/len(obs),peak_qd=max(x[2]['peak_qd'] for x in obs),
              peak_slots=max(x[2]['peak_slots'] for x in obs),cycle_us=d['wall']/n/TICKS)
    for tag in ('front','eligible_front','pre','post','wait','base','score','loss','fee'):
        data[tag+'_us']=d[tag]/n/TICKS
    for tag in ('front','pre','post','score','wait','fee'):
        data['rx_'+tag+'_us']=d['rx_'+tag]/n/TICKS
        data['late_'+tag+'_pages']=d['late_'+tag]/n
        data['issue_'+tag+'_pages']=d['pages_'+tag]/n
    data['rx_other_us']=(d['rx_pre']+d['rx_post']+d['rx_fee'])/n/TICKS
    data['route_GBs']=3000*d['rx_front']/d['eligible_front']
    return data
def main():
    runs=[];passes=[];table=[];check=[]
    for run in sorted((E/'results').glob('*/run.json')):
        metadata=json.loads(run.read_text())
        runs.append(dict(run=run.parent.name,status=metadata['status'],command=metadata['command']))
        if metadata['status']!='completed':continue
        for f in sorted((run.parent/'raw').glob('*/config.json')):
            c=f.parent;cfg=json.loads(f.read_text())
            o=[one(c,cfg,r) for r in (0,1)]
            if cfg['backend']=='detailed':
                check.append(c);continue
            passes.extend(report(c,cfg,[o[i]],i) for i in (0,1))
            table.append(report(c,cfg,o,'pooled'))
    cases={t['name']:t for t in table};base=cases['base'];null=cases['basex2']
    assert len(cases)==len(table) and abs(base['qps']-43204.581)<0.001 and abs(base['loss_us']-417.739)<0.001
    for t in table:
        t.update(vs_base_pct=100*(t['qps']/base['qps']-1),vs_equal_fee_pct=100*(t['qps']/null['qps']-1) if t['fee_per_group_us']==2 else '',
                 saved_loss_us=base['loss_us']-t['loss_us'],additional_wait_us=t['wait_us']-base['wait_us'],
                 net_saved_us=base['cycle_us']-t['cycle_us'])
        assert abs(t['net_saved_us']-t['saved_loss_us']+t['additional_wait_us']+t['fee_us'])<1e-7
        for k in ('front','score','wait','other'):t['delta_rx_'+k+'_us']=t['rx_'+k+'_us']-base['rx_'+k+'_us']
        assert abs(sum(t['delta_rx_'+k+'_us'] for k in ('front','score','wait','other')))<1e-7
        t['passes_threshold']=int(t['mean_ms']<=10 and t['qps']>base['qps'] and t['loss_us']<base['loss_us'])
        print(t['name'],*[round(t[k],4) for k in ['qps','loss_us','wait_us','net_saved_us','mean_ms','p99_ms','useful_GBs','any_pct','route_GBs']])
    parity=[]
    for c in check:
        for r in (0,1):
            def outputs(run):
                p=E/'results'/run/'raw'/c.name/f'r{r}/receipt.json'
                return {Path(k).name:v for k,v in json.loads(p.read_text())['outputs'].items()}
            a=outputs(c.parent.parent.name);b=outputs(cases[c.name]['run'])
            assert set(a)==set(b)
            for file,h in a.items():
                diff=''
                if h!=b[file]:
                    import numpy as np
                    assert (c.name,r,file)==('guard2400w75xpaired',0,'ack.u32')
                    def stream(run):
                        return np.memmap(BIG/run/c.name/'r0'/file,mode='r',dtype='<u4')
                    compact=stream(cases[c.name]['run']);full=stream(c.parent.parent.name)
                    assert len(compact)==len(full)==N
                    assert np.flatnonzero(compact!=full).tolist()==[3577358,3577359]
                    assert compact[3577358:3577360].tolist()==[3577961,3577568]
                    assert full[3577358:3577360].tolist()==[3577568,3577961]
                    diff='swap at ACK[3577358:3577360], same epoch 15'
                parity.append(dict(name=c.name,rep=r,file=file,sha256=h,calendar_sha256=b[file],
                                   byte_identical=int(h==b[file]),difference=diff))
    for key,t in [('main',table),('passes',passes),('runs',runs),('parity',parity)]:
        if t:save(E/f'analysis/{key}.csv',t)
if __name__=='__main__':main()
