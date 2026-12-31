"""Independent, additive ledgers for GPU work, GPU-HBF overlap and the page flow."""
from common import *
from collections import Counter
from statistics import fmean
USE=json.loads((ROOT/'experiments/E038_anns-sg3-replay/input/contract.json').read_text())['useful_bytes_per_pass']
assert USE==45_773_152_256
def ints(p,skip=()):
    return [{k:(v if k in skip else int(v)) for k,v in x.items()} for x in rows(p)]
def one(c,cfg,rep,ledger):
    k,lead=cfg['slots'],cfg['lead']
    p=c/f'r{rep}';stat=json.loads((p/'stats.json').read_text());proof=rows(p/'proof.csv')[0]
    assert stat['cq_retired']==stat['delivered']==stat['pages']==N and stat['drained']
    assert stat['rx_ticks']==4096*N and stat['peak_qd']<=20_000 and stat['peak_slots']<=lead<=k
    receipt=json.loads((c/f'receipt{rep}.json').read_text())
    assert proof['sq']==receipt['expected_sq']
    plan=ints(pinned(E/'results/cal-gpu-001',f'plan{k}.csv'))
    events=ints(p/'groups.csv');grants=ints(p/'grants.csv',('ack_sha256',))
    fees=[x for x in ints(c/'fees.csv') if x['rep']==rep]
    nom=fees if k==4 else [x for x in ints(pinned(E/'results/cal-price-001','nom.csv')) if x['rep']==rep]
    phases=ints(p/'phase.csv',('phase',));caps=ints(p/'caps.csv')
    n=len(plan);assert n==(48 if k==4 else 713)
    assert len(phases)==len(caps)==16+5*n
    d=Counter(wall=stat['wall_ticks'],wire=stat['wire_any_ps']*3,wire_sum=stat['link_busy_ps']*3,
              groups=n,bells=stat['bells'])
    lt=sent=acked=0
    for a,v in zip(phases,caps,strict=True):
        role=a['phase'];duration=a['end']-a['begin']
        assert a['begin']==lt==v['tick'] and v['seq']==a['seq'] and 0<=a['rx']<=duration
        assert sent==a['issued0'] and acked==a['acked0'] and v['live']==sent-acked==a['live0']
        if role=='front' and a['batch']:d['routable']+=duration
        if role=='pre':
            d['ready_next']+=int(v['ready']>0)
            d['pre_excess']+=int(v['active']>v['cap'])
        if role=='wait':d['waitgroups']+=int(duration>0)
        d[role]+=duration;d['rx_'+role]+=a['rx'];d['late_'+role]+=a['late_acks']
        lt=a['end'];acked=a['acked1'];sent=a['issued1']
    assert lt==d['wall'] and acked==sent==N
    assert sum(d['rx_'+t] for t in ('front','score','wait','pre','post','fee'))==4096*N
    assert d['fee']==3000*n*cfg['fee_ns']
    latest=0;lat=[]
    d['startup']=events[0]['first'];d['drain']=d['wall']-max(x['ready'] for x in events)
    for i,(x,f,g,q,a) in enumerate(zip(events,fees,grants,nom,plan,strict=True)):
        assert all(x[k]==a[k] for k in ('batch','group','pages','epoch','slot','dest','offset'))
        assert all(x[k]==f[k]==q[k] for k in ('batch','group','pages'))
        assert x['epoch']==g['epoch']==i+1 and x['slot']==i%k
        assert 1<=g['active']<=g['cap']<=lead and g['first_ack']>=x['first']
        assert x['ready']==g['last_ack']<=x['start']
        assert x['core']-x['start']==f['pre_ticks']+cfg['fee_ns']*3000
        assert x['end']-x['done']==f['post_ticks']
        assert x['wait']>=0 and x['first']>=x['visible']
        free,busy=f['free_ticks'],f['busy_ticks']
        assert 0<free<=busy and 0<=x['overlap']<=busy+1
        loss=x['done']-x['core']-free
        assert abs(loss-(1-free/busy)*x['overlap'])<=1
        d['loss']+=loss;d['free']+=free;d['norm_loss']+=(1-q['free_ticks']/q['busy_ticks'])*x['overlap']
        d['extra_pre']+=f['pre_ticks']-q['pre_ticks']
        d['extra_score']+=free-q['free_ticks']
        d['publish_cost']+=f['publish_ticks']
        release=events[i-k]['end'] if i>=k else 0
        if cfg['mode']=='fixed':assert g['grant']==(events[i-lead]['end'] if i>=lead else 0)
        assert x['first']>=release
        assert x['visible']==max(x['publish'],g['grant'],events[i-1]['visible'] if i else 0)+f['publish_ticks']
        front=max(0,x['publish']-latest) if i else 0
        physical=max(0,release-max(latest,x['publish']))
        limited=max(0,g['grant']-max(latest,x['publish'],release))
        gap=max(0,x['first']-latest) if i else 0
        issue=gap-front-physical-limited
        assert min(issue,front,physical,limited)>=0
        d['physical']+=physical;d['limit']+=limited;d['front_gap']+=front;d['issue_gap']+=issue
        d['active']+=max(0,x['ready']-max(latest,x['first']));latest=max(latest,x['ready'])
        if i+1==n or x['batch']!=events[i+1]['batch']:lat.append((x['end']-x['admit'])/TICKS/1000)
        ledger.append(dict(name=c.name,rep=rep,batch=x['batch'],group=x['group'],pages=x['pages'],active=g['active'],
                           depth=g['cap'],grant_gap_us=limited/TICKS,slot_gap_us=physical/TICKS,
                           issue_gap_us=issue/TICKS,front_gap_us=front/TICKS,publish_us=f['publish_ticks']/TICKS,
                           wait_us=x['wait']/TICKS,free_us=free/TICKS,overlap_us=x['overlap']/TICKS,loss_us=loss/TICKS))
    assert len(lat)==16 and d['score']==d['free']+d['loss']
    d['within']=d['active']-d['wire']
    assert d['within']>=0 and d['wall']==sum(d[t] for t in ('physical','limit','front_gap','issue_gap','active','startup','drain'))
    assert d['wall']==sum(d[t] for t in ('front','pre','post','wait','fee','score'))
    assert d['rx_score']==sum(x['overlap'] for x in events) and d['wait']==sum(x['wait'] for x in events)
    assert max(x['active'] for x in grants)==stat['peak_slots']
    return d,lat,stat,int(proof['peak_unscored'])
def report(c,cfg,s,rep):
    n=16*len(s);d=Counter()
    for a,_,_,_ in s:d.update(a)
    lat=[v for _,vs,_,_ in s for v in vs]
    qps=1024*len(s)*3e12/d['wall']
    data=dict(run=c.parent.parent.name,rep=rep,**{z:cfg[z] for z in ('name','slots','mode','lead','low','high','price','fee_ns')},
              qps=qps,mean_ms=fmean(lat),p99_ms=max(lat),useful_GBs=qps*USE/1024/1e9,wire_GBs=qps*N*4096/1024/1e9,
              any_pct=100*d['wire']/d['wall'],channel_pct=100*d['wire_sum']/16/d['wall'],
              active_GBs=3000*N*4096*len(s)/d['wire'],route_GBs=d['rx_front']*3000/d['routable'],
              groups=d['groups']/n,bells=d['bells']/n,peak_slots=max(x[2]['peak_slots'] for x in s),
              peak_qd=max(x[2]['peak_qd'] for x in s),peak_published=max(x[3] for x in s),
              ready_next_pct=100*d['ready_next']/d['groups'],shrink_excess_pct=100*d['pre_excess']/d['groups'],
              waits_per_batch=d['waitgroups']/n,cycle_us=d['wall']/TICKS/n)
    data['peak_GiB']=data['peak_slots']*4/cfg['slots']
    for z in ('front','pre','post','fee','wait','score','free','loss','norm_loss','extra_pre','extra_score',
              'publish_cost','rx_front','rx_score','rx_pre','rx_post','rx_fee','rx_wait','physical','limit','front_gap',
              'issue_gap','startup','drain','within','routable'):
        data[z+'_us']=d[z]/TICKS/n
    data['rx_control_us']=sum(data['rx_'+z+'_us'] for z in ('pre','post','fee'))
    data['weighted_penalty']=d['loss']/d['rx_score'] if d['rx_score'] else 0.
    return data
def main():
    runs=[];passes=[];table=[];ledger=[];detail=[]
    for f in sorted((E/'results').glob('*/run.json')):
        m=json.loads(f.read_text());rid=f.parent.name
        runs.append(dict(run=rid,status=m['status'],command=m['command']))
        if m['status']!='completed' or rid.startswith('cal-'):continue
        for p in sorted((f.parent/'raw').glob('*/config.json')):
            c=p.parent;cfg=json.loads(p.read_text())
            if cfg['backend']=='detailed':detail.append(c);continue
            pair=[one(c,cfg,j,ledger) for j in (0,1)]
            table.append(report(c,cfg,pair,'pooled'));passes.extend(report(c,cfg,[pair[j]],j) for j in (0,1))
    if not table:return
    by={a['name']:a for a in table}
    assert len(by)==len(table)
    base=by['base'];assert abs(base['qps']-43204.581)<1e-3 and abs(base['loss_us']-417.739)<1e-3
    for x in table:
        fixed=max((a for a in table if a['price']==x['price'] and a['mode']=='fixed'),key=lambda a:a['qps'],default=base)
        x.update(vs_base_pct=100*(x['qps']/base['qps']-1),fixed=fixed['name'],vs_fixed_pct=100*(x['qps']/fixed['qps']-1),
                 saved_loss_us=base['loss_us']-x['loss_us'],saved_wait_us=base['wait_us']-x['wait_us'],
                 net_saved_us=base['cycle_us']-x['cycle_us'])
        assert abs(x['net_saved_us']-x['saved_loss_us']-x['saved_wait_us']+x['extra_pre_us']+x['extra_score_us']+x['fee_us'])<1e-5
        print(x['name'],*[round(x[k],3) for k in ('qps','mean_ms','p99_ms','useful_GBs','any_pct','rx_score_us','loss_us','wait_us','score_us','peak_GiB')])
    pairs=[]
    for c in detail:
        other=E/'results'/by[c.name]['run']/'raw'/c.name
        for rep in (0,1):
            def hashes(path):
                return {Path(k).name:v for k,v in json.loads((path/f'receipt{rep}.json').read_text())['outputs'].items()}
            a,b=hashes(other),hashes(c)
            assert set(a)==set(b)
            for f,h in a.items():
                pairs.append(dict(name=c.name,rep=rep,file=f,calendar=h,detailed=b[f],equal=int(h==b[f])))
            for f in ('groups.csv','stats.json','phase.csv','caps.csv','bells.csv'):assert a[f]==b[f],(c.name,rep,f)
    for key,records in [('main',table),('passes',passes),('gaps',ledger),('runs',runs),('parity',pairs)]:
        if records:save(E/f'analysis/{key}.csv',records)
if __name__=='__main__':main()
