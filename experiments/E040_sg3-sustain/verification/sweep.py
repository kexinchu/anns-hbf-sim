"""Reconstruct E040 application charges and full credits independently of report code."""
import argparse, csv, json
from pathlib import Path
from fractions import Fraction
from collections import Counter
import numpy as np
from baseline import BASE, HERE, ROOT, N, LIMIT, TICKS, rows, digest, bound

RUN=HERE.parent/'results'
MODELS={
    'pair':(2,1000,4096,1000),'half':(4,1000,4096,1000),
    'base':(8,1000,4096,1000),'bank':(1,1000,4096,1000),
    'port15':(8,1500,4096,1000),'port20':(8,2000,4096,1000),
    'sink25':(8,1000,4916,1000),'loss110':(8,1000,4096,1100)
}


def load(path):
    return json.loads(path.read_text())


def verify_run(folder):
    m=load(folder/'run.json')
    assert m['run_id']==folder.name and m['experiment_id']=='E040'
    assert m['status']=='completed' and m['exit_code']==0
    assert m['created_at']<=m['started_at']<=m['finished_at']
    files={str(p.relative_to(ROOT)) for p in (folder/'raw').rglob('*') if p.is_file()}
    assert files==set(m['raw_sha256'])
    for p in files:
        assert digest(ROOT/p)==m['raw_sha256'][p],p
    return m


def complete_trace(folder, stats, groups, fees, issue, sink):
    x=folder/'ack.u32'
    ack=np.memmap(x,'<u4','r')
    assert len(ack)==N and int(ack.max())<N
    rank=np.full(N,-1,dtype=np.int32)
    for start in range(0,N,1<<18):
        a=ack[start:start+(1<<18)]
        idx=np.arange(start,start+len(a),dtype=np.int32)
        assert np.all(a<idx+20_000)
        rank[a]=idx
    assert int(rank.min())==0
    off=0
    boundaries=[]
    seq=0
    t=0
    prev=0
    with (folder/'bells.csv').open() as f:
        log=csv.DictReader(f)
        for i,(g,bill) in enumerate(zip(groups,fees,strict=True)):
            n=g['pages']
            if i>=2:assert int(rank[off:off+n].min())>boundaries[i-2]
            boundaries.append(int(rank[off:off+n].max()))
            release=0 if i<2 else groups[i-2]['end']
            t=max(t,release,g['publish'])+bill['publish_ticks']
            for j in range(0,n,256):
                epoch,first,cnt,vis,consume=map(int,next(log).values())
                assert (epoch,first,cnt)==(i+1,off+j,min(256,n-j))
                assert t<=vis<=consume<=g['last'] and prev<=consume
                assert vis==t
                if not j:assert consume==g['first']
                prev=consume+cnt*3*issue
                seq+=1
            off+=n
        assert next(log,None) is None
    assert seq==45163==stats['bells'] and off==N
    ordered=sorted(zip(boundaries,(g['ready'] for g in groups)))
    for (ai,at),(bi,bt) in zip([(0,0)]+ordered,ordered):
        assert bt-at >= (bi-ai)*sink
    return dict(bells=seq,acks=N,ack_sha256=digest(x),last_ack_ticks=max(t for _,t in ordered))


def ledger(folder,rep,fees,spec,*,migrate=False):
    k,p,sink,loss=spec
    stats=load(folder/'stats.json')
    assert (stats['rep'],stats['tr_us'],int(stats['strict']),stats['prefix'])==(rep,2,int(k==1),0)
    assert stats['drained'] and stats['delivered']==stats['cq_retired']==stats['pages']==N
    assert stats['senses']+stats['cache_hits']==N
    assert stats['peak_arb']<=256*k and 0<stats['peak_accepted']<=stats['peak_port']<=128
    assert stats['rx_ticks']==sink*N and stats['peak_slots']==2 and 0<stats['peak_qd']<=20_000
    if not migrate:
        assert (stats['parallel'],stats['issue_ps'],stats['sink_ticks'],stats['loss_permille'])==spec
        assert stats['link_busy_ps']==21334*N and stats['core_busy_ps']==32_000*stats['senses']
        assert stats['cache_hits']==0
    ticks=stats['wall_ticks']
    for name,dt in [('issue',p*3),('ack',sink)]:
        for us in (1,10):
            col=f'{name}_{us}us'
            if migrate and col not in stats:continue
            assert (N+((ticks+us*3_000_000-1)//(us*3_000_000))-1)//((ticks+us*3_000_000-1)//(us*3_000_000))<=stats[col]<=(us*3_000_000+dt-1)//dt
    groups=sorted(rows(folder/'groups.csv'),key=lambda x:(x['batch'],x['group']))
    assert len(groups)==len(fees)==32
    stream=[]
    delays=[]
    parts=Counter()
    peak=0
    for i,(g,f) in enumerate(zip(groups,fees,strict=True)):
        b,j=divmod(i,2)
        assert (g['batch'],g['group'],g['pages'])==(b,j,f['pages'])
        assert g['admit']==(groups[i-j-3]['end'] if b>=2 else 0)
        assert g['admit']<=g['front']<=g['publish']<=g['first']<=g['last']<g['ready']
        assert g['ready']<=g['start']<=g['core']<g['done']<=g['end']<=ticks
        assert g['slots']==sum(h['first']<g['end']<=h['end'] for h in groups)
        peak=max(g['slots'],peak)
        assert g['last']-g['first']>=3*p*(g['pages']-1)
        assert g['ready']-g['first']>=sink*g['pages']
        assert not i or g['first']>=groups[i-1]['last']+3*p
        assert i<2 or g['first']>=groups[i-2]['end']+f['publish_ticks']
        if not j:
            assert g['publish']-g['front']==f['front_ticks']
            stream.append((g['front'],g['publish'],0))
        else:
            assert g['front']==groups[i-1]['front'] and g['publish']==groups[i-1]['publish']
            assert g['start']>=groups[i-1]['end']
            assert f['front_ticks']==0
            delays.append(g['end']-g['admit'])
        assert g['core']-g['start']==f['pre_ticks']
        assert g['end']-g['done']==f['post_ticks']
        penalty=Fraction(f['busy_ticks']-f['free_ticks'],f['busy_ticks'])*Fraction(loss*4096,1000*sink)
        assert 0<=penalty<1 and 0<=g['overlap']<=g['done']-g['core']
        extra=int(g['overlap']*penalty+Fraction(1,2))
        assert g['done']-g['core']==extra+f['free_ticks'],(i,extra,g)
        parts.update(front=f['front_ticks'],cq=f['pre_ticks'],score=f['free_ticks'],contention=extra,
                     answer=f['post_ticks'],wait=g['wait'])
        stream.append((g['start'],g['end'],g['wait']))
    assert sum(g['overlap'] for g in groups)<=sink*N
    now=0
    for a,z,idle in sorted(stream):
        assert idle>=0 and a==now+idle
        now=z
    assert peak==2 and now==sum(parts.values())==ticks==groups[-1]['end']
    assert bound(fees,p*3)<=ticks
    wire=complete_trace(folder,stats,groups,fees,p,sink)
    return dict(case=folder.name,ticks=ticks,qps=1024*TICKS/ticks,
                meets_qps=ticks<=LIMIT,mean_ms=sum(delays)/16/3e9,max_ms=max(delays)/3e9,
                slack_us=(LIMIT-ticks)/3e6,parts=dict(parts),wire=wire)


def main(folder):
    m=verify_run(folder)
    assert m['environment']['lock']=='/tmp/anns-hbf-e031-cpu.lock'
    assert m['dataset']['sha256']==digest(BASE/'run.json')
    raw=folder/'raw'
    for name,sha in m['source_versions']['sha256'].items():
        f=Path(name)
        target=(raw/f.name if f.name=='anns_sg3_replay' else raw/'source'/f.name)
        assert digest(target)==sha,name
    inp=load(raw/'inputs.json')
    assert inp['specs']=={k:list(v) for k,v in MODELS.items()}
    previous=load(BASE/'run.json')
    for p,h in inp['inputs'].items():
        assert previous['raw_sha256'][p]==h==digest(ROOT/p)
    cases=[]
    detail=load(HERE/'baseline-001.json')
    for rep in (0,1):
        fees=rows(BASE/'raw/input/fees.csv')[32*rep:32*(rep+1)]
        for mode,spec in MODELS.items():
            cur=raw/f'{mode}-r{rep}'
            receipt=load(cur/'receipt.json')
            assert receipt['returncode']==0 and not receipt['stderr']
            assert receipt['command']==list(map(str,[raw/'anns_sg3_replay','--limits',*spec,'--gpu-sq',BASE/'raw/input',rep,2,int(spec[0]==1),cur]))
            r=ledger(cur,rep,fees,spec)
            assert r['qps']<=detail['cases'][rep]['width'][str(spec[0])]['cold_qps_cap']
            if mode=='base':
                old=BASE/f'raw/plane-2-r{rep}'
                for name in ['groups.csv','bells.csv','ack.u32']:
                    assert digest(old/name)==digest(cur/name)
                assert load(old/'stats.json').items()<=load(cur/'stats.json').items()
            cases.append(r)
    print(json.dumps(dict(manifest=digest(folder/'run.json'),cases=cases),indent=2))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('run')
    if not __debug__:raise SystemExit(1)
    main(RUN/cli.parse_args().run)
