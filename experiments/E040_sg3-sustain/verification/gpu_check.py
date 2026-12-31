"""Recompute the paired price deltas and cross-check E039 source material."""
from statistics import median
from pathlib import Path
import argparse, csv, json
import numpy as np
from sweep import load, verify_run, RUN
from baseline import BASE,HERE,ROOT,rows,digest,N


def check(folder):
    m=verify_run(folder)
    raw=folder/'raw'
    assert not m['environment']['processes']
    assert m['environment']['lock']=='build/laion-ivf/scale/data/30m.gpu.lock'
    assert m['dataset']['run_sha256']==digest(BASE/'run.json')
    for name,h in m['source_versions']['sha256'].items():
        assert digest(raw/'source'/name)==h
    stats=load(raw/'stats.json')
    assert stats['peak_bytes']<=7*2**30 and stats['fault_test']==[2078,0,1]
    expected={'bad_sq':1,'duplicate':16,'out_of_window':4,'bad_status':8,'bad_epoch':8}
    assert set(stats['queue_faults'])==set(expected)
    for k,v in expected.items():
        q=stats['queue_faults'][k]
        assert q['error']==v and q['door']==([0,0] if k=='bad_sq' else [1,2])
        assert q['refs_by_group']==([1,0] if k=='bad_sq' else [0,1])
    with (raw/'trials.csv').open() as fd:
        trials=[{k:(float(v) if k=='elapsed_ns' else int(v)) for k,v in row.items()} for row in csv.DictReader(fd)]
    timing=rows(raw/'timing.csv')
    fees=rows(raw/'cost.csv')
    triggers=rows(raw/'triggers.csv')
    alpha=load(HERE/'baseline-001.json')
    summary=[]
    assert len(trials)==60 and len(timing)==60*32 and len(fees)==64 and len(triggers)==20
    for rep in (0,1):
        sq=np.memmap(BASE/f'raw/input/commands{rep}.bin','<u4','r').reshape(N,4)
        ack=np.memmap(BASE/f'raw/plane-2-r{rep}/ack.u32','<u4','r')
        original=stats['inputs'][rep]
        for p,h in original['sha256'].items():assert digest(ROOT/p)==h
        a=alpha['cases'][rep]
        assert a['ack']==digest(BASE/f'raw/plane-2-r{rep}/ack.u32')
        assert a['sq']==digest(BASE/f'raw/input/commands{rep}.bin')
        ops=[[j['epoch'],j['logical_key'],2040*256+j['logical_key']%256,2] for j in a['alarms']]
        assert stats['proofs'][rep]['op_list']==ops
        assert [list(t.values())[1:] for t in triggers if t['rep']==rep]==[p[:3] for p in ops]
        cuts=[0];starts=[0];offs=[0]
        rank=np.empty(N,'<i4');rank[ack]=np.arange(N,dtype='<i4')
        changed=0
        for i,r in enumerate(rows(BASE/f'raw/plane-2-r{rep}/groups.csv')):
            first,stop=starts[-1],starts[-1]+r['pages']
            starts.append(stop);cuts.append(int(rank[first:stop].max())+1)
            offs.append(offs[-1]+(r['pages']+255)//256)
            cmd=sq[first:stop]
            pages=cmd[:,0]//64*16+(cmd[:,2]&15)
            group=pages//524288*256+pages%256
            updated=[k//2048*256+k%256 for e,k,t,v in ops if i//2>(e-1)//2]
            if updated:changed+=int(np.isin(group,updated).sum())
        assert changed==stats['proofs'][rep]['relocated']==15713
        assert original['starts']==starts and original['cuts']==cuts and original['offsets']==offs
        cases=[(0,0,0),(0,1,0),(1,0,0),(1,1,0),(0,1,1)]
        lookup={}
        rate={}
        for condition in cases:
            def select(t):return rep==t['rep'] and tuple(t[k] for k in ('host','dynamic','payload'))==condition
            totals=sorted(filter(select,trials),key=lambda t:t['trial'])
            assert [r['trial'] for r in totals]==list(range(-1,5))
            for t in totals:
                assert not t['errors'] and not t['refs_left']
                assert t['relocated']==changed*condition[1] and t['triggered']==len(ops)*condition[1]
                xs=[q for q in timing if select(q) and q['trial']==t['trial']]
                assert len(xs)==32 and t['wall_ns']>=t['elapsed_ns']>0
                for test in ('sq','cq'):
                    assert t[test+'_ns']==sum(q[test+'_ns'] for q in xs)
                for j,q in enumerate(xs):
                    assert q['epoch']==j+1 and q['sq_pages']==starts[j+1]-starts[j]
                    assert q['cq_pages']==cuts[j+1]-cuts[j]
                    for ty in ('sq','cq'):
                        assert q[ty+'_ns']==q[ty+'_end_ns']-q[ty+'_begin_ns']>0
                    assert q['sq_end_ns']<=q['cq_begin_ns']
                    if not condition[0] and not condition[2]:
                        lookup[condition[1],t['trial'],j]=q
                assert t['elapsed_ns']+2048>=t['sq_ns']+t['cq_ns']
            rate[''.join(map(str,condition))]={k:round(N*1000/median(t[k] for t in totals[1:]),6)
                                           for k in ('sq_ns','cq_ns','elapsed_ns','wall_ns')}
        price={}
        for field,stage in [('sq_ns','publish'),('cq_ns','cq')]:
            vals=[]
            for i,f in enumerate(fees[32*rep:32*(rep+1)]):
                assert f['rep']==rep and f['epoch']==i+1
                delta=sorted(lookup[1,t,i][field]-lookup[0,t,i][field] for t in range(5))[2]
                assert delta==f[stage+'_signed_ns'] and max(0,delta)==f[stage+'_extra_ns']
                vals.append(delta)
            price[stage]=dict(signed_ns=sum(vals),charged_ns=sum(max(0,t) for t in vals),
                             truncated=sum(t<0 for t in vals))
        summary.append(dict(rep=rep,Mpages_s=rate,prices=price,triggers=len(ops),relocated=changed,
                            max_mixed_acks=max(a-b for a,b in zip(cuts,starts,strict=True))))
    print(json.dumps(dict(manifest=digest(folder/'run.json'),cases=summary,peak_bytes=stats['peak_bytes']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run')
    if not __debug__:raise SystemExit(1)
    check(RUN/p.parse_args().run)
