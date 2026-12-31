"""T195. Independent account of SG3 group timing, ownership, SQ/CQ, and bandwidth."""
from collections import Counter, defaultdict
import csv
from statistics import median
from pathlib import Path
from fractions import Fraction
import sys
import numpy as np
from inputs import E, ROOT, E39, E46, STORE, N, G, TPS, USE, load, source, ints, sha, keys_and_pages, references


def receipt(run):
    rec = load(run/"run.json")
    assert rec['run_id'] == run.name and rec['experiment_id'] == 'E053'
    assert rec['status'] == 'completed' and rec['exit_code']==0
    assert rec['source_versions']['git']=='c58dd196480cca6343c08d92487a59fa3953a584'
    for fn,h in rec['raw_sha256'].items():
        assert sha(ROOT/fn)==h, fn
    for fn,h in rec['source_versions']['sha256'].items():
        assert sha(run/'raw/source'/fn)==h, fn
    print(f"{run.name}: {len(rec['raw_sha256'])} raw hashes and {len(rec['source_versions']['sha256'])} archived inputs")
    return rec


def build(raw):
    original=source(E46/'wire64-001/raw/clock.cpp')
    assert (raw/'clock.cpp').read_text()==original.read_text().replace(' && (j || a.count==grain)','')
    spec=load(raw/'build.json')
    assert str(raw/'clock.cpp') in spec['cmd']
    for path, digest in spec['hashes'].items():
        assert sha(path)==digest, path
    if (raw/'fit-inputs.json').exists():
        for path,h in load(raw/'fit-inputs.json').items():
            assert sha(path)==h, path
    if (raw/'admit.cpp').exists():
        old=(raw/'clock.cpp').read_text()
        test='if(ready.empty() && published<std::min(finished+2,nb))'
        assert old.count(test)==1 and (raw/'admit.cpp').read_text()==old.replace(test,test.replace('ready.empty() && ',''))
        new=load(raw/'admit-build.json')
        assert [s.replace('/admit.cpp','/clock.cpp').replace('/admit','/clock') for s in new['cmd']]==spec['cmd']
        for path,h in new['hashes'].items():
            assert sha(path)==h
        controls=load(raw/'unchanged.json')
        assert len(controls)==4
        for orig,h in controls.items():
            assert sha(ROOT/orig)==h
            rows=ints(ROOT/orig)
            assert rows[0]['front']==0 and rows[2]['front']==rows[0]['publish']
            assert all(x['admit']==x['front'] for x in rows[4:])
        return new['cmd'][-1]
    return spec['cmd'][-1]


def verify_prices(case, cfg):
    route = cfg['route']
    old=source(E39/f'order-clock-001/raw/list_{route}/fees.csv')
    assert sha(old)==cfg['source_sha']
    before, final = ints(old), ints(case/'fees.csv')
    fit=(case/'fit.csv').exists()
    assert fit == cfg['name'].startswith('fit')
    after=ints(case/'original-split.csv') if fit else final
    if fit:
        assert len(final)==64
        obs=defaultdict(list)
        with source(E/'results/score-003/raw/scores.csv').open() as fp:
            for v in csv.DictReader(fp):
                obs[tuple(int(v[h]) for h in ('cut','rep','batch','group','busy'))].append(float(v['cuda_ms']))
        with (case/'fit.csv').open() as f:
            ledger=list(csv.DictReader(f))
        assert len(ledger)==32 and len(obs)==512 and all(len(v)==3 for v in obs.values())
        paid=[]
        for i,row in enumerate(ledger):
            rep,b=divmod(i,16)
            assert (int(row['rep']),int(row['batch']),int(row['cut']))==(rep,b,cfg['cut'])
            def times(c,m):
                return np.array([median(obs[c,rep,b,j,m]) for j in range(2)])
            base=times(G,0)
            split=times(cfg['cut'],0)
            ratio=split.sum()/base.sum()
            old_free=sum(v['free_ticks'] for v in before[2*i:2*i+2])
            amount=max(old_free,round(old_free*ratio))
            first=round(amount*split[0]/split.sum())
            new=[first,amount-first]
            for j,x in enumerate(new):
                v=after[2*i+j].copy()
                v['free_ticks']=x
                v['busy_ticks']=max(x,v['busy_ticks'])
                assert final[2*i+j]==v
            paid.append((amount-old_free)/3_000_000)
            expected=[base.sum(),split.sum(),ratio,times(cfg['cut'],1).sum()/times(G,1).sum(),max(1,ratio),paid[-1]]
            assert np.allclose([float(row[h]) for h in ('control_ms','cut_ms','ratio','stress_ratio','mult','delta_us')],expected,rtol=1e-10,atol=1e-10)
        print(case.name,'paid calibration us per batch',sum(paid)/32,'max',max(paid))
    assert len(before)==len(after)==64
    tax=round(cfg['tax_us']*TPS/1e6)
    for k in range(0,len(before),2):
        x,y=before[k:k+2]
        a,b=after[k:k+2]
        assert a['pages']==cfg['cut'] and x['pages']==G
        assert 0 < a['pages'] <= G and 0 < b['pages'] <= G
        assert a['pages']+b['pages']==x['pages']+y['pages']
        for f in ('rep','batch','group','front_ticks','post_ticks'):
            assert (a[f],b[f])==(x[f],y[f])
        for f in ('pre_ticks','free_ticks','busy_ticks','publish_ticks'):
            add=tax if f=='pre_ticks' else 0
            # Nearest even at a tie is invariant under the complementary split
            # only when the original integer is even. Reconstruct the moved part.
            part=round(Fraction(x[f]*(G-a['pages']),G))
            assert a[f]+part==x[f]+add and b[f]==y[f]+part+add,(k,f)
    return final


def commands(inp, rep, fees, batch_pages):
    old=np.memmap(STORE/f'list_fp32/commands{rep}.bin','<u4','r').reshape(-1,4)
    val=np.memmap(inp/f'commands{rep}.bin','<u4','r').reshape(-1,4)
    assert val.shape==old.shape==(N,4)
    offset=0
    for k,f in enumerate(fees):
        n=f['pages']
        b,j=divmod(k,2)
        assert f['rep']==rep and f['batch']==b and f['group']==j
        if j: assert fees[k-1]['pages']+n==batch_pages[b]
        v=val[offset:offset+n]
        assert np.array_equal(v[:,0::2],old[offset:offset+n,0::2])
        assert np.all(v[:,3]==k+1) and np.array_equal(v[:,1],np.arange(n)+j*G)
        offset+=n
    assert offset==N


def verify_acks_and_bells(path, stats, groups, fees):
    ack=np.memmap(path/'ack.u32','<u4','r')
    assert len(ack)==N and ack.max()<N
    assert (np.bincount(ack)==1).all()
    # An ACK ordinal cannot have been issued with fewer than ordinal+1-QD earlier ACKs.
    assert (ack < np.arange(N,dtype=np.uint32)+20_000).all()
    bells=ints(path/'bells.csv')
    assert len(bells)==stats['bells']
    issued=next_bell=visible=prev_issue=0
    for k,(g,fee) in enumerate(zip(groups,fees)):
        visible=max(visible,g['publish'],groups[k-2]['end'] if k>=2 else 0)+fee['publish_ticks']
        for i in range(0,fee['pages'],256):
            row=bells[next_bell]
            size=min(256,fee['pages']-i)
            assert (row['epoch'],row['first_ordinal'],row['count'])==(k+1,issued,size)
            assert row['visible_ticks']==visible<=row['consume_ticks']
            assert prev_issue < row['consume_ticks'] <= g['last']
            if not i: assert row['consume_ticks']==g['first']
            prev_issue=row['consume_ticks']+3000*(size-1)
            issued+=size
            next_bell+=1
    assert next_bell==len(bells) and issued==N


def group_clock(groups, fees, stats):
    wall=stats['wall_ticks']
    ledger=Counter()
    responses=[]
    timeline=[]
    windows=[]
    for k,(g,f) in enumerate(zip(groups,fees)):
        b,j=divmod(k,2)
        assert (g['batch'],g['group'],g['pages'])==(b,j,f['pages'])
        assert g['admit']==(groups[2*b-3]['end'] if b>=2 else 0)
        assert g['admit']<=g['front']<g['publish']<=g['first']<g['last']<g['ready']<=g['start']
        assert g['publish']-g['front']==fees[2*b]['front_ticks']
        if j:
            responses.append(g['end']-g['admit'])
            assert g['publish']==groups[k-1]['publish']
        else:
            timeline.append((g['front'],g['publish']))
        if k>=2: assert g['first']>=groups[k-2]['end']
        assert 0<=g['live']<=20000 and 1<=g['slots']<=2
        assert g['slots']==sum(x['first']<=g['end']<=x['end'] for x in groups)
        assert g['core']-g['start']==f['pre_ticks'] and g['end']-g['done']==f['post_ticks']
        assert 0<=g['overlap']<=g['done']-g['core']
        loss=Fraction(g['overlap']*(f['busy_ticks']-f['free_ticks']),f['busy_ticks'])
        assert abs((g['done']-g['core']-f['free_ticks'])-float(loss))<=.500001
        assert g['start']==max(g['start']-g['wait'],g['ready'])
        timeline.append((g['start']-g['wait'],g['end']))
        windows.append((g['first'],g['ready']))
        ledger.update(front=f['front_ticks'],pre=f['pre_ticks'],post=f['post_ticks'],free=f['free_ticks'],
                      contention=g['done']-g['core']-f['free_ticks'],wait=g['wait'])
    end=0
    for start,stop in sorted(timeline):
        assert start==end<stop
        end=stop
    assert sum(ledger.values())==end==wall
    # Classify the gaps in the union of all issue-to-last-landing windows.
    # Charge only the interval in which the next front is ready but same-slot reuse is blocked.
    union=slot=right=0
    for k,(left,r) in enumerate(windows):
        if k>=2 and left>right:
            slot+=max(0,groups[k-2]['end']-max(right,groups[k]['publish']))
        union+=max(0,r-max(right,left))
        right=max(right,r)
    wire=3*stats['wire_any_ps']
    assert 0<wire<=union<=wall and 0<=slot<=wall-union
    assert 16*stats['wire_any_ps']>=stats['link_busy_ps']>=stats['wire_any_ps']
    assert stats['link_busy_ps']==21334*N
    ledger.update(wall=wall,wire=wire,slot=slot,windows=union,batches=len(responses),pages=N)
    return ledger,responses


def verify(case, exe, batch_pages):
    cfg=load(case/'config.json')
    inp=Path(cfg['external'])
    assert sha(inp/'fees.csv')==sha(case/'fees.csv')
    table=verify_prices(case,cfg)
    total=Counter()
    response=[]
    for rep in (0,1):
        fees=table[rep*32:(rep+1)*32]
        samp=case/f'r{rep}'
        dest=inp/f'r{rep}'
        rec=load(samp/'receipt.json')
        assert rec['returncode']==0
        assert rec['command']==[exe,'--gpu-sq',str(inp),str(rep),'2','0',str(dest)]
        for name,h in {**rec['inputs'],**rec['outputs']}.items():
            assert sha(name)==h,name
        for fn in ('stats.json','groups.csv'):
            assert sha(samp/fn)==sha(dest/fn)
        gpu=load(source(E/'results/gpu-cut-001/raw/checks.json'))['gpu']
        assert rec['inputs'][str(inp/f'commands{rep}.bin')]==gpu[f"{cfg['cut']}_{rep}"]['sha256']
        commands(inp,rep,fees,batch_pages)
        stats=load(samp/'stats.json')
        assert stats['senses']==stats['pages']==stats['cq_retired']==stats['delivered']==N
        assert stats['gpu_sq'] and stats['drained'] and not stats['live_bridge']
        assert (stats['tr_us'],stats['strict'],stats['rep'],stats['prefix'])==(2,0,rep,0)
        assert stats['peak_slots']==2 and stats['peak_qd']==20_000 and stats['peak_port']<=128
        assert stats['rx_ticks']==4096*N and not stats['cache_hits']
        if cfg['cut']==G and not cfg['tax_us']:
            mode='list_'+cfg['route']
            ref=E39/f'order-clock-001/raw/{mode}/r{rep}'
            hashes=load(source(ref/'receipt.json'))['outputs']
            for name in ('groups.csv','bells.csv','ack.u32'):
                assert sha(dest/name)==hashes[str(STORE/mode/f'r{rep}'/name)]
            assert {k:v for k,v in stats.items() if k!='wire_any_ps'}==load(source(ref/'stats.json'))
            if cfg['route']=='fp32':
                assert stats==load(source(E46/f'wire64-001/raw/r{rep}/stats.json'))
        g=ints(samp/'groups.csv')
        assert len(g)==len(fees)==32
        verify_acks_and_bells(dest,stats,g,fees)
        if Path(exe).name=='admit':
            assert g[0]['front']==0 and g[2]['front']==g[0]['publish'] and all(v['admit']==v['front'] for v in g[4:])
        m,res=group_clock(g,fees,stats)
        total.update(m)
        response.extend(res)
        print(case.name,rep,f"{1024*TPS/m['wall']:.4f} QPS", f"{m['pages']} SQ and ACK, {stats['bells']} bells verified")
    w=total['wall']
    assert len(response)==32 and sum(response)/32*1000/TPS<10
    d=dict(qps=2048*TPS/w,useful=2*USE*TPS/w/1e9,physical=2*N*4096*TPS/w/1e9,duty=100*total['wire']/w,
           mean_ms=sum(response)*1000/(32*TPS),p99_ms=max(response)*1000/TPS)
    d.update({k+'_us':total[k]*1e6/(32*TPS) for k in ['slot','wait','contention','free','pre','front','post']})
    print(case.name,'pooled',*(f"{k}={v:.6f}" for k,v in d.items()))
    return d


def main():
    assert __debug__
    batch_pages=keys_and_pages()
    references()
    selected=sys.argv[1:] or sorted(p.name for p in (E/'results').iterdir() if p.is_dir())
    audited={}
    for name in selected:
        run=E/'results'/name
        raw=run/'raw'
        if load(run/'run.json')['status']=='failed':
            print(name,'archived failed trial, excluded')
            continue
        rec=receipt(run)
        if not (raw/'clock.cpp').exists():
            continue
        assert rec['environment']['lock']=='/tmp/anns-hbf-e031-cpu.lock'
        exe=build(raw)
        for cf in sorted(raw.glob('*/config.json')):
            case=cf.parent
            audited[(name,case.name)]=verify(case,exe,batch_pages)
    assert audited
    print('PASS',len(audited),'paired SG3 cases,',len(audited)*2*N,'page commands and ACKs')


if __name__=='__main__':
    main()
