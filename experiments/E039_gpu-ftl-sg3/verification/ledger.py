"""Independent E039 raw-run integrity, lifecycle, and QPS accounting."""
import argparse
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter
from fractions import Fraction
import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E38 = ROOT/'experiments/E038_anns-sg3-replay/results'
T = 3_000_000_000
N = 11_559_448
LIMIT = 1024*T*1000//38000


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def check_run(d):
    m=json.loads((d/'run.json').read_text())
    assert m['exit_code']==0 and m['status']=='completed',d
    assert m['started_at']<=m['finished_at']
    assert m['source_versions']['git']=='c58dd196480cca6343c08d92487a59fa3953a584'
    fs={str(p.relative_to(ROOT)) for p in (d/'raw').rglob('*') if p.is_file()}
    assert fs==set(m['raw_sha256'])
    for path in fs:
        assert m['raw_sha256'][path]==digest(ROOT/path),path
    for fname,sha in m['source_versions'].get('sha256',{}).items():
        assert digest(d/'raw'/'source'/fname)==sha,fname
    return m


def rows(p):
    with p.open(newline='') as f:
        return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]


def check_case(path,stats,fees,rep,strict,tr,maxima,*,stable=False):
    m=stats
    assert (m['rep'],m['strict'],m['tr_us'],m['prefix'])==(rep,strict,tr,0)
    assert m['drained'] and m['pages']==m['delivered']==N
    assert m['senses']+m['cache_hits']==N
    assert m['link_busy_ps']==N*21_334 and m['core_busy_ps']==m['senses']*32_000
    assert m['max_link_ps']==maxima[16]*21_334
    load=maxima[256 if strict else 2048]-m['cache_hits']
    ticks=m['wall_ticks']
    assert ticks>=3*max(m['max_link_ps'],load*(tr*1_000_000+34_000))
    assert 0<m['peak_port']<=128 and 0<m['peak_accepted']<=m['peak_port']
    assert 0<m['peak_arb']<=(256 if strict else 2048)
    assert 0<m['peak_ingress']<=16 and 0<m['peak_egress']<=8
    assert 0<m['peak_sink']<=m['peak_qd']<=20_000
    assert m['peak_slots']==2 and m['rx_ticks']==N*4096
    chunks=rows(path/'groups.csv')
    assert len(chunks)==len(fees)==32 and sum(g['pages'] for g in chunks)==N
    s=sorted(chunks,key=lambda g:(g['batch'],g['group']))
    lag=[]
    total=Counter()
    stream=[]
    ranges=[]
    for pos,(g,f) in enumerate(zip(s,fees,strict=True)):
        i,j=divmod(pos,2)
        assert (g['batch'],g['group'],g['pages'])==(i,j,f['pages'])
        assert (f['rep'],f['batch'],f['group'])==(rep,i,j)
        assert g['admit']==(0 if i<2 else s[2*i-3]['end'])
        assert 0<=g['admit']<=g['front']<=g['publish']<=g['first']<=g['last']<g['ready']
        assert g['ready']<=g['start']<=g['core']<g['done']<=g['end']<=ticks
        assert g['slots']==sum(h['first']<g['end']<=h['end'] for h in s)
        assert 0<=g['live']<=m['peak_qd']
        assert g['last']-g['first']>=3000*(g['pages']-1)
        assert g['ready']-g['first']>=4096*g['pages']
        if pos:
            assert g['first']>=s[pos-1]['last']+3000
        release=s[pos-2]['end'] if pos>=2 else 0
        fee=f.get('publish_ticks',0)
        assert fee>=0
        assert g['first']>=max(g['publish'],release)+fee,(path,pos,'early publication',fee)
        ranges.extend([(g['first'],1),(g['end'],-1)])
        if j:
            assert all(g[x]==s[pos-1][x] for x in ('admit','front','publish'))
            assert not f['front_ticks'] and g['start']>=s[pos-1]['end']
            lag.append(g['end']-g['admit'])
        else:
            assert g['publish']-g['front']==f['front_ticks']
            stream.append((g['front'],g['publish'],0))
        assert g['core']-g['start']==f['pre_ticks']
        assert g['end']-g['done']==f['post_ticks']
        dt=g['done']-g['core']
        lo,hi=f['free_ticks'],f['busy_ticks']
        assert lo<=dt<=hi+1 and 0<=g['overlap']<=dt
        assert dt==lo+(2*(hi-lo)*g['overlap']+hi)//(2*hi)
        stream.append((g['start'],g['end'],g['wait']))
        total.update(front=f['front_ticks'],pre=f['pre_ticks'],score=lo,
                     congestion=dt-lo,post=f['post_ticks'],wait=g['wait'])
    live=0
    for _,mod in sorted(ranges):
        live+=mod
        assert 0<=live<=2
    assert live==0
    now=0
    for a,z,w in sorted(stream):
        assert now+w==a and w>=0
        now=z
    assert now==ticks==sum(total.values())==s[-1]['end']
    assert sum(x['overlap'] for x in s)<=m['rx_ticks']<=ticks
    time=Fraction(ticks,T*1000)
    wire=check_wire(path,m,s,fees,stable=stable) if m.get('gpu_sq') else None
    return dict(case=path.name,rep=rep,tr_us=tr,strict=bool(strict),ticks=ticks,**({'wire':wire} if wire is not None else {}),
        idle_us=total['wait']*1000/T,budget_slack_us=float((Fraction(1024,38000)-time)*1_000_000),
        qps=float(1024/time),meets_38000=ticks<=LIMIT,meets_mean=sum(lag)<=16*10*T,
        mean_ms=sum(lag)/(16*T),p99_ms=max(lag)/T,parts_ticks=dict(total),peak_arb=m['peak_arb'])


def check_wire(path,m,s,fees,*,stable=False):
    assert m['cq_retired']==N and m['gpu_sq']
    count=0
    prev=None
    visible=0
    bells=0
    with (path/'bells.csv').open(newline='') as fd:
        log=csv.DictReader(fd)
        for i,g in enumerate(s):
            release=s[i-2]['end'] if i>=2 else 0
            eligible=max(g['publish'],release,visible)+fees[i].get('publish_ticks',0)
            visible=eligible
            for off in range(0,g['pages'],256):
                r={k:int(v) for k,v in next(log).items()}
                qty=min(256,g['pages']-off)
                assert (r['epoch'],r['first_ordinal'],r['count'])==(i+1,count,qty)
                t=r['consume_ticks']
                assert eligible<=r['visible_ticks']<=t<=g['last']
                if 'publish_ticks' in fees[i]:
                    assert eligible==r['visible_ticks'],(path,i,eligible,r['visible_ticks'])
                assert t>=g['first']+off*3000
                if off==0:
                    assert t==g['first']
                if prev:
                    assert t>=prev[0]+prev[1]*3000
                prev=t,qty
                count+=qty
                bells+=1
        assert not list(log)
    assert count==N and bells==m['bells']
    data=path/'ack.u32'
    ack=np.memmap(data,'<u4','r')
    assert len(ack)==N and int(ack.max())<N and int(ack.min())==0
    # Inverse permutation. Holes expose duplicate ACK tickets. Any out-of-order
    # completion has to correspond to a page within the issued credit window.
    inverse=np.full(N,-1,'<i4')
    late=out_of_order=0
    for l in range(0,N,1000000):
        h=min(N,l+1000000)
        pos=np.arange(l,h,dtype='i4')
        op=ack[l:h].astype('i4')
        inverse[op]=pos
        assert int((op-pos).max())<20000
        late=max(late,int((pos-op).max()))
        out_of_order+=int((op!=pos).sum())
    assert int(inverse.min())==0
    begin=0
    ends=[]
    for i,g in enumerate(s):
        stop=begin+g['pages']
        arrival=inverse[begin:stop]
        if i>=2:
            assert int(arrival.min())>ends[i-2]
        ends.append(int(arrival.max()))
        begin=stop
    assert list(np.argsort(ends))==list(np.argsort([g['ready'] for g in s]))
    if m.get('live_bridge'):
        src=H/('stable-001.json' if stable else 'source-001.json')
        assert digest(path/'consumed.bin')==json.loads(src.read_text())['passes'][m['rep']]['expected_sq_sha256']
    return dict(acks=N,ack_sha256=digest(data),bells=bells,out_of_order=out_of_order,max_delay_in_positions=late)


def main(run,fees_file):
    m=check_run(run)
    check_run(E38/'input-001')
    old=rows(E38/'input-001/raw/fees.csv')
    fees=rows(fees_file)
    assert len(fees)==len(old)==64
    assert all(all(a[k]==b[k] for k in ('rep','batch','group','pages')) for a,b in zip(old,fees,strict=True))
    maxima=[]
    for r in range(2):
        pages=np.memmap(E38/f'input-001/raw/pages{r}.u32','<u4','r')
        maxima.append({span:int(np.bincount(pages%span).max()) for span in (16,256,2048)})
    found={}
    mode='resident'
    wire=m['experiment_id']=='E039'
    reservations=[]
    if wire:
        info=json.loads((run/'raw/inputs.json').read_text())
        mode=info['mode']
        assert mode in ('resident','residual','frozen','stable')
        assert m['environment']['resource']=='cpu' and m['environment']['cpu_threads']==2
        assert info['fees']==digest(fees_file)==digest(run/'raw/input/fees.csv')
        assert info['binary']==digest(run/'raw/anns_sg3_replay')
        gpu='stable-001' if mode=='stable' else 'device-001'
        expected='stable-001.json' if mode=='stable' else 'source-001.json'
        assert info['gpu']==digest(H.parent/'gpu'/gpu/'summary.json')
        for i,p in enumerate(json.loads((H/expected).read_text())['passes']):
            assert digest(run/f'raw/input/commands{i}.bin')==p['expected_sq_sha256']
    for sp in (run/'raw').rglob('stats.json'):
        s=json.loads(sp.read_text())
        if 'tr_us' not in s:
            continue
        r,t,st=[s[k] for k in ('rep','tr_us','strict')]
        assert r in (0,1) and st in (0,1) and t in (2,3,4)
        if wire:
            assert s['gpu_sq'] and not s['live_bridge']
            rec=json.loads((sp.parent/'receipt.json').read_text())
            assert rec['returncode']==0 and not rec['stderr']
            assert rec['command']==[str(run/'raw/anns_sg3_replay'),'--gpu-sq',str(run/'raw/input'),str(r),str(t),str(st),str(sp.parent)]
            assert m['started_at']<=rec['started']<=rec['finished']<=m['finished_at']
            reservations.extend([(rec['started'],1),(rec['finished'],-1)])
        assert (st,t,r) not in found
        found[st,t,r]=check_case(sp.parent,s,fees[32*r:32*r+32],r,st,t,maxima[r])
    live=0
    for at,delta in sorted(reservations):
        live+=delta
        assert 0<=live<=2
    assert live==0
    assert len(found)==(12 if mode=='resident' else 2)
    by_model=[]
    for st in ((0,1) if mode=='resident' else (0,)):
        for t in ((2,3,4) if mode=='resident' else (2,)):
            pair=[found[st,t,r] for r in range(2)]
            by_model.append(dict(strict=bool(st),tr_us=t,
                pooled_qps=2048*T*1000/sum(x['ticks'] for x in pair),
                both_38000=all(x['meets_38000'] for x in pair),both_mean=all(x['meets_mean'] for x in pair),passes=pair))
    print(json.dumps(dict(run=run.name,files=len(m['raw_sha256']),groups=32*len(found),pages=len(found)*N,limit_ticks=LIMIT,
        fees_sha256=digest(fees_file),manifest_sha256=digest(run/'run.json'),maxima=maxima,models=by_model),
        indent=2,sort_keys=True))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('requires assertions')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    ap.add_argument('fees',type=Path)
    opt=ap.parse_args()
    main(opt.run.resolve(),opt.fees.resolve())
