"""Independent offline audit of the 16 x B64, 2-slot SG3 timing records."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=HERE.parent/'results/input-001'
T=3000000000
N=11559448


def sha(p):
    with p.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def verify(path):
    m=json.loads((path/'run.json').read_text())
    assert m['status']=='completed' and m['exit_code']==0
    files={str(p.relative_to(ROOT)) for p in (path/'raw').rglob('*') if p.is_file()}
    assert files==set(m['raw_sha256'])
    for name,expected in m['raw_sha256'].items():
        assert sha(ROOT/name)==expected,name
    return m


def table(path):
    with path.open() as f:
        return [{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]


def audit(place,rep,tr,serial,fees,hist,busiest):
    s=json.loads((place/'stats.json').read_text())
    receipt=json.loads((place/'receipt.json').read_text())
    assert not receipt['returncode'] and receipt['command'][1:]==[str(DATA/'raw'),str(rep),str(tr),str(serial),str(place)]
    assert (s['rep'],s['tr_us'],s['strict'],s['prefix'])==(rep,tr,serial,0)
    assert s['pages']==s['delivered']==s['cache_hits']+s['senses']==N
    assert s['core_busy_ps']==s['senses']*32000 and s['link_busy_ps']==N*21334
    assert s['max_link_ps']==busiest*21334 and s['rx_ticks']==N*4096
    assert 0<s['peak_arb']<=(256 if serial else 2048) and s['peak_slots']==2 and s['drained']
    assert 0<s['peak_sink']<=s['peak_qd']<=20000
    assert 0<s['peak_egress']<=8 and 0<s['peak_ingress']<=16
    assert 0<s['peak_accepted']<=s['peak_port']<=128
    raw=table(place/'groups.csv')
    assert len(raw)==32
    groups=sorted(raw,key=lambda x:(x['batch'],x['group']))
    freed=sorted(r['end'] for r in groups)
    assert freed[-1]==s['wall_ticks']
    batch_end=sorted(r['end'] for r in groups if r['group']==1)
    parts=Counter()
    latent=[]
    gpu=[]
    for k,(r,f) in enumerate(zip(groups,fees,strict=True)):
        i,j=divmod(k,2)
        assert (i,j,r['pages'])==(r['batch'],r['group'],f['pages'])
        assert (f['rep'],f['batch'],f['group'])==(rep,i,j)
        assert r['admit']==(0 if i<2 else batch_end[i-2])
        assert 0<=r['admit']<=r['front']<=r['publish']<=r['first']<r['last']<r['ready']<=r['start']
        assert r['start']<=r['core']<r['done']<=r['end']
        assert r['last']-r['first']>=3000*(r['pages']-1)
        assert r['ready']-r['first']>=4096*r['pages']
        if k:
            assert r['first']>=groups[k-1]['last']+3000
        if k>=2:
            assert r['first']>=freed[k-2]
        assert r['slots']==sum(v['first']<r['end']<=v['end'] for v in groups)
        assert r['slots']<=2 and 0<=r['live']<=s['peak_qd']
        if not j:
            assert r['publish']-r['front']==f['front_ticks']
            gpu.append((r['front'],r['publish'],0))
        else:
            assert tuple(r[x] for x in ('front','admit','publish'))==tuple(groups[k-1][x] for x in ('front','admit','publish'))
            assert not f['front_ticks'] and r['start']>=groups[k-1]['end']
            latent.append((r['end']-r['admit'])/T)
        gpu.append((r['start'],r['end'],r['wait']))
        assert r['core']-r['start']==f['pre_ticks'] and r['end']-r['done']==f['post_ticks']
        free,busy=f['free_ticks'],f['busy_ticks']
        x=r['done']-r['core']
        assert free<=x<=busy+1 and 0<=r['overlap']<=x
        # Exact integer rounding with non-negative values. Distinct from double in executable.
        assert x-free==(2*(busy-free)*r['overlap']+busy)//(2*busy)
        parts.update(front=f['front_ticks'],pre=f['pre_ticks'],post=f['post_ticks'],free=free,
                     contention=x-free,idle=r['wait'])
    gpu.sort()
    assert gpu[0][0]==0 and all(prev[1]+curr[2]==curr[0] for prev,curr in zip(gpu,gpu[1:]))
    ticks=s['wall_ticks']
    assert sum(parts.values())==ticks and sum(r['pages'] for r in groups)==N
    overlap=sum(r['overlap'] for r in groups)
    assert overlap<=s['rx_ticks']<=ticks
    assert math.isclose((parts['front']+parts['pre']+parts['post'])/T,hist['front_pre_post_ms'],abs_tol=1e-12)
    assert math.isclose(parts['free']/T,hist['free_ms'],abs_tol=1e-12)
    assert ticks>=3*s['max_link_ps'] and ticks>=3*(2034000+(tr-2)*1000000)*hist[('strict' if serial else 'plane')+'_distinct']['busiest']
    assert math.isclose((parts['idle']+parts['contention'])/T-hist['idle_ms']-hist['contention_ms'],
                        ticks/T-hist['wall_ms'],abs_tol=1e-12)
    qps=1024*1000*T/ticks
    return dict(name=place.name,wall_ms=ticks/T,qps=qps,pass_38k=1024*1000*T>=38000*ticks,
                slack_us=(1024e3/38000-ticks/T)*1000,delta_pct_vs_archive=100*(qps/hist['qps']-1),
                total_us_vs_archive=(ticks/T-hist['wall_ms'])*1000,
                contention_us_vs_archive=(parts['contention']/T-hist['contention_ms'])*1000,
                idle_us_vs_archive=(parts['idle']/T-hist['idle_ms'])*1000,
                mean_ms=sum(latent)/16,p99_ms=max(latent),mean_under_10ms=sum(latent)<=160,
                useful_TBps=hist['useful_B_per_q']*qps/1e12,wire_TBps=hist['wire_B_per_q']*qps/1e12,
                cost_ms={k:v/T for k,v in parts.items()},rx_overlap_ms=overlap/T,
                hits=s['cache_hits'],cache_stalls=s['cache_stalls'],peak_arb=s['peak_arb'],
                avg_host_wait_us=s['host_wait_ps']/N/1e6,avg_bank_wait_us=s['bank_wait_ps']/N/1e6)


def main(run,progress):
    m=verify(DATA)
    hist=json.loads((HERE/'historical.json').read_text())
    assert sha(DATA/'raw/fees.csv')==hist['exported_fees_sha']
    fees=table(DATA/'raw/fees.csv')
    raw=run/'raw'
    if not progress:
        m=verify(run)
        assert sha(DATA/'run.json')==m['dataset']['manifest_sha256']
        assert sha(raw/'anns_sg3_replay')==m['source_versions']['binary']
        for name,d in m['source_versions'].items():
            if name not in ('binary','git'):
                assert sha(raw/Path(name).name)==d
        assert len(m['reservations'])==6
        for r in m['reservations']:
            assert r['acquired']<=r['finished']
        assert all(a['finished']<=b['acquired'] for a,b in zip(m['reservations'],m['reservations'][1:]))
    # Page count per channel from recomputed original 100-page descriptors,
    # independent of the simulator. No need to expand each into page numbers.
    import numpy as np
    sq=np.load(DATA/'raw/sq.npz')
    busiest=[]
    for rep in (0,1):
        counter=Counter()
        for b in range(16*rep,16*(rep+1)):
            for g in (0,1):
                p,n,_,_=sq[f'sq-{b:02}-{g}'].astype('i8').T
                for ch in range(16):
                    counter[ch]+=int(((p+n+15-ch)//16-(p+15-ch)//16).sum())
        assert sum(counter.values())==N
        busiest.append(max(counter.values()))
    records=[]
    pairs=[]
    for serial in (0,1):
        for tr in (2,3,4):
            prefix=('bank' if serial else 'plane')+f'-{tr}-r'
            if progress and any(not (raw/(prefix+str(r))/'receipt.json').exists() for r in (0,1)):
                continue
            for rep in (0,1):
                records.append(audit(raw/(prefix+str(rep)),rep,tr,serial,fees[32*rep:32*rep+32],hist['passes'][rep],busiest[rep]))
            pair=records[-2:]
            pairs.append(dict(scenario=prefix[:-2],pooled_qps=2048e3/sum(r['wall_ms'] for r in pair),
                              both_38k=all(r['pass_38k'] for r in pair)))
    if not progress:
        assert len(records)==12
    print(json.dumps(dict(partial=progress,max_channel_pages=busiest,pairs=pairs,passes=records),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=HERE.parent/'results/matrix-001')
    p.add_argument('--progress',action='store_true')
    a=p.parse_args()
    assert __debug__
    main(a.run.resolve(),a.progress)
