"""Validate frozen traces, read-phase timings and bank parallelism independently of either engine."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def streams(arm, expected, scratch):
    artifact = HERE / f'{arm}-frontiers.txt.gz'
    if scratch is not None:
        raw = (scratch/f'{arm}.txt').read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected
        artifact.write_bytes(gzip.compress(raw,mtime=0))
    data = gzip.decompress(artifact.read_bytes())
    assert hashlib.sha256(data).hexdigest() == expected
    return [list(map(int,line.split())) for line in data.splitlines()]


def bank_floor(pages,width,latency):
    # All requests in a wave see an independent sense. One physical bank
    # can serve only one cold sense at once; waves in this experiment have barriers.
    critical = 0
    for i in range(0,len(pages),width):
        bank_load = Counter(p%256 for p in pages[i:i+width])
        critical += max(bank_load.values())
    return latency*critical


def audit_arm(arm,ref,scratch):
    traces = streams(arm,ref['sha256_frontiers_text'],scratch)
    matrix = ref['matrix']
    lats = sorted(map(int,matrix))
    assert lats == [2720,5440]
    summary = {}
    by_width = {}
    for latency in lats:
        widths = {}
        for w,x in matrix[str(latency)].items():
            width = int(w)
            total = Counter()
            for s,g in zip(traces,x['groups'],strict=True):
                qid,group,*offered = s
                q,gid,n,hps,mns,raw,senses = g
                assert (q,gid,n)==(qid,group,len(offered)) and n==len(set(offered))
                floor = bank_floor(offered,width,latency)
                assert mns >= raw >= floor and hps>0 and 0<=senses<=n
                total.update(dict(requests=n,hbf_ps=hps,native_ns=mns,raw_ns=raw,senses=senses,bank_floor_ns=floor))
            assert total['senses']==x['local_rd']['demand_senses']
            qs = x['queries'].values()
            for out, key in [('hbf_ps','hbf_ps'),('native_ns','mq_ns'),('requests','pages')]:
                assert total[out]==sum(q[key] for q in qs)
            total['native_busy_sense_ns']=sum(q['media_ns'] for q in qs)
            total['native_limit_extra_ns']=sum(q['extra_ns'] for q in qs)
            widths[w]=dict(total)
        summary[str(latency)] = widths
    diff = lats[1]-lats[0]
    for w in matrix[str(lats[0])]:
        first,second = [summary[str(t)][w] for t in lats]
        rows = [matrix[str(t)][w]['groups'] for t in lats]
        native_change = second['native_ns']-first['native_ns']
        hbf_change = second['hbf_ps']-first['hbf_ps']
        # Observed identity in these frozen cold, read-only waves. It is not a
        # general timing formula for arbitrary writes, cache hits or arbitration.
        for trace,a,b in zip(traces,*rows,strict=True):
            assert b[4]-a[4] == bank_floor(trace[2:],int(w),diff)
        if w=='1':
            assert native_change == diff*first['requests']
            assert all(b[4]-a[4] == diff*a[2] and b[6]==a[6] for a,b in zip(*rows,strict=True))
            assert first['senses']==second['senses']==ref['independent_width_one_bank_misses']
            assert hbf_change==first['senses']*diff*1000
        assert native_change>0 and hbf_change>0
        by_width[w] = dict(hbf_effective_serial_senses=hbf_change/(1000*diff),
            native_effective_serial_senses=native_change/diff,
            hbf_speedup_at_low_tr=summary[str(lats[0])]['1']['hbf_ps']/first['hbf_ps'],
            native_speedup_at_low_tr=summary[str(lats[0])]['1']['native_ns']/first['native_ns'])
    return dict(queries=len(ref['query_ids']),frontiers=len(traces),totals=summary,sensitivity=by_width)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive-from',type=Path,help='snapshot the original page streams after checking their digests')
    args=ap.parse_args()
    data=json.loads((HERE/'result.json').read_text())
    endpoints=json.loads((HERE/'endpoints.json').read_text())
    assert data['server_sha256']==endpoints['server_sha256'] and data['external_driver_sha256']==endpoints['native_driver_sha256']
    summary={arm:audit_arm(arm,data[arm],args.archive_from) for arm in ('ivf','graph')}
    sweep = data['single_native_ns_elapsed_raw_media_extra']
    for bits,rates in sweep.items():
        unit=4096//(int(bits)//8)
        base=rates['1600'][0]
        for rate,(e,raw,sensed,extra) in rates.items():
            assert e==raw==base+unit*(1000//int(rate)) and sensed==2740 and extra==0
    for arm in ('ivf','graph'):
        stages={}
        for latency in ('2720','5440'):
            checker=Counter()
            for q,g,p,miss,admit,sense,complete,stage,native,nativesense,core in endpoints[arm][latency]['rows']:
                assert admit>=0 and complete>=sense+core and stage>0
                assert sense==int(latency)*1000*miss and core==256000*miss and native>=nativesense>=int(latency)
                checker['miss' if miss else 'hit']+=1
            stages[latency]=dict(counts=dict(checker),phase_distributions=endpoints[arm][latency]['phases'])
        summary[arm]['endpoint_sample']=stages
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for arm,table in summary.items():
        print(arm,table['sensitivity'])


if __name__=='__main__':
    main()
