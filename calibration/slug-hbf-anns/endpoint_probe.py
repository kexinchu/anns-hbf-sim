"""Separate bank sensing, HBF completion and HBM staging on serial SIFT reads."""
import argparse
import json
from pathlib import Path

import numpy as np

from replay import AUDIT, BUILD, DATA, HERE, SIFT, get_stream, invoke, sift


def describe(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(min=float(a.min()), median=float(np.median(a)),
                mean=float(a.mean()), max=float(a.max()))


def events(path):
    result = []
    active = None
    for line in path.read_text().splitlines():
        parts = line.split()
        if parts[0] == 'FG-ISSUE':
            assert active is None and int(parts[3]) == sift.PAGE
            active = dict(rid=int(parts[1]), page=int(parts[2])//sift.PAGE, issue=int(parts[4]), sense={})
        elif parts and parts[0]=='NAND' and parts[1] in ('sense-issue','sense-media-finish','sense-finish'):
            assert active is not None and parts[1] not in active['sense']
            p = active['page']
            want = (p%16,0,p//16%16,p//(256*256),p//256%256)
            assert tuple(map(int,parts[4:9])) == want
            active['sense'][parts[1]] = (int(parts[2]), int(parts[3]))
        elif parts[0] == 'FG-COMPLETE':
            assert int(parts[1]) == active['rid'] and int(parts[2]) == active['page']*sift.PAGE
            active['complete'] = int(parts[4])
            result.append(active)
            active = None
    assert active is None
    return result


def trial(server, driver, scratch, arm, limit):
    stream, _, vectors = get_stream(arm,2)
    prefix = [(q,g,p) for q,g,pages in stream for p in pages][:limit]
    assert len(prefix) == limit
    native_input = scratch/f'endpoint-{arm}.txt'
    native_input.write_text(''.join(f'{q} {i} {p}\n' for i,(q,g,p) in enumerate(prefix)))
    result = {}
    for lat in (2720,5440):
        native = invoke(driver,native_input,1,lat)
        assert len(native) == len(prefix)
        trace = scratch/f'endpoint-{arm}-{lat}.trace'
        timing = (1,1,lat*1000,75_000_000,2_000_000_000,3)
        stamps = []
        fifo = [[] for _ in range(256)]
        with sift.AddressMedia(server,(SIFT/'full.pages',SIFT/'full.payload'),timing,0,False,trace,
                               options=('--ocp-512gib',),frames=1) as media:
            for q,g,p in prefix:
                b = fifo[p%256]
                miss = p not in b
                if miss:
                    b.append(p)
                    if len(b)>2:
                        b.pop(0)
                start, old_senses = media.now, media.senses
                page = media.fetch_pages([p],0,sift.PAGE)[p]
                assert page == vectors[p*8:p*8+8].tobytes()
                assert media.senses-old_senses == int(miss)
                stamps.append((start,media.now,miss))
            media.command('DRAIN')
            physical = media.physical_counts()
            assert physical['demand_senses'] == sum(miss for start,end,miss in stamps)
        parsed = events(trace)
        by_access = []
        for i, (s, raw, record, n) in enumerate(zip(prefix,stamps,parsed,native,strict=True)):
            q,g,p = s
            start,end,miss = raw
            issue,complete = record['issue'],record['complete']
            assert n[:3] == [q,i,1] and n[3] == n[4] and n[6] == 0
            assert record['page'] == p and start<=issue<=complete<=end
            duration = core = 0
            if miss:
                (b,rid1),(e,rid2),(release,rid3) = [record['sense'][k] for k in (
                    'sense-issue','sense-media-finish','sense-finish')]
                assert issue<=b<=e<=release<=complete and rid1==rid2==rid3
                duration = e-b
                core = release-e
                assert duration == lat*1000 and core == 256_000
            else:
                assert not record['sense']
            by_access.append([q,g,p,int(miss),issue-start,duration,complete-issue,end-complete,n[3],n[5],core])
        categories = {}
        for flag,name in [(1,'bank_miss'),(0,'bank_hit')]:
            rows = np.asarray([r for r in by_access if r[3]==flag])
            assert len(rows)
            hbf_minus_mq = rows[:,6]-rows[:,8]*1000
            categories[name] = dict(count=len(rows),hbf_issue_to_completion_ps=describe(rows[:,6]),
                after_hbf_completion_ps=describe(rows[:,7]),native_completion_ns=describe(rows[:,8]),
                hbf_completion_minus_native_ps=describe(hbf_minus_mq))
        result[lat] = dict(phases=categories,rows=by_access)
    lower,upper = result[2720]['rows'],result[5440]['rows']
    for a,b in zip(lower,upper,strict=True):
        assert a[:4] == b[:4] and b[8]-a[8] == 2720 and b[9]-a[9] == 2720
        assert b[5]-a[5] == 2720000*a[3]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--server',type=Path,default=AUDIT/'read-error-build/rolling_page_server')
    ap.add_argument('--driver',type=Path,default=BUILD/'anns_replay')
    ap.add_argument('--scratch',type=Path,default=AUDIT/'slug-anns')
    ap.add_argument('--out',type=Path,default=HERE/'endpoints.json')
    args=ap.parse_args()
    args.scratch.mkdir(exist_ok=True,parents=True)
    report = dict(server_sha256=sift.sha256(args.server),native_driver_sha256=sift.sha256(args.driver),
                  fields=['original_query','original_frontier','page','local_bank_miss','local_issue_minus_start_ps',
                          'local_sense_ps','local_hbf_complete_minus_issue_ps','local_return_minus_hbf_complete_ps',
                          'native_completion_ns','native_sense_interval_ns','local_post_sense_core_ps'])
    for arm,limit in [('ivf',384),('graph',128)]:
        report[arm] = trial(args.server,args.driver,args.scratch,arm,limit)
        print(arm,{t:v['phases'] for t,v in report[arm].items()},flush=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
