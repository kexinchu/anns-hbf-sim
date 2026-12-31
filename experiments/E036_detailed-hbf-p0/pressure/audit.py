"""Stream the frozen window logs. Use input addresses and events, never old timing."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from capture import EXP, read_window, sha


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def audit(name):
    run = EXP/'results'/name
    meta = json.loads((run/'run.json').read_text())
    check(meta['status'] == 'completed', 'incomplete run')
    raw = run/'raw'
    for filename, digest in meta['raw_sha256'].items():
        check(sha(raw/filename) == digest, 'file changed: '+filename)
    cfg = json.loads((raw/'config.json').read_text())
    n, cap = cfg['qd'], cfg['mocs']
    split = cfg['mode'] == 'split'
    trace, _ = read_window(n)
    check(trace == [tuple(map(int, line.split())) for line in (raw/'input.tsv').read_text().splitlines()], 'input')
    expect = [((1 << count) - 1) << first for page, first, count in trace]
    total = sum(count for page, first, count in trace)
    live = {}
    received = [0] * n
    finished = set()
    submitted = 0
    peaks, credit = [0] * 16, [0] * 16
    ids = [set() for _ in range(16)]
    bank_count, core_count, demand = Counter(), Counter(), Counter()
    for page, first, count in trace:
        demand[page % 16] += count if split else 1
    active, senses, core_end = {}, set(), [0] * 16
    ready = set()
    cmds = beats = last = peak_all = peak_senses = peak_banks = 0
    inflight = sensing = 0
    summary = None
    with gzip.open(raw/'events.jsonl.gz', 'rt') as events:
        header = json.loads(next(events))
        check(all(header[k] == v for k,v in cfg.items()) and header['physical_banks']==1024, 'config')
        for line in events:
            e = json.loads(line)
            kind = e['kind']
            check(summary is None, 'event after summary')
            if kind == 'summary':
                summary = e
                continue
            t = e['at_ps']
            check(t >= last, 'nonmonotone timestamp')
            last = t
            ch, a = e.get('ch'), e.get('attempt')
            if kind == 'submit':
                check(t == 0 and e['id'] == submitted+1 and trace[submitted] ==
                      (e['page'], e['first64'], e['count64']), 'submission')
                submitted += 1
            elif kind == 'accepted':
                i = e['id']-1
                page, first, count = trace[i]
                check(ch == page%16 and a not in live and e['axi'] not in ids[ch], 'channel/ID')
                check(e['bytes'] == (64 if split else count*64) and
                      page*4096 + first*64 <= e['addr'] <= page*4096 + (first+count)*64-e['bytes'], 'range')
                live[a] = (ch, e['axi'], i, e['addr']//64, e['bytes']//64, 0)
                ids[ch].add(e['axi'])
                cmds += 1
                credit[ch] += 1
                check(credit[ch] <= cap and 0 <= e['axi'] < 16384, 'credit/ID overflow')
                peaks[ch] = max(peaks[ch], credit[ch])
                inflight += 1
                peak_all = max(peak_all, inflight)
            elif kind == 'sense-issue':
                i = live[a][2]
                page = trace[i][0]
                b = (ch, e['die'], e['bank'])
                check(b == (page%16, page//256%4, page//16%16) and b not in active and
                      i not in senses and e['row']==page//1024%256 and e['block']==page//262144, 'bank conflict')
                active[b] = (a, t, e['ticket'])
                senses.add(i)
                sensing += 1
                peak_senses = max(peak_senses, sensing)
                peak_banks = max(peak_banks, len(active))
                bank_count[b] += 1
            elif kind == 'sense-media-finish':
                b = (ch, e['die'], e['bank'])
                check(active[b] == (a, t-cfg['tr_ps'], e['ticket']), 'tR')
                sensing -= 1
            elif kind == 'core':
                check(e['bus']==0 and e['bytes']==4096 and e['start_ps']==max(core_end[ch], t)
                      and e['end_ps']-e['start_ps']==256000, 'shared Core reservation')
                core_end[ch] = e['end_ps']
                core_count[ch] += 1
            elif kind == 'sense-finish':
                b = (ch, e['die'], e['bank'])
                prev, t0, ticket = active.pop(b)
                check(prev == a and ticket == e['ticket'] and t >= t0+cfg['tr_ps']+256000, 'early bank release')
                ready.add(live[a][2])
            elif kind == 'beat':
                c, ax, i, start, length, j = live[a]
                check(c==ch and i in ready and e['index']==j and e['token']==start+j+1 and j<length, 'beat')
                live[a] = (c, ax, i, start, length, j+1)
                beats += 1
            elif kind == 'delivered':
                c, ax, i, start, length, j = live.pop(a)
                check(c==ch and j==length, 'early delivery')
                ids[ch].remove(ax)
                credit[ch] -= 1
                inflight -= 1
            elif kind == 'sector':
                i = e['id']-1
                p, offset = divmod(e['addr'], 4096)
                bit = 1 << (offset//64)
                check(p==trace[i][0] and not offset%64 and not received[i]&bit and
                      e['token']==e['addr']//64+1 and i not in finished, 'wrong sector')
                received[i] |= bit
            elif kind == 'complete':
                i = e['id']-1
                check(i not in finished and received[i]==expect[i], 'incomplete or duplicate page')
                finished.add(i)
            else:
                check(kind in ('handoff','response','egress-ready','response-issue','cache-hit'), 'unknown event')
    check(submitted == len(finished) == len(senses) == len(ready) == sum(core_count.values()) == n, 'pages')
    check(not live and not any(credit) and not active and not sensing and not inflight, 'not drained')
    check(beats==total and cmds==(total if split else n) and received==expect, 'totals')
    check(peaks == [min(cap, demand[ch]) for ch in range(16)], 'unexpected channel peaks')
    check(summary == dict(kind='summary',elapsed_ps=last,requests=n,commands=cmds,senses=n,cache_hits=cmds-n,
                          useful_bytes=total*64,beats=total,peak_qd=n,drained=1), 'summary')
    return dict(**summary, mocs=cap, mode=cfg['mode'], core_bytes=n*4096, accepted_peak_by_channel=peaks,
                demand_by_channel=[demand[ch] for ch in range(16)], peak_accepted=peak_all, peak_sensing=peak_senses,
                peak_occupied_banks=peak_banks, hottest_bank_pages=max(bank_count.values()),
                hottest_core_pages=max(core_count.values()), initialized_pages=header['initialized_pages'],
                events_sha256_gz=meta['raw_sha256']['events.jsonl.gz'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', nargs='+')
    args = parser.parse_args()
    print(json.dumps({name: audit(name) for name in args.run}, indent=2))
