"""Reconstruct the detailed read path from event order, including beat occupancy."""
from collections import Counter, defaultdict
import json
import math
import subprocess
import sys


def command(exe, options):
    return [str(exe)] + [x for k, v in options.items() for x in ('--' + k.replace('_', '-'), str(v))]


def replay(exe, ranges, **options):
    inp = ''.join('%s %s %s\n' % r for r in ranges)
    return subprocess.run(command(exe, options), input=inp, text=True, capture_output=True, timeout=60)


def analyze(events, ranges):
    """Effective times are reconstructed from raw callbacks, not CLI totals."""
    c, *rows, summary = events
    assert c['kind'] == 'config' and summary['kind'] == 'summary'
    assert c['physical_banks'] == c['channels'] * c['dies'] * c['banks']
    active, accepted, pending, ids = set(), set(), {}, set()
    addresses, historical = defaultdict(set), defaultdict(set)
    credits, admitted, payload, entries, link, bank_load, core_load = [Counter() for _ in range(7)]
    core_end, bank_end, link_end = Counter(), Counter(), Counter()
    actual, sectors, tokens, receiver, media, xfer = {}, {}, {}, {}, {}, {}
    peak = peak_device = max_qd = peak_egress = stalls = now = 0
    starts, ends, last, latencies = {}, {}, {}, []
    issue_order, complete_order = [], []
    for ev in rows:
        k, t = ev['kind'], ev['at_ps']
        assert t >= now
        now = t
        aid, ch, rid = ev.get('attempt'), ev.get('ch'), ev.get('id')
        if k == 'submit':
            page, first, count = ranges[rid-1]
            assert rid == len(starts)+1 and (page, first, count) == (ev['page'], ev['first64'], ev['count64'])
            assert len(active) < c['qd'] and rid not in starts
            if rid <= c['qd']:
                assert t == 0
            else:
                assert t == ends[complete_order[rid-c['qd']-1]]
            active.add(rid)
            starts[rid] = t
            sectors[rid] = {(page*64+first+i)*64 for i in range(count)}
            receiver[rid] = set(sectors[rid])
            max_qd = max(max_qd, len(active))
        elif k == 'handoff':
            assert rid in active and aid not in actual and ev['cmd'] not in ids
            assert ch == ranges[rid-1][0] % c['channels'] and ev['axi'] < 16384
            issue_order.append(aid)
            n = ev['bytes']
            assert n == (64 if c['mode'] == 'split' else ranges[rid-1][2]*64)
            assert ev['axi'] not in historical[rid] and (ch, ev['axi']) not in pending
            historical[rid].add(ev['axi'])
            pending[ch, ev['axi']] = aid
            ids.add(ev['cmd'])
            actual[aid] = ev
            tokens[aid] = []
            for a in range(ev['addr'], ev['addr']+n, 64):
                sectors[rid].remove(a)
            credits[ch] += 1
            assert credits[ch] <= c['mocs']
            peak = max(peak, credits[ch])
        elif k in ('accepted', 'response'):
            h = actual[aid]
            assert all(h[x] == ev[x] for x in ('cmd', 'id', 'axi', 'ch', 'addr', 'bytes'))
            if k == 'accepted':
                assert aid not in accepted and h['at_ps'] + c['request_ps'] == t
                accepted.add(aid)
                admitted[ch] += 1
                peak_device = max(peak_device, admitted[ch])
                assert admitted[ch] <= c['mocs']
            else:
                assert h['delivered'] == t and pending.pop((ch, ev['axi'])) == aid
                credits[ch] -= 1
                last[rid] = t
        elif k.startswith('sense-') or k == 'core':
            ticket = ev['ticket']
            if k == 'core':
                s = media[ticket]
                bus = ch, ev['bus']
                assert ch == s['ch'] and ev['bus'] == s['die'] % c['cores']
                assert ev['bytes'] == 4096 and t == s['at_ps'] + c['tr_ps']
                assert ev['start_ps'] == max(t, core_end[bus])
                duration = math.ceil(4096000 / c['core_bytes_ns'])
                assert ev['end_ps'] == ev['start_ps'] + duration
                core_end[bus] = ev['end_ps']
                core_load[bus] += duration
                stalls += ev['start_ps'] - t
                xfer[ticket] = ev['end_ps']
                continue
            bank = ch, ev['die'], ev['bank']
            h = actual[aid]
            local = h['addr']//4096//c['channels']
            assert (ch, local//c['banks'] % c['dies'], local % c['banks']) == bank
            assert (ev['block'], ev['row']) == divmod(local//c['banks']//c['dies'], 256)
            assert aid in accepted
            if k == 'sense-issue':
                assert ticket not in media and t >= bank_end[bank] and 'path' not in h
                h['path'] = ticket
                media[ticket] = ev
                bank_end[bank] = math.inf
            elif k == 'sense-media-finish':
                assert media[ticket]['at_ps'] + c['tr_ps'] == t
                assert media[ticket]['attempt'] == aid
            else:
                assert k == 'sense-finish' and xfer[ticket] == t and h['path'] == ticket
                bank_end[bank] = t
                bank_load[bank] += c['tr_ps'] + math.ceil(4096000 / c['core_bytes_ns'])
                h['ready'] = t
        elif k == 'sector':
            receiver[rid].remove(ev['addr'])
            assert ev['addr']//64+1 == ev['token'] and (ev['addr'], t) in addresses[rid]
        elif k == 'complete':
            active.remove(rid)
            assert not sectors[rid] and not receiver[rid] and last[rid] == t
            ends[rid] = t
            complete_order.append(rid)
            latencies.append(t-starts[rid])
        elif k == 'beat':
            h = actual[aid]
            assert aid in accepted and ch == h['ch'] and ev['index'] == len(tokens[aid])
            assert ev['token'] == h['addr']//64+1+ev['index']
            assert t == h['send'] + math.ceil(64000*(ev['index']+1)/188) + 100
            tokens[aid].append(t)
        else:
            h = actual[aid]
            n = h['bytes']
            assert aid in accepted and ch == h['ch']
            if k == 'cache-hit':
                assert 'path' not in h
                h['path'] = 'cache'
                h['ready'] = t+c['cache_access_ps']
            elif k == 'egress-ready':
                assert h['ready'] <= t
                payload[ch] += n
                entries[ch] += 1
                peak_egress = max(peak_egress, payload[ch])
                h['egress'] = t
            elif k == 'response-issue':
                assert t >= link_end[ch] and t >= h['egress']
                duration = math.ceil(n*1000/188)
                link_end[ch] = t+duration
                link[ch] += duration
                h['send'] = t
            else:
                assert k == 'delivered' and len(tokens[aid]) == n//64 and t == tokens[aid][-1]
                h['delivered'] = t
                for a in range(h['addr'], h['addr']+n, 64):
                    addresses[h['id']].add((a,t))
                accepted.remove(aid)
                admitted[ch] -= 1
                payload[ch] -= n
                entries[ch] -= 1
            assert payload[ch] == ev['egress_bytes'] <= c['egress_bytes']
            assert entries[ch] == ev['egress_entries'] <= c['egress_entries']
    assert not (active or pending or accepted or any(credits.values()) or any(payload.values()))
    assert summary['drained'] and now == summary['elapsed_ps'] == max(ends.values())
    assert len(ends) == len(ranges) == summary['requests']
    assert len(actual) == summary['commands'] == summary['cache_hits'] + len(media)
    assert summary['beats']*64 == summary['useful_bytes'] == sum(n*64 for _,_,n in ranges)
    assert summary['senses'] == len(media) == len(xfer)
    assert summary['peak_qd'] == max_qd
    bounds = [max(x.values()) for x in (bank_load, core_load, link)]
    assert now >= max(bounds)
    latencies.sort()
    def percentile(p):
        return latencies[math.ceil(len(latencies)*p/100)-1]
    return dict(summary, peak_host=peak, peak_device=peak_device, peak_egress_bytes=peak_egress,
                bank_bound_ps=bounds[0], core_bound_ps=bounds[1], return_bound_ps=bounds[2],
                core_wait_ps=stalls, mean_ps=sum(latencies)/len(latencies), p50_ps=percentile(50),
                p95_ps=percentile(95), p99_ps=percentile(99), useful_GBs=summary['useful_bytes']*1000/now,
                order_changes=sum(i!=j for i,j in enumerate(complete_order,1)))


def events(text):
    return [json.loads(line) for line in text.splitlines()]


def test(exe):
    def run(ranges, **kw):
        p = replay(exe, ranges, **kw)
        assert p.returncode == 0, p.stderr
        return analyze(events(p.stdout), ranges)

    burst = dict(mode='burst', burst_cap=1)
    ranges = [(0,0,64), (0,63,1), (2,1,63), (1,62,2), (3,5,10)]
    a = run(ranges, qd=1, mocs=1)
    b = run(ranges, qd=1, mocs=1, **burst)
    assert (a['commands'], b['commands']) == (140,5) and a['senses'] == b['senses'] == 4
    assert a['useful_bytes'] == b['useful_bytes'] and b['elapsed_ps'] < a['elapsed_ps']
    banks = dict(channels=1, dies=2, banks=1, tr_ps=123457, core_bytes_ns=7, **burst)
    shared = run([(0,0,2),(1,0,2)], **banks)
    isolated = run([(0,0,2),(1,0,2)], cores=2, **banks)
    serial = run([(0,0,2),(2,0,2)], **banks)
    assert isolated['elapsed_ps'] < shared['elapsed_ps'] < serial['elapsed_ps']
    assert shared['core_wait_ps'] > 0 == isolated['core_wait_ps']
    assert run([(2*i,0,1) for i in (0,1,0,2,1,0)], qd=1, **banks)['senses'] == 4
    assert run([(0,0,64)]*5, qd=5, egress_entries=1, egress_bytes=4096, **banks)['senses'] == 1
    pressure = [(i,0,64) for i in range(10)]
    assert run(pressure, qd=10, channels=2)['peak_device'] == 256
    assert run(pressure, qd=2, channels=2)['peak_host'] == 64
    assert run([(i,0,1) for i in range(300)], channels=1, qd=300, mocs_supported=512, mocs=512)['peak_device'] == 300
    assert run([(0,0,64),(1,0,1),(2,0,1)], qd=3, **burst)['order_changes'] > 0
    bad = [
        ([(0,0,64)], dict(mode='burst')), ([(0,0,64)], dict(egress_bytes=4095,**burst)),
        ([(0,63,2)], burst), ([(0,0,0)], {}), ([(0,0,1)], dict(tr_ps=0)),
        ([(0,0,1)], dict(core_bytes_ns=0)), ([(0,0,1)], dict(mocs=2)),
        ([(0,0,1)], dict(mocs=512)), ([(0,0,1)], dict(qd=0)), ([(0,0,1)], dict(dies=2,cores=3))]
    for r, kw in bad:
        p = replay(exe, r, **kw)
        assert p.returncode == 1 and not p.stdout and p.stderr.startswith('hbf_detailed_read:')
    print('PASS detailed reads, FIFO, Core contention, payload, QD, MOCS and 10 negative cases')


if __name__ == '__main__':
    test(sys.argv[1])
