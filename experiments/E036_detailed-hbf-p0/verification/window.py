"""Independent one-pass audit of archived, unique cold E032 prefix windows."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from exercise import HERE, ROOT, sha, write_json
from independent import check, ceil_div, frozen_prefix


def inspect(run_name):
    folder = HERE.parent / 'results' / run_name
    record = json.loads((folder/'run.json').read_text())
    raw = folder/'raw'
    check(record['exit_code'] == 0, 'failed capture')
    hashes = record['raw_sha256']
    check(all(sha(raw/k) == v for k, v in hashes.items()), 'archive changed')
    cfg = json.loads((raw/'config.json').read_text())
    trace = [tuple(map(int, s.split())) for s in (raw/'input.tsv').read_text().splitlines()]
    check(trace == frozen_prefix(ROOT, len(trace)), 'different GPU or original page mask prefix')
    check(len({p for p, _, _ in trace}) == len(trace) == cfg['qd'], 'requires a unique cold window')
    n, cap, split = len(trace), cfg['mocs'], cfg['mode'] == 'split'
    check(cfg['channels'] == 16 and cfg['cores'] == 1 and cfg['dies'] == 4 and cfg['banks'] == 16,
          'unexpected address mapping')
    check(cfg['tr_ps'] == 20000000 and cfg['core_bytes_ns'] == 16, 'unexpected media profile')
    slots = [[0] * 16 for _ in range(7)]
    accepted, high, requests, senses, egress, links, buses = slots
    names = Counter()
    parent_masks = [((1 << k) - 1) << a for _, a, k in trace]
    sent, returned, consumed = [[0]*n for _ in range(3)]
    live, reserved, issued, ready, busy, ids, done = {}, {}, {}, set(), {}, set(), set()
    init_pages, bank_load = {}, Counter()
    now = peak = outstanding = 0
    last = None
    with gzip.open(raw/'events.jsonl.gz', 'rt', encoding='ascii') as stream:
        for line in stream:
            r = json.loads(line)
            k = r['kind']
            names[k] += 1
            if k == 'summary':
                last = r
                continue
            if k == 'config':
                check(all(r[key] == value for key, value in cfg.items()), 'CLI/profile mismatch')
                config = r
                continue
            if r['at_ps'] < now or last is not None:
                raise AssertionError('backwards time or data following summary')
            now = r['at_ps']
            if k == 'submit':
                j = r['id'] - 1
                p, f, width = trace[j]
                check(j + 1 == names[k] and now == 0 and
                      (r['page'], r['first64'], r['count64']) == (p, f, width), 'submission')
                bank_load[p % 1024] += 1
                base = p // (1024 * 256), p % 1024
                init_pages[base] = max(init_pages.get(base, 0), (p // 1024) % 256 + 1)
                continue
            if k == 'complete':
                j = r['id'] - 1
                check(j not in done and sent[j] == returned[j] == consumed[j] == parent_masks[j], 'early completion')
                done.add(j)
                continue
            if k == 'sector':
                j = r['id'] - 1
                address = r['addr']
                bit = 1 << ((address >> 6) & 63)
                check(address // 4096 == trace[j][0] and not address % 64 and r['token'] == 1 + address // 64
                      and returned[j] & bit and not consumed[j] & bit, 'corrupt or duplicate consumer sector')
                consumed[j] |= bit
                continue
            ch = r['ch']
            if k == 'core':
                bank, at = issued[r['ticket']]
                check(bank % 16 == ch and now == at + 20000000 and r['bytes'] == 4096 and r['bus'] == 0,
                      'NAND-to-Core causality')
                check(r['start_ps'] == max(buses[ch], now) and r['end_ps'] == r['start_ps'] + 256000, 'Core service')
                buses[ch] = r['end_ps']
                busy[bank] = r['end_ps']
                continue
            aid = r['attempt']
            if k == 'handoff':
                j = r['id'] - 1
                p, first, width = trace[j]
                addr, size, axis = r['addr'], r['bytes'], r['axi']
                mask = ((1 << (size // 64)) - 1) << ((addr // 64) % 64)
                check(ch == p % 16 and addr // 4096 == p and size == (64 if split else 64 * width)
                      and not addr % 64 and not sent[j] & mask and sent[j] | mask == (sent[j] | mask) & parent_masks[j],
                      'invalid handoff mapping')
                check(aid not in live and (ch, axis) not in ids and 0 <= axis < 16384, 'ID reuse')
                ids.add((ch, axis))
                requests[ch] += 1
                check(requests[ch] <= cap, 'host credit exceeded')
                sent[j] |= mask
                live[aid] = [j, addr, size, mask, axis, r['cmd'], k, 0, now]
                continue
            item = live[aid]
            j, addr, size, mask, axis, cmd, state, index, sent_at = item
            p = trace[j][0]
            check(ch == p % 16, 'wrong channel')
            if k in ('accepted', 'response'):
                check((r['id'], r['cmd'], r['axi'], r['addr'], r['bytes']) == (j+1, cmd, axis, addr, size), 'command drift')
            if k == 'accepted':
                check(state == 'handoff' and now >= sent_at + 163, 'accept order')
                outstanding += 1
                peak = max(peak, outstanding)
                accepted[ch] += 1
                high[ch] = max(high[ch], accepted[ch])
                check(accepted[ch] <= cap, 'device credit exceeded')
            elif k.startswith('sense-'):
                bank = p % 1024
                ticket = r['ticket']
                check((r['die'], r['bank'], r['block'], r['row']) ==
                      (p // 256 % 4, p // 16 % 16, p // 262144, p // 1024 % 256), 'wrong NAND mapping')
                if k == 'sense-issue':
                    check(state == 'accepted' and bank not in busy and ticket not in issued and p not in ready, 'bank conflict')
                    senses[ch] += 1
                    issued[ticket] = bank, now
                    busy[bank] = None
                elif k == 'sense-media-finish':
                    check(state == 'sense-issue' and issued[ticket] == (bank, now - 20000000), 'tR')
                else:
                    check(state == 'sense-media-finish' and busy.pop(bank) == now, 'early bank release')
                    del issued[ticket]
                    ready.add(p)
            elif k == 'cache-hit':
                check(state == 'accepted' and p in ready, 'false cache hit')
            elif k == 'egress-ready':
                check(state in ('sense-finish', 'cache-hit') and p in ready, 'response without data')
                egress[ch] += size
                check(egress[ch] <= cfg['egress_bytes'] and egress[ch] == r['egress_bytes'], 'egress reservation')
            elif k == 'response-issue':
                check(state == 'egress-ready' and now >= links[ch], 'overlapping responses')
                links[ch] = now + ceil_div(size*1000, 188)
                reserved[aid] = now
            elif k == 'beat':
                check(state in ('response-issue', 'beat') and index == r['index'] < size // 64 and
                      r['token'] == addr // 64 + index + 1 and now == reserved[aid] + ceil_div((index+1)*64000,188) + 100,
                      'wire beat timing or content')
                item[7] += 1
            elif k == 'delivered':
                check(state == 'beat' and index * 64 == size and now == reserved.pop(aid) + ceil_div(size*1000,188)+100,
                      'premature delivery')
                returned[j] |= mask
                accepted[ch] -= 1
                outstanding -= 1
                egress[ch] -= size
                check(egress[ch] == r['egress_bytes'], 'egress release')
            elif k == 'response':
                check(state == 'delivered', 'missing response')
                requests[ch] -= 1
                ids.remove((ch, axis))
                del live[aid]
            else:
                raise AssertionError(k)
            item[6] = k
    count = sum(width for _, _, width in trace)
    commands = count if split else n
    check(not any(accepted+requests+egress) and not (live or reserved or issued or ids or busy), 'undrained')
    check(len(ready) == n == len(done) == names['submit'] == names['core'] == names['sense-issue'], 'cold page count')
    check(names['sector'] == names['beat'] == count and names['accepted'] == names['response'] == commands,
          'wrong command/sector count')
    check(names['config'] == names['summary'] == 1 and last['elapsed_ps'] == now and last['drained'] == 1
          and last['useful_bytes'] == count*64 and last['commands'] == commands, 'summary')
    check(sum(init_pages.values()) == config['initialized_pages'], 'initialized block prefix count')
    lower = max(bank_load.values()) * 20000000, max(senses) * 256000
    check(now >= max(lower), 'resource lower bound')
    return dict(run=run_name, hashes=hashes, duration_ps=now, n=n, sectors=count, commands=commands,
                mocs=cap, channel_peak=high, global_peak=peak, media_core_lower_bound_ps=lower,
                hottest_bank=max(bank_load.values()), events=dict(names), initialized_pages=sum(init_pages.values()))


if __name__ == '__main__':
    for run in sys.argv[1:]:
        result = inspect(run)
        write_json(HERE/(run + '.json'), result)
        print(run, result['duration_ps'], result['global_peak'], result['channel_peak'], flush=True)
