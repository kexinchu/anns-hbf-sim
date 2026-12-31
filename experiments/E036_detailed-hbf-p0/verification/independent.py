"""T126 event-level oracle. Standard library only, no imports from simulator or production analysis."""
from collections import Counter, defaultdict
from pathlib import Path
from struct import iter_unpack


def check(condition, reason):
    if not condition:
        raise AssertionError(reason)


def ceil_div(n, d):
    return -(-n // d)


def frozen_prefix(root, n):
    """Compare the GPU wire prefix with a separate pre-SQ page and lane mask archive."""
    gpu = root / 'experiments/E032_ocp-bank-submit/results/scores-bounded-001/raw/commands.bin'
    base = root / 'experiments/E025_shared-page/results/gpu-001/raw'

    def read(path, size):
        with path.open('rb') as source:
            data = source.read(size)
        check(len(data) == size, 'truncated frozen input')
        return data

    wire = read(gpu, n * 8)
    pages = read(base / 'old.pages.i32', n * 4)
    masks = read(base / 'masks.u8', n)
    result = []
    for (x, z), (page,), mask in zip(iter_unpack('<II', wire), iter_unpack('<i', pages), masks, strict=True):
        lanes = [j for j in range(4) if mask & (1 << j)]
        check(1 <= mask <= 15 and 0 <= page < 7500000, 'invalid base mask or page')
        source = page, min(lanes) * 16, (max(lanes) - min(lanes) + 1) * 16
        decoded = (x >> 6) * 16 + (z & 15), x & 63, (z >> 4) * 16
        check(decoded == source, f'E025/E032 disagreement {source}, {decoded}')
        result.append(source)
    return result


def audit(rows, trace, expected):
    """Reconstruct allocations and clocks independently from ordered device/host events."""
    cfg, total = rows[0], rows[-1]
    check(cfg['kind'] == 'config' and total['kind'] == 'summary', 'truncated log')
    for field, value in expected.items():
        check(cfg[field] == value, f'ignored {field}={value}')
    channels, dies, banks = cfg['channels'], cfg['dies'], cfg['banks']
    cores, tr, rate = cfg['cores'], cfg['tr_ps'], cfg['core_bytes_ns']
    cap, qd, mode = cfg['mocs'], cfg['qd'], cfg['mode']
    supported = cfg['mocs_supported']
    legal = {1, 256, 512, 1024, 2048, 4096, 8192, 16384}
    check(cap in legal and supported in legal and cap <= supported, 'invalid MOCS')
    check(mode == 'split' or mode == 'burst' and cfg['burst_cap'], 'burst capability')
    check(min(dies, banks, cores, tr, rate, qd) > 0 and cores <= dies, 'invalid topology')
    check(cfg['link_bytes_ns'] == 188 and cfg['response_fixed_ps'] == 100, 'link profile')
    check(cfg['request_ps'] == 163 and cfg['core_propagation_ps'] == 0 and cfg['cache_access_ps'] == 100,
          'unexpected fixed latency')
    check(cfg['physical_banks'] == channels * dies * banks and cfg['pages_per_block'] == 256, 'geometry')
    bus_ps = ceil_div(4096000, rate)

    def physical(page):
        local, ch = divmod(page, channels)
        layer, bank = divmod(local, banks)
        row, die = divmod(layer, dies)
        return ch, die, bank, row // 256, row % 256

    def fields(row, names):
        return tuple(row[k] for k in names.split())

    parents, submitted, done, parent_axes = {}, [], set(), defaultdict(set)
    parent_tail = {}
    needed, handles = {}, {}
    command_ids, allocated = set(), set()
    stage, beats, handoff_time, accept_time = {}, Counter(), {}, {}
    media_ready, beat_ready, last_sent, source_ready, last_miss = {}, {}, {}, {}, {}
    active, accepted, egress, entries = (Counter() for _ in range(4))
    high, totals = Counter(), Counter()
    sense, bank_owner, bus_end, release, sense_source = {}, {}, Counter(), {}, {}
    bank_count, bus_count, link_cost = Counter(), Counter(), Counter()
    previous_send, link_end, seen, serviced = {}, Counter(), set(), set()
    now, peak_banks, peak_all, peak_qd, peak_entry = 0, 0, 0, 0, 0
    for number, row in enumerate(rows[1:-1], 2):
        kind, tick = row['kind'], row['at_ps']
        why = f'line {number} {kind}'
        check(type(tick) is int and now <= tick, f'{why}: time goes backwards')
        now = tick
        req, aid, ch, ticket = (row.get(k) for k in ('id', 'attempt', 'ch', 'ticket'))
        if kind == 'submit':
            page, first, count = fields(row, 'page first64 count64')
            check(req not in parents and 0 <= first < first + count <= 64, f'{why}: parent')
            submitted.append((page, first, count))
            parents[req] = page
            start = page * 4096 + first * 64
            needed[req] = set(range(start, start + count * 64, 64))
            peak_qd = max(peak_qd, len(parents) - len(done))
            check(peak_qd <= qd, f'{why}: page QD exceeded')
        elif kind == 'complete':
            check(req not in done and not needed[req] and now == parent_tail[req], f'{why}: early/duplicate completion')
            done.add(req)
        elif kind == 'sector':
            addr, token = fields(row, 'addr token')
            check(addr in needed[req] and token == addr // 64 + 1, f'{why}: missing/corrupt sector')
            check((req, addr) in beat_ready and beat_ready[req, addr] <= now, f'{why}: sector before beat')
            check((req, addr) in last_sent and last_sent[req, addr] == now, f'{why}: sector before delivery')
            needed[req].remove(addr)
            parent_tail[req] = now
        elif kind in ('sense-issue', 'sense-media-finish', 'sense-finish'):
            pos = fields(row, 'ch die bank block row')
            bank = pos[:3]
            key = (ch, ticket)
            check(physical(parents[handles[aid][0]]) == pos, f'{why}: NAND location')
            if kind == 'sense-issue':
                check(key not in sense and bank not in bank_owner, f'{why}: same-bank overlap')
                check(aid not in serviced and stage[aid] == 'accepted', f'{why}: sense without acceptance')
                check(accept_time[aid] > last_miss.get(bank, 0), f'{why}: reordered misses within bank')
                last_miss[bank] = accept_time[aid]
                serviced.add(aid)
                sense_source[key] = aid
                sense[key] = pos, now
                bank_owner[bank] = key
                bank_count[bank] += 1
                peak_banks = max(peak_banks, len(bank_owner))
            else:
                check(bank_owner[bank] == key and sense_source[key] == aid and sense[key][0] == pos,
                      f'{why}: unrelated completion')
                if kind == 'sense-media-finish':
                    check(now == sense[key][1] + tr and key not in media_ready, f'{why}: tR')
                    media_ready[key] = now
                else:
                    check(release[key] == now, f'{why}: bank released before/after Core')
                    seen.add(parents[handles[aid][0]])
                    source_ready[aid] = now
                    del bank_owner[bank]
        elif kind == 'core':
            key = ch, ticket
            pos, _ = sense[key]
            pair = ch, pos[1] % cores
            start, end, size = fields(row, 'start_ps end_ps bytes')
            check(key not in release and media_ready[key] == now, f'{why}: Core before media')
            check(row['bus'] == pair[1] and size == 4096, f'{why}: Core lane/bytes')
            check(start == max(now, bus_end[pair]) and end == start + bus_ps, f'{why}: Core timing/overlap')
            bus_count[pair] += 1
            bus_end[pair] = release[key] = end
        elif kind == 'handoff':
            cmd, axis, addr, size = fields(row, 'cmd axi addr bytes')
            check(req not in done and aid not in handles and cmd not in command_ids, f'{why}: duplicate identity')
            check(0 <= axis < 16384 and (ch, axis) not in allocated, f'{why}: AXI ID reuse')
            check(axis not in parent_axes[req], f'{why}: same-page AXI ID reuse')
            check(ch == parents[req] % channels, f'{why}: routing')
            check(size == (64 if mode == 'split' else len(needed[req]) * 64), f'{why}: command shape')
            check(size > 0 and set(range(addr, addr + size, 64)) <= needed[req], f'{why}: wrong range')
            parent_axes[req].add(axis)
            command_ids.add(cmd)
            allocated.add((ch, axis))
            handles[aid] = fields(row, 'id cmd ch axi addr bytes')
            stage[aid] = kind
            check(ch not in previous_send or now - previous_send[ch] >= ceil_div(16000, 256),
                  f'{why}: request link overlap')
            handoff_time[aid] = previous_send[ch] = now
            active[ch] += 1
            check(active[ch] <= cap, f'{why}: host window exceeded')
            high['host'] = max(high['host'], active[ch])
            peak_all = max(peak_all, sum(active.values()))
        else:
            check(aid in handles, f'{why}: unknown event or missing handoff')
            parent, cmd, channel, axis, addr, size = handles[aid]
            check(channel == ch, f'{why}: channel')
            if kind in ('accepted', 'response'):
                check(fields(row, 'id cmd ch axi addr bytes') == handles[aid], f'{why}: command changed')
            if kind == 'accepted':
                check(stage[aid] == 'handoff' and now >= handoff_time[aid] + ceil_div(16000, 256) + 100,
                      f'{why}: request latency')
                accepted[ch] += 1
                check(accepted[ch] <= cap, f'{why}: device MOCS exceeded')
                high['accepted'] = max(high['accepted'], accepted[ch])
                accept_time[aid] = number
            elif kind == 'cache-hit':
                check(stage[aid] == 'accepted' and aid not in serviced and parents[parent] in seen,
                      f'{why}: false cache hit')
                totals['cache_hits'] += 1
                serviced.add(aid)
                source_ready[aid] = now + 100
            elif kind == 'egress-ready':
                check(stage[aid] in ('accepted', 'cache-hit') and aid in serviced, f'{why}: no source')
                check(aid in source_ready and now >= source_ready[aid], f'{why}: egress before data')
                egress[ch] += size
                entries[ch] += 1
                high['egress'] = max(high['egress'], egress[ch])
                peak_entry = max(peak_entry, entries[ch])
                check(egress[ch] <= cfg['egress_bytes'] and entries[ch] <= cfg['egress_entries'],
                      f'{why}: egress reservation')
            elif kind == 'response-issue':
                check(stage[aid] == 'egress-ready' and now >= link_end[ch], f'{why}: response link overlap')
                cost = ceil_div(size * 1000, 188)
                link_end[ch] = now + cost
                link_cost[ch] += cost
                totals['bytes'] += size
                handoff_time[aid] = now
            elif kind == 'beat':
                index, token = fields(row, 'index token')
                check(stage[aid] in ('response-issue', 'beat') and beats[aid] == index < size // 64, f'{why}: beat order')
                check(now == handoff_time[aid] + ceil_div((index + 1) * 64000, 188) + 100, f'{why}: beat time')
                offset = addr + 64 * index
                check(token == offset // 64 + 1 and (parent, offset) not in beat_ready, f'{why}: beat data')
                beat_ready[parent, offset] = now
                beats[aid] += 1
            elif kind == 'delivered':
                check(stage[aid] == 'beat' and beats[aid] == size // 64 and
                      now == beat_ready[parent, addr + size - 64], f'{why}: early release')
                for offset in range(addr, addr + size, 64):
                    last_sent[parent, offset] = now
                active[ch] -= 1
                accepted[ch] -= 1
                egress[ch] -= size
                entries[ch] -= 1
                allocated.remove((ch, axis))
            elif kind == 'response':
                check(stage[aid] == 'delivered' and now == last_sent[parent, addr], f'{why}: host response')
            else:
                raise AssertionError(f'{why}: unexpected event')
            if kind in ('cache-hit', 'egress-ready', 'response-issue', 'delivered'):
                check(row['egress_bytes'] == egress[ch], f'{why}: egress byte ledger')
                check(row['egress_entries'] == entries[ch], f'{why}: egress entry ledger')
            stage[aid] = kind
    check(submitted == trace, 'changed request sequence or range')
    sectors = sum(count for _, _, count in trace)
    commands = sectors if mode == 'split' else len(trace)
    check(len(handles) == commands and set(stage.values()) == {'response'}, 'command count/drain')
    check(len(seen) == len(set(parents.values())) and len(serviced) == commands, 'unserved page')
    check(not bank_owner and not allocated and done == set(parents), 'leaked bank, command or parent')
    check(all(not any(x.values()) for x in (active, accepted, egress, entries)), 'leaked credit')
    check(total['requests'] == len(trace) and total['commands'] == commands and
          total['senses'] == len(sense) and total['cache_hits'] == totals['cache_hits'], 'summary events')
    check(total['useful_bytes'] == totals['bytes'] == sectors * 64, 'summary bytes')
    check(total['beats'] == sectors and total['peak_qd'] == peak_qd == min(qd,len(trace)), 'summary beats/QD')
    check(total['drained'] and total['elapsed_ps'] == now, 'summary time/drain')
    bounds = max(bank_count.values()) * tr, max(bus_count.values()) * bus_ps, max(link_cost.values())
    check(now >= max(bounds), 'violated independent utilization bound')
    return dict(elapsed_ps=now, senses=len(sense), commands=commands, hits=totals['cache_hits'], bytes=totals['bytes'],
                peak_qd=peak_qd, peak_banks=peak_banks, peak_host=high['host'], peak_all=peak_all,
                peak_accepted=high['accepted'], peak_entries=peak_entry, peak_egress=high['egress'],
                bounds_ps=bounds)
