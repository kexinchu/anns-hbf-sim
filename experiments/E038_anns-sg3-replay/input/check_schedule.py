"""Independent group-level ANNS replay auditor. Read-only, no simulator imports."""
import argparse
import csv
import hashlib
import io
import json
from math import floor
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
COLUMNS = ('batch group pages admit front publish first last ready start core '
           'done end wait overlap slots live').split()
FEE_COLUMNS = 'rep batch group pages front_ticks pre_ticks free_ticks busy_ticks post_ticks'.split()
BATCHES, QUERIES, SLOT, QD = 16, 1024, 524288, 20000
TICKS_MS, GAP, RX = 3_000_000_000, 3000, 4096


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(data, fields):
    reader = csv.DictReader(io.StringIO(data.decode()))
    require(reader.fieldnames == fields, f'Unexpected header {reader.fieldnames}')
    for i, row in enumerate(reader):
        require(row.keys() == set(fields), f'Wrong size at row {i}')
        values = {k: int(v) for k, v in row.items()}
        require(min(values.values()) >= 0, f'Negative value at row {i}')
        yield SimpleNamespace(**values)


def frozen(rep):
    manifest = json.loads((HERE / 'input-001.json').read_bytes())
    archive = HERE / manifest['archive']
    require(hashlib.sha256(archive.read_bytes()).hexdigest() == manifest['sha256'], 'Package hash')
    with ZipFile(archive) as z:
        contents = {}
        for name in ('raw/fees.csv', 'raw/baseline.json'):
            payload = z.read(name)
            require(hashlib.sha256(payload).hexdigest() == manifest['files'][name], name)
            contents[name] = payload
    bills = [r for r in table(contents['raw/fees.csv'], FEE_COLUMNS) if r.rep == rep]
    require([(r.batch, r.group) for r in bills] == [divmod(i, 2) for i in range(32)], 'Fee order')
    base = json.loads(contents['raw/baseline.json'])[rep]
    require(base['rep'] == rep and base['queries'] == QUERIES, 'Pass mismatch')
    require(sum(r.pages for r in bills) == base['pages'], 'Page count')
    return bills, base


def check_io(groups):
    """Check serial issue and RX constraints without presuming per-page timestamps."""
    # Once the two slots are occupied, each new reservation needs a release.
    releases = sorted(r.end for r in groups)
    previous = None
    for i, r in enumerate(groups):
        name = f'batch {r.batch} group {r.group}'
        earliest = max(r.publish, previous.last + GAP if previous else 0, releases[i-2] if i >= 2 else 0)
        require(r.first >= earliest, f'{name} submitted before publication, port or slot became free')
        if all(p.ready <= earliest for p in groups[:i]):
            require(r.first == earliest, f'{name} unexplained idle issue port')
        require(r.last - r.first >= (r.pages-1)*GAP, f'{name} issue bandwidth')
        require(r.last - r.first >= (r.pages-QD)*RX, f'{name} QD and RX bandwidth')
        require(r.ready >= max(r.last + RX, r.first + r.pages*RX), f'{name} RX bandwidth')
        previous = r
    # Every ACK serializes one 4096-tick page at a 3 TB/s receiver. Also bound
    # cumulative service over every closed subset of [first,ready] envelopes.
    acks = sorted(r.ready for r in groups)
    require(all(b-a >= RX for a, b in zip(acks, acks[1:])), 'Overlapping final ACKs')
    for left in (r.first for r in groups):
        for right in acks:
            if right > left:
                demand = RX * sum(r.pages for r in groups if left <= r.first and r.ready <= right)
                require(demand <= right-left, 'Receiver oversubscribed')
    peak = 0
    for cut, r in enumerate(sorted(groups, key=lambda r: r.end)):
        # A new reservation at the release tick may reuse the just-released
        # slot. Reservations before that tick cannot reuse it.
        earlier = sum(g.first < r.end for g in groups) - cut
        occupied = min(2, sum(g.first <= r.end for g in groups) - cut)
        require(1 <= earlier <= occupied <= 2 and r.slots == occupied, f'Slots at {r.end}')
        peak = max(peak, occupied)
        other = [g for g in groups if g.first <= r.end < g.ready]
        min_live = sum(g.last <= r.end for g in other)
        max_live = sum(min(g.pages, 1+(r.end-g.first)//GAP, (g.ready-r.end+RX-1)//RX) for g in other)
        require(min_live <= r.live <= min(max_live, QD), f'In-flight pages at {r.end}')
        required, possible = 0, 0
        for g in groups:
            window = max(0, min(r.done, g.ready) - max(r.core, g.first))
            required += max(0, g.pages*RX - (g.ready-g.first-window))
            possible += min(g.pages*RX, window)
        require(required <= r.overlap <= min(r.done-r.core, possible), f'RX overlap at {r.core}')
    require(peak == 2 and all(g.ready <= releases[-1] for g in groups), 'Final drain')
    return peak


def check(rep, path):
    bills, base = frozen(rep)
    actual = list(table(path.read_bytes(), COLUMNS))
    groups = sorted(actual, key=lambda r: (r.batch, r.group))
    require([(r.batch, r.group) for r in groups] == [divmod(i, 2) for i in range(32)], 'Group identities')
    for i, (r, f) in enumerate(zip(groups, bills, strict=True)):
        require(r.pages == f.pages, f'Pages at group {i}')
        require((f.pages == SLOT if i % 2 == 0 else 0 < f.pages < SLOT), f'Slot size at group {i}')
    peak = check_io(groups)
    # The GPU chooses a ready group before starting a front end. An early
    # tail becomes eligible when the preceding group of that batch is ready.
    admitted, published, pending = [0, 0], 0, set()
    free_at = 0
    totals = dict(front=0, pre=0, score_free=0, score_penalty=0, post=0, wait=0)
    latencies = []
    for step, row in enumerate(actual):
        def deadline(i):
            return max(groups[i].ready, groups[i-i%2].ready), i

        while published < len(admitted) and not any(deadline(i)[0] <= free_at for i in pending):
            k = published
            front_fee = bills[2*k].front_ticks
            require(front_fee > 0 and bills[2*k+1].front_ticks == 0, f'Front fee at {k}')
            publish = free_at + front_fee
            for i in (2*k, 2*k+1):
                g = groups[i]
                require((g.admit, g.front, g.publish) == (admitted[k], free_at, publish),
                        f'Admission or front end at batch {k}')
                pending.add(i)
            totals['front'] += front_fee
            free_at, published = publish, published + 1
        require(pending, f'No eligible work at {step}')
        i = min(pending, key=deadline)
        require(groups[i] is row, f'GPU priority or group order at {step}, expected {divmod(i, 2)}')
        pending.remove(i)
        bill = bills[i]
        start = max(free_at, deadline(i)[0])
        wait = start - free_at
        core = start + bill.pre_ticks
        free, busy = bill.free_ticks, bill.busy_ticks
        require(0 < free <= busy, f'Invalid score rates at {step}')
        # Mirror positive llround for the archived binary64 slowdown factor.
        penalty = floor((1.0 - free / busy)*row.overlap + 0.5)
        done = core + free + penalty
        end = done + bill.post_ticks
        require((row.wait, row.start, row.core, row.done, row.end) == (wait, start, core, done, end),
                f'GPU timing at {step}, expected {(wait, start, core, done, end)}')
        require(done-core <= busy+1, f'GPU full-overlap limit at {step}')
        totals['wait'] += wait
        totals['pre'] += bill.pre_ticks
        totals['score_free'] += free
        totals['score_penalty'] += penalty
        totals['post'] += bill.post_ticks
        free_at = end
        if row.group == 1:
            latencies.append(end-admitted[row.batch])
            if len(admitted) < BATCHES:
                admitted.append(end)
    require(not pending and len(latencies) == published == BATCHES and actual[-1].live == 0, 'Not drained')
    require(free_at == sum(totals.values()), 'GPU cycle accounting')
    stats = path.with_name('stats.json')
    if stats.exists():
        archived = json.loads(stats.read_bytes())
        expected = dict(rep=rep, pages=base['pages'], wall_ticks=free_at,
                        rx_ticks=base['pages']*RX, peak_slots=peak, drained=True,
                        prefix=0, delivered=base['pages'])
        for key, value in expected.items():
            require(archived[key] == value, f'Group ledger disagrees with {key} in {stats}')
        require(archived['senses'] + archived['cache_hits'] == base['pages'], 'Sense accounting')
        require(max(r.live for r in actual) <= archived['peak_qd'] <= QD, 'Queue depth limit')
    wall_ms = free_at/TICKS_MS
    return dict(rep=rep, groups=len(groups), pages=base['pages'], peak_slots=peak, wall_ticks=free_at,
                wall_ms=wall_ms, qps=QUERIES*1000/wall_ms, mean_ms=mean(latencies)/TICKS_MS,
                p99_ms=max(latencies)/TICKS_MS, useful_GBs=base['useful_B']/wall_ms/1e6,
                returned_GBs=base['pages']*4096/wall_ms/1e6, ticks=totals, stats_checked=stats.exists(),
                groups_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rep', type=int, choices=(0, 1))
    parser.add_argument('groups', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.rep, args.groups), indent=2))
