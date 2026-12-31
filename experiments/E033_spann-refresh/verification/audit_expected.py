"""Reconstruct which physical reads must trigger, without timing simulations."""
from audit import E, V, D, csv, json, np, baseline, phase


def expected(hist, seed, threshold, n, pages, cuts):
    # Same-bank FIFO and a fixed first-in page sequence preserve each
    # block's order across slabs, batches, passes, and the open repetitions.
    initial = phase(seed, threshold) if seed is not None else np.zeros(40000, 'i8')
    assert n % len(hist) == 0
    seen = np.r_[initial[None, :], initial + np.tile(hist, (n // len(hist), 1)).cumsum(0)]
    fired = np.diff(seen // threshold, axis=0)
    assert fired.max() <= 1 and fired.min() >= 0
    events = []
    for b, block in zip(*np.nonzero(fired)):
        slot = b % len(hist)
        lo, hi = cuts[slot:slot+2]
        # The only candidate pages in this erase block are 20,000 apart.
        unit = int(block % 20000)
        first = unit + int(block // 20000) * (256 * 20000)
        possible = first + 20000 * np.arange(256)
        ids = np.searchsorted(pages[lo:hi], possible)
        valid = ids < hi - lo
        valid &= pages[lo + np.minimum(ids, hi-lo-1)] == possible
        assert valid.sum() == hist[slot, block]
        rank = int(threshold - seen[b, block] % threshold)
        p = int(possible[valid][rank-1])
        i = int(ids[valid][rank-1])
        events.append(dict(seed=seed, x=threshold, nb=n, batch=b, index=i, page=p, block=block, die=unit % 64))
    assert len(events) == (seen[-1] // threshold).sum()
    return events


def audit():
    timings, io, hist, meta, times = baseline()
    cfg = json.loads((E / 'configs/grid.json').read_text())
    assert cfg['units'] == 20000 and cfg['die_groups'] == 64 and cfg['pages_per_block'] == 256
    pages = np.memmap(D / 'old.pages.i32','<i4','r')
    cuts = np.r_[meta[:,3], len(pages)].astype('i8')
    events = []
    for x in cfg['thresholds']:
        assert not expected(hist, None, x, 32, pages, cuts)
        print('X', x, 'closed counts per seed, two passes of 16 batches')
        counts = []
        for seed in cfg['seed']:
            e = expected(hist, seed, x, 32, pages, cuts)
            events.extend(e)
            counts.append(len(e))
        print(counts, 'total', sum(counts), 'mean', np.mean(counts))
    for seed in cfg['open_seeds']:
        o = expected(hist, seed, cfg['primary'], cfg['open_batches'], pages, cuts)
        events.extend(o)
        print('open', seed, len(o))
    return events


if __name__ == '__main__':
    events = audit()
    dest = V/'audit_expected.csv'
    if dest.exists():
        assert list(csv.DictReader(dest.open())) == [{k:str(v) for k,v in r.items()} for r in events]
        print('PASS expected trigger identities snapshot')
    else:
        with dest.open('x', newline='') as f:
            wr = csv.DictWriter(f,fieldnames=list(events[0]),lineterminator='\n')
            wr.writeheader()
            wr.writerows(events)
        print('created', dest, 'rows', len(events))
