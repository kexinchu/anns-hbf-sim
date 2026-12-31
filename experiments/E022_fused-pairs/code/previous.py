"""T059 supplemental. Immutable posting records for an ascending physical list index."""
import numpy as np

ROW_BITS = 25
HEAD_BITS = 17
NROWS = 30_000_000
MASK_HEAD = (1 << HEAD_BITS)-1
MASK_ROW = (1 << ROW_BITS)-1


def build(sorted_cpu, off):
    """Pack position and up to two earlier 1-based heads into each uint64.

    Each list must be strictly increasing. Lower-numbered heads take priority
    among the active lists for one query, regardless of the search rank.
    The intermediate history retains three heads so a fourth is rejected.
    No cache or device memory is used.
    """
    src = np.asarray(sorted_cpu)
    edges = np.asarray(off)
    if (src.ndim != 1 or edges.ndim != 1 or src.dtype.kind not in 'iu'
            or edges.dtype.kind not in 'iu' or not len(edges) or edges[0] != 0
            or edges[-1] != len(src) or len(edges)-1 > MASK_HEAD
            or np.any(edges[1:] < edges[:-1])):
        raise ValueError('invalid integer rows, head count or list offsets')
    history = np.zeros(NROWS, dtype='<u8')
    packed = np.empty(len(src), dtype='<u8')
    for h, (a, z) in enumerate(zip(edges[:-1], edges[1:])):
        if a == z:
            continue
        pos = src[a:z]
        if pos[0] < 0 or pos[-1] >= NROWS or np.any(pos[1:] <= pos[:-1]):
            raise ValueError(f'head {h} has invalid, repeated or unsorted rows')
        prev = history[pos]
        if prev.max() >= 1 << (HEAD_BITS*2):
            raise ValueError(f'head {h} contains a fourth occurrence')
        packed[a:z] = (prev << ROW_BITS) | pos.astype('<u8')
        history[pos] = (prev << HEAD_BITS) | (h+1)
    return packed


def verify():
    """Check the static rule without reading any vector images or writing an index."""
    import csv
    from hashlib import sha256
    from pathlib import Path
    import sys
    here = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(here/'analysis'))
    import pairs
    with np.load(pairs.DB/'directory.npz') as db:
        off = db['record_offsets'].astype('<i4')
    ids = np.memmap(pairs.DB/'posting_ids.i32','<i4','r')
    slots = pairs.physical_slots(ids, off)
    positions = slots[ids]
    del slots
    for a, z in zip(off[:-1],off[1:]):
        positions[a:z].sort()
    packed = build(positions, off)
    assert packed.dtype == np.uint64 and packed.flags.c_contiguous
    print('packed bytes',packed.nbytes,'sha256',sha256(packed).hexdigest(), flush=True)
    del positions
    with np.load(pairs.DB/'staged/p35.npz') as f:
        heads, active = f['selected_heads'], f['active']
    with np.load(pairs.TRACE/'trace.npz') as trace:
        d = {k:v.astype('i8') for k,v in zip(trace['columns'],trace['data'].T)}
    with (here/'analysis/pairs.csv').open() as f:
        truth = {(int(r['i']),int(r['j'])):r for r in csv.DictReader(f)}
    pages = np.memmap(pairs.TRACE/'pages.i32','<i4','r')
    lookup = np.zeros(NROWS//4,'<i4')
    selected = np.zeros(MASK_HEAD+1, bool)
    checked = total = kept = 0
    for i in sorted({i for i,j in truth}):
        lo = int(d['rep'][i])*1024+int(d['lo'][i])
        at = int(d['offset'][i])
        pg = pages[at:at+d['n'][i]]
        lookup[pg] = np.arange(len(pg),dtype='<i4')
        owners = np.zeros(4*len(pg), '<u8')
        hashes = [sha256(),sha256()]
        for q in range(64):
            h = heads[lo+q, active[lo+q]].astype('i4')
            assert len(np.unique(h)) == len(h)
            selected[h+1] = True
            records = np.concatenate([packed[off[v]:off[v+1]] for v in h])
            use = ~(selected[(records >> 25) & MASK_HEAD] | selected[(records >> 42) & MASK_HEAD])
            selected[h+1] = False
            total += len(records)
            pos = np.sort(records[use] & MASK_ROW)
            kept += len(pos)
            assert np.all(pos[1:] > pos[:-1])
            slots = lookup[pos >> 2]
            assert np.array_equal(pg[slots], pos >> 2)
            owners[(slots.astype('<u8') << 2) | (pos & 3)] |= np.uint64(1 << q)
            cut = pos.searchsorted(pg[pairs.CAP]*4)
            for j, part in enumerate((pos[:cut],pos[cut:])):
                hashes[j].update((np.uint64(q << 32) | part).astype('<u8',copy=False))
        for j in (0,1):
            ref=truth[i,j]
            segment=owners[j*4*pairs.CAP:(j+1)*4*pairs.CAP]
            assert hashes[j].hexdigest() == ref['pairs_sha']
            assert sha256(segment).hexdigest() == ref['owners_sha']
            checked += 1
    assert (checked,total,kept) == (64,80870579,71473003)
    print('PASS',checked,'segments',total,'postings',kept,'pairs')


if __name__ == '__main__':
    verify()
