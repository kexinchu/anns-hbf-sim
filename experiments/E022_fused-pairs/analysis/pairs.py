"""T059. Compute the B64 pair oracle from frozen lists and the physical 30M layout.

No imports from GPU or replay code. Uses only original postings and active heads
to construct the two hashes. Checks every referenced row and cross-checks
previous independently constructed E020 per-slot owners before writing output.
"""
import argparse
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DB = ROOT / 'build/tier30/spann'
EXP = ROOT / 'experiments'
TRACE = EXP / 'E016_batch-flow/results/gpu-001/raw'
OLD = EXP / 'E020_return-path/results/owners-001/raw'
FIX = EXP / 'E004_single-copy-layout/results/layout-001/raw/input-sha256.json'
N = 30_000_000
CAP = 524_288


def pin(path, known):
    with path.open('rb') as f:
        assert file_digest(f, 'sha256').hexdigest() == known[str(path.relative_to(ROOT))], path


def physical_slots(ids, edges):
    # Stable lexicographic sort of the three posting owners, missing owners last.
    signature = np.full(N, (1 << 51)-1, dtype='<u8')
    for h in range(len(edges)-2, -1, -1):
        group = ids[edges[h]:edges[h+1]]
        signature[group] = (signature[group] >> 17) | (h << 34)
    by_slot = signature.argsort(kind='stable').astype('<i4')
    slots = np.empty(N, '<i4')
    slots[by_slot] = np.arange(N, dtype='<i4')
    assert sha256(slots).hexdigest() == json.loads(FIX.read_text())['tuple-slot']
    return slots


def process(i, pg, ranks, active, ids, edges, slots, lookup, known, head_ids):
    assert CAP < len(pg) <= 2*CAP and np.all(pg[1:] > pg[:-1])
    cutoff = pg[CAP]*4
    lookup[pg] = np.arange(len(pg), dtype='<i4')
    owners = np.zeros(4*len(pg), '<u8')
    freq = np.zeros((2, 4), dtype='<i8')
    digests = [sha256(), sha256()]
    queries = []
    for q, (r, selected) in enumerate(zip(ranks, active)):
        # Sort all posting copies of this query before any truncation or dedup.
        requested = np.concatenate([ids[edges[h]:edges[h+1]] for h in r[selected]])
        pos = np.sort(slots[requested])
        first = np.flatnonzero(np.r_[True, pos[1:] != pos[:-1]])
        m = np.diff(np.r_[first, len(pos)])
        uniq = pos[first]
        assert 1 <= m.min() <= m.max() <= 3
        # Head scores (including the initial ten) are produced separately by
        # routing. Check that none of them also occur in this query's postings.
        head_pos = slots[head_ids[r]]
        assert not np.any(uniq[np.minimum(uniq.searchsorted(head_pos),len(uniq)-1)] == head_pos)
        page = lookup[uniq >> 2]
        assert np.array_equal(pg[page], uniq >> 2)
        # Safe because each index is now unique within this query.
        owners[(page << 2) | (uniq & 3)] |= np.uint64(1 << q)
        # Local query order is ascending. The low bits are physical positions,
        # never page slot ranks. Hash one complete segment at a time per query.
        cut = uniq.searchsorted(cutoff)
        for j, block in enumerate((slice(None, cut), slice(cut, None))):
            packed = (np.uint64(q << 32) | uniq[block].astype('<u8'))
            digests[j].update(packed)
            freq[j] += np.bincount(m[block], minlength=4)
        queries.append(dict(i=i,q=q,records=len(pos),pairs=len(uniq),duplicates=len(pos)-len(uniq),
                            doubled=int((m==2).sum()),tripled=int((m==3).sum())))
    # E020 bits were computed by logical record scatter. They are only used
    # after generating the oracle from source lists.
    prev = OLD / f'{i}.owners.u64'
    pin(prev, known)
    assert np.array_equal(owners, np.fromfile(prev, '<u8'))
    assert np.all(np.any(owners.reshape(-1, 4), axis=1))
    slabs = []
    for j in (0, 1):
        bits = owners[4*CAP*j:4*CAP*(j+1)]
        counts = np.bitwise_count(bits)
        records = int(freq[j] @ np.arange(4))
        pairs = int(freq[j].sum())
        assert pairs == int(counts.sum())
        slabs.append(dict(i=i,j=j,records=records,pairs=pairs,distinct=int(np.count_nonzero(bits)),
                          owners_sha=sha256(bits).hexdigest(),pairs_sha=digests[j].hexdigest(),
                          pages=len(bits)//4,once=int(freq[j,1]),twice=int(freq[j,2]),
                          thrice=int(freq[j,3]),shared=int((counts>1).sum()),
                          max_queries=int(counts.max())))
    return slabs, queries


def main(dest):
    known = json.loads((OLD.parent/'run.json').read_text())['raw_sha256']
    pin(OLD/'summary.json', known)
    old = json.loads((OLD/'summary.json').read_text())
    for path in (DB/'posting_ids.i32',DB/'directory.npz',DB/'staged/p35.npz',
                 TRACE/'trace.npz',TRACE/'pages.i32'):
        pin(path, old['inputs'])
    ids = np.memmap(DB/'posting_ids.i32', '<i4', 'r')
    with np.load(DB/'directory.npz') as directory:
        edges, head_ids = directory['record_offsets'], directory['heads']
    assert edges[0] == 0 and edges[-1] == len(ids)
    slots = physical_slots(ids, edges)
    with np.load(DB/'staged/p35.npz') as fixed:
        heads, mask = fixed['selected_heads'], fixed['active']
    with np.load(TRACE/'trace.npz') as trace:
        d = {k:v.astype('i8') for k,v in zip(trace['columns'], trace['data'].T)}
    pg = np.memmap(TRACE/'pages.i32', '<i4', 'r')
    lookup = np.zeros(N//4, '<i4')
    rows, queries = [], []
    seen = set()
    for batch in old['batches']:
        i = batch['i']
        assert d['b'][i]==64 and d['split'][i]==0
        start = int(d['rep'][i])*1024+int(d['lo'][i])
        assert start not in seen
        seen.add(start)
        at = int(d['offset'][i])
        pages = pg[at:at+int(d['n'][i])]
        assert sha256(pages).hexdigest() == batch['page_sha256']
        sub, qrows = process(i, pages, heads[start:start+64], mask[start:start+64],
                             ids, edges, slots, lookup, known, head_ids)
        for k in ('records','pairs','distinct'):
            assert sum(r[k] for r in sub) == batch[k]
        rows += sub
        queries += qrows
    assert seen == set(range(0,2048,64))
    sums = {k:sum(r[k] for r in rows) for k in ('records','pairs','distinct','once','twice','thrice','shared')}
    assert (sums['records'],sums['pairs'],sums['distinct']) == (80870579,71473003,68008274)
    print('CPU',platform.python_version(),np.__version__,len(rows),'segments',sums)
    for name, data in [('pairs.csv',rows),('pairs_queries.csv',queries)]:
        if dest is not None:
            path=dest/name
            with path.open('x',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        else:
            with (HERE/name).open() as f:
                expected=[{k:str(v) for k,v in row.items()} for row in data]
                assert list(csv.DictReader(f)) == expected
                print('PASS',name)
    for name, data in [('first_slab',rows[::2]), ('last_slab',rows[1::2]),
                       ('pass_0',rows[:32]), ('pass_1',rows[32:]),
                       ('all_slabs', rows), ('all_queries',queries)]:
        records = np.array([x['records'] for x in data])
        pairs = np.array([x['pairs'] for x in data])
        rate = (1-pairs/records)*100
        print(name, records.sum(), pairs.sum(), 'weighted %', (1-pairs.sum()/records.sum())*100,
              'min/p10/p50/p90/max %',np.percentile(rate,[0,10,50,90,100]),'zero',int((rate==0).sum()))
    print('max owners per row',max(x['max_queries'] for x in rows))
    print('PASS E004 tuple ordering, E016 page rows, E020 owners, multiplicities, disjoint heads')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write-to',type=Path,help='fresh destination, default verifies existing CSVs')
    main(parser.parse_args().write_to)
