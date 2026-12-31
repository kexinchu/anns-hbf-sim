"""Offline E039 reference. Derive descriptors from the E036 rank and list directory."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEGACY = ROOT / 'experiments/E038_anns-sg3-replay'
FROZEN = LEGACY / 'results/input-001/raw'
CONTRACT = json.loads((LEGACY / 'input/contract.json').read_text())
G = 524288
H = 111727
TILES = 16384
NBUCKETS = 200
ACTIVE = 64 * (93 + 38)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def checked(root, path):
    meta = json.loads((path.parent.parent / 'run.json').read_text())
    if (meta['status'] != 'completed' or meta['exit_code'] != 0 or
            sha(path) != meta['raw_sha256'][str(path.relative_to(root))]):
        raise ValueError(f'failed source validation for {path}')
    return path


def source(path):
    base = path / 'experiments/E036_locality-service/results'
    data = {}
    for key, name in (('layout', 'design-layout-001/raw/ranges.npz'),
                      ('ranks', 'host-routegemm-002/raw/ranks.npz'),
                      ('answers', 'host-rangescore-001/raw/answers.npz')):
        data[key] = checked(path, base / name)
    for name in ('sq.npz', 'batches.json', 'pages0.u32', 'pages1.u32', 'dest0.u32', 'dest1.u32'):
        data[name] = checked(ROOT, FROZEN / name)
    with np.load(data['layout']) as layout, np.load(data['ranks']) as ranks:
        start = layout['start_slot'].ravel().copy()
        sizes = layout['count'].ravel().copy()
        rank = np.concatenate((ranks['p0'], ranks['p1'])).reshape(32, 64, 224).copy()
    assert start.shape == sizes.shape == (2*H,) and np.all((start >= 0) & (start % 4 == 0))
    assert np.all(sizes >= 0) and np.all(start[:-1] + sizes[:-1] <= start[1:])
    assert (start[-1] + sizes[-1]) <= 37500000
    assert np.all((rank[:, :, :93] >= 0) & (rank[:, :, :93] < H))
    assert (rank.dtype == sizes.dtype == start.dtype == '<i4')
    return data, rank, start, sizes


def directory(rank, start, sizes):
    """The 64-bit owner mask deduplicates list reads, never the scoring pairs."""
    selected = np.column_stack((rank[:, :93], rank[:, :38] + H))
    assert np.all(np.diff(np.sort(selected), axis=1) > 0)
    owners = np.zeros(2 * H, '<u8')
    np.bitwise_or.at(owners, selected, (np.uint64(1) << np.arange(64, dtype='<u8'))[:, None])
    head = np.flatnonzero((owners != 0) & (sizes > 0))
    lengths = (sizes[head] + 3) // 4
    dst = lengths.cumsum() - lengths
    assert len(head) <= ACTIVE and G < lengths.sum() <= 2*G
    src = np.column_stack((start[head] // 4, lengths, head, dst)).astype('<i4')
    return src, owners, int(sizes[head].sum()), int(sizes[selected].sum())


def split(src, part):
    first, length, lists, dst = src.T
    a = np.maximum(dst, part * G)
    z = np.minimum(dst + length, (part + 1) * G)
    lo, hi = first + a - dst, first + z - dst
    count = np.where(a < z, (hi-1)//100 - lo//100 + 1, 0)
    keys = np.repeat(np.arange(len(src)), count)
    tile = lo[keys]//100 + np.arange(len(keys)) - (count.cumsum()-count)[keys]
    start = np.maximum(lo[keys], 100*tile)
    end = np.minimum(hi[keys], 100*tile+100)
    fragments = np.column_stack((start, end-start, lists[keys], a[keys]+start-lo[keys])).astype('<i4')
    assert len(keys) <= TILES and np.all(fragments[:, 1] > 0)
    return fragments, tile % NBUCKETS, keys // 64


def ordinal(key):
    """Occurrence number within a key in current order."""
    order = np.argsort(key, kind='stable')
    start = np.maximum.accumulate(np.where(np.r_[True, np.diff(key[order]) != 0], np.arange(len(order)), 0))
    result = np.empty_like(order)
    result[order] = np.arange(len(order)) - start
    return result


def order(frags, bucket, group, archived=None):
    # Map only ties in *one* (bucket, source // 64) cell. Cross-cell
    # permutations cannot be encoded and are rejected by the exact oracle.
    cell = bucket*256 + group
    if archived is None:
        local = ordinal(cell)
    else:
        perm = np.argsort(archived[:, 3])
        np.testing.assert_array_equal(frags, archived[perm])
        local = ordinal(cell[np.argsort(perm)])[perm]
    assert local.max() < 256
    wave_order = np.lexsort((local, group, bucket))
    wave = np.empty_like(wave_order)
    wave[wave_order] = ordinal(bucket[wave_order])
    assert wave.max() < 512
    ordered = frags[np.lexsort((bucket, wave))]
    if archived is not None:
        np.testing.assert_array_equal(ordered, archived)
    return ordered, local.astype('u1')


def expand(fragments, epoch):
    start, size, _, destination = fragments.T
    offset = size.cumsum()-size
    count = size.sum()
    rng = np.arange(count, dtype='<i4')
    page = rng + np.repeat(start-offset, size)
    dst = rng + np.repeat(destination-offset, size)
    cmd = np.empty((count, 4), '<u4')
    cmd[:, 0], cmd[:, 1], cmd[:, 2], cmd[:, 3] = (page//16)*64, dst, 64 | (page%16), epoch
    return cmd


def run(out, source_tree):
    if not __debug__:
        raise RuntimeError('run without -O')
    out.mkdir()
    data, rank, start, sizes = source(source_tree)
    records = json.loads(data['batches.json'].read_text())
    ties = np.zeros((32, 2, TILES), 'u1')
    audit = []
    with np.load(data['sq.npz']) as sq, np.load(data['answers']) as keys:
        for rep in range(2):
            pages = np.memmap(data[f'pages{rep}.u32'], '<u4', 'r')
            dest = np.memmap(data[f'dest{rep}.u32'], '<u4', 'r')
            offset = hits = pairs_total = 0
            with (out / f'commands{rep}.bin').open('xb') as stream:
                for k in range(16):
                    b = 16*rep+k
                    rec = records[b]
                    src, owners, active, pairs = directory(rank[b], start, sizes)
                    assert (active, pairs) == (rec['active_rows'], rec['pairs'])
                    assert hashlib.sha256(keys[f'plain{b:02}'].tobytes()).hexdigest() == rec['answer_sha']
                    hits += rec['hits']
                    pairs_total += pairs
                    for j in range(2):
                        fragments, bucket, group = split(src, j)
                        archived = sq[f'sq-{b:02}-{j}']
                        frozen, local = order(fragments, bucket, group, archived)
                        stable, natural = order(fragments, bucket, group)
                        ties[b, j, :len(local)] = local
                        epoch = 2*k+j+1
                        cmd = expand(frozen, epoch)
                        aux = expand(stable, epoch)
                        end = offset + len(cmd)
                        np.testing.assert_array_equal(cmd[:, 0]//64*16+(cmd[:, 2]&15), pages[offset:end])
                        np.testing.assert_array_equal(cmd[:, 1], dest[offset:end])
                        landed = np.empty_like(cmd)
                        landed[cmd[:, 1]-j*G] = cmd
                        np.testing.assert_array_equal(landed[:, 1], np.arange(j*G, j*G+len(cmd)))
                        np.testing.assert_array_equal(landed[aux[:, 1]-j*G], aux)
                        cmd.tofile(stream)
                        audit.append(dict(batch=b, part=j, pages=len(cmd), tiles=len(local),
                                          changed_ties=int(np.count_nonzero(local != natural)),
                                          owner_sha=hashlib.sha256(owners.tobytes()).hexdigest()))
                        offset = end
            assert offset == len(pages) == len(dest) == CONTRACT['pages_per_pass']
            assert hits == CONTRACT['hits_per_pass'] and pairs_total == 49491635
    np.savez_compressed(out / 'inputs.npz', start=start, sizes=sizes, rank=rank, ties=ties)
    report = dict(task='T142', role='offline CPU reference only', created=datetime.now(timezone.utc).isoformat(),
                  source_sha256={str(path): sha(path) for path in data.values()},
                  code=sha(Path(__file__)), groups=audit,
                  outputs={p.name: sha(p) for p in sorted(out.iterdir())})
    (out / 'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['outputs']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--source-tree', type=Path, default=Path(CONTRACT['source_tree']))
    a = p.parse_args()
    run(a.out, a.source_tree)
