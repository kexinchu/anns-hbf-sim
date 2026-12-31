"""Score real LAION records through fresh or retained returns using sparse replay decisions."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1]
E032 = EXPERIMENT.parent / 'E032_ocp-bank-submit'
sys.path.insert(0, str(E032 / 'verification'))
import host_scores as fixture

SQ_FILE = E032 / 'results/scores-bounded-001/raw/commands.bin'
BASE_FILE = fixture.ROOT / 'build/laion-ivf/scale/data/30m.f16'
N_VECTORS = 30_000_000
ROW_BYTES = 1024
PAGE_BYTES = 4 * ROW_BYTES


def read_receipt(path):
    """Require the recorded immutable input bytes, including the precise hit plan."""
    receipt = json.loads((path.parent.parent / 'run.json').read_text())
    expected = receipt['raw_sha256'][str(path.resolve().relative_to(fixture.ROOT))]
    with path.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if receipt['status'] != 'completed' or actual != expected:
        raise ValueError(f'unsealed or modified input {path}')
    return actual


def decode(sq):
    local, control = sq.T
    return ((local // 64) * 16 + (control & 15)).astype('i4'), ((local % 64) // 16).astype('i4'), (control >> 4).astype('i4')


class Bindings:
    """Map a consumer to a previous physical source; chains resolve to a real read."""
    def __init__(self, path, sq, cuts):
        self.digest = read_receipt(path)
        w = np.fromfile(path, '<i8').reshape(-1, 8)
        if np.any(np.diff(w[:,0]) < 0):
            w = w[np.argsort(w[:,0],kind='stable')]
        consumer, parent, root = w[:, :3].T
        if np.any(consumer < 0) or np.any(consumer >= len(sq)) or np.any(np.diff(consumer) == 0):
            raise ValueError('invalid or multiply bound consumer index')
        if np.any(root < 0) or np.any(root > parent) or np.any(parent >= consumer):
            raise ValueError('invalid source index')
        batch = np.searchsorted(cuts[1:], consumer, side='right')
        parent_batch = np.searchsorted(cuts[1:], parent, side='right')
        root_batch = np.searchsorted(cuts[1:], root, side='right')
        if np.any(parent_batch + 1 != batch) or np.any(root_batch // 16 != batch // 16):
            raise ValueError('reuse across a pass or a nonadjacent logical predecessor')
        if np.intersect1d(root, consumer).size:
            raise ValueError('physical source was itself suppressed')
        if len(w):
            # Parent can itself be an alias, whose root is the owner that sensed the data.
            ix = np.minimum(np.searchsorted(consumer, parent), len(consumer) - 1)
            np.testing.assert_array_equal(root, np.where(consumer[ix] == parent, root[ix], parent))
            cp, cf, cw = decode(sq[consumer])
            pp, _, _ = decode(sq[parent])
            rp, rf, rw = decode(sq[root])
            np.testing.assert_array_equal(cp, pp)
            np.testing.assert_array_equal(cp, rp)
            if np.any(cf < rf) or np.any(cf + cw > rf + rw):
                raise ValueError('alias requests bytes outside retained return')
        self.hit_rows = [w[batch == b, :3].copy() for b in range(len(cuts)-1)]


def read_backing(fp, heads, sectors, offsets, ids, position, media, retained_bytes):
    unique = np.unique(heads)
    sizes = np.asarray(4096 * (sectors[unique + 1] - sectors[unique]), dtype='i8')
    # Leave a tail for held return bytes. Payload validation has no bandwidth charge.
    data = np.empty(int(sizes.sum()) + retained_bytes,'u1')
    media.fill(-1)
    off = 0
    for h, size in zip(unique, sizes, strict=True):
        os.posix_fadvise(fp.fileno(), int(sectors[h])*4096, int(size), os.POSIX_FADV_WILLNEED)
    for h, size in zip(unique, sizes, strict=True):
        fp.seek(int(sectors[h])*4096)
        if fp.readinto(data[off:off+size]) != size:
            raise IOError('truncated posting list')
        lo, hi = offsets[h:h+2]
        ext = ids[lo:hi]
        source_ids = np.ndarray(len(ext), '<u4', data, offset=off, strides=(1028,))
        np.testing.assert_array_equal(ext, source_ids)
        media[position[ext]] = off + 4 + 1028*np.arange(len(ext), dtype='i8')
        off += size
    return data, int(off)


def store_returns(root_ordinals, sq, fresh, image, original_by_id, inverse):
    """Capture the producer's covered bytes once, from its own batch media image."""
    pg, first, width = decode(sq)
    payload = np.full((len(pg), 4, ROW_BYTES), 0xff, dtype='u1')
    rows = np.lib.stride_tricks.sliding_window_view(image, ROW_BYTES)
    padded_lanes = 0
    for lane in range(4):
        requested = (first <= lane) & (lane < first + width)
        source = fresh[root_ordinals*4+lane]
        present = requested & (source >= 0)
        payload[present,lane] = rows[source[present]]
        # A contiguous return can include a row absent from the producer's postings.
        # Resolve that physical vector in the original 30M float16 corpus before
        # discarding the producer image, even if no producer query used that lane.
        holes = requested & ~present
        if np.any(holes):
            payload[holes,lane] = original_by_id[inverse[4*pg[holes]+lane]]
            padded_lanes += int(holes.sum())
    return payload, padded_lanes


def bind_slots(fresh, hits, root_slots, first, width, fresh_bytes):
    """Fresh addresses exist only on misses; hit lanes address held payloads."""
    miss = np.ones(len(first), '?')
    miss[hits] = False
    slots = np.full((len(first),4), -1, 'i8')
    slots[miss] = fresh.reshape(-1,4)[miss]
    for lane in range(4):
        needed = (first[hits] <= lane) & (lane < first[hits] + width[hits])
        slots[hits[needed],lane] = fresh_bytes + root_slots[needed]*PAGE_BYTES + lane*ROW_BYTES
    return slots.ravel(), miss


def score_batch(lib, image, slots, page_slot, phys, ends, queries, ext, seed):
    bits = np.empty(len(phys), 'u4')
    top = []
    for i, (lo, hi) in enumerate(zip(ends[:-1], ends[1:], strict=True)):
        if not lib.distances(image.ctypes.data, image.nbytes, slots.ctypes.data, page_slot.ctypes.data,
                             phys[lo:hi].ctypes.data, hi-lo, queries[i].ctypes.data, bits[lo:hi].ctypes.data):
            raise ValueError(f'scorer accessed an absent byte, query {i}')
        keys = (bits[lo:hi].astype('u8') << 32) | ext[lo:hi].astype('u8')
        top.append(np.unique(np.r_[seed[i],keys])[:10])
    return bits, np.stack(top)


def run(out, plans, lib):
    from hashlib import sha256

    sq = np.memmap(SQ_FILE, '<u4','r').reshape(-1,2)
    with np.load(fixture.ORACLE/'trace.npz') as z:
        cuts, keys = z['cuts'], z['keys'][:,0]
    with np.load(fixture.SOURCE/'directory.npz') as z:
        offsets, sectors = z['record_offsets'].astype('i8'), z['offsets'].astype('i8')
    with np.load(fixture.SOURCE/'staged/p35.npz') as z:
        ranks, active, original_answers = z['selected_heads'], z['active'], z['answers']
    with (E032/'results/scores-bounded-001/raw/scores.csv').open() as f:
        gold = {int(r['batch']):r for r in csv.DictReader(f) if int(r['grain']) == 262144}
    assert len(cuts) == 33 and cuts[-1] == len(sq)
    sq_digest = read_receipt(SQ_FILE)
    bound = {label: Bindings(path,sq,cuts) for label,path in plans.items()}
    all_roots = np.unique(np.concatenate([rows[:,2] for plan in bound.values() for rows in plan.hit_rows]))
    labels = ['off',*bound]
    ids = np.memmap(fixture.SOURCE/'posting_ids.i32','<i4','r')
    position = fixture.layout(ids,offsets)
    inverse = np.empty_like(position)
    inverse[position] = np.arange(len(position),dtype='i4')
    original = np.memmap(BASE_FILE,'u1','r',shape=(N_VECTORS,ROW_BYTES))
    queries = np.load(fixture.ROOT/'build/laion-ivf/graph-v1/query.npy')[:1024]
    media = np.empty(N_VECTORS,'i8')
    page_slot = np.full(N_VECTORS//4,-1,'i4')
    truth = np.load(fixture.ROOT/'build/laion-ivf/scale/data/30m.gt.npy')[256:1280,:10]
    # Last consumer is used only to bound the offline checker’s memory.
    # The scheduler's temporal eligibility is already captured by the witness.
    last_consumer = np.full(32,-1,'i4')
    for plan in bound.values():
        for b, rows in enumerate(plan.hit_rows):
            np.maximum.at(last_consumer,np.searchsorted(cuts[1:],rows[:,2],side='right'),b)
    retained = {}
    answers = {}
    row_count = 0
    recall = [0,0]
    gap_count = 0
    retained_digest = sha256()
    with (fixture.SOURCE/'posting.f16.img').open('rb') as fp, (out/'scores.csv').open('x',newline='') as table:
        writer = csv.writer(table)
        writer.writerow('batch arm queries records commands hits aliased_candidate_refs distance_sha256 top_sha256'.split())
        for b in range(32):
            lo,hi = map(int,cuts[b:b+2])
            sq_batch = sq[lo:hi]
            pg,first,width = decode(sq_batch)
            assert np.all(np.diff(pg)>0) and np.all(width>=1) and np.all(first+width<=4)
            query_slice = slice(b*64,b*64+64)
            heads,owners = ranks[query_slice][active[query_slice]],np.nonzero(active[query_slice])[0]
            ext = np.concatenate([ids[offsets[h]:offsets[h+1]] for h in heads])
            phys = np.ascontiguousarray(position[ext])
            ends = np.r_[0,np.cumsum(np.bincount(owners,weights=np.diff(offsets)[heads],minlength=64),dtype='i8')]
            page_slot[pg] = np.arange(len(pg),dtype='i4')
            incoming = np.unique(np.concatenate([plan.hit_rows[b][:,2] for plan in bound.values()]))
            image, fresh_bytes = read_backing(fp, heads,sectors,offsets,ids,position,media,len(incoming)*PAGE_BYTES)
            fresh = np.full(4*len(pg),-1,'i8')
            assert lib.receive(sq_batch.ctypes.data,0,len(pg),media.ctypes.data,fresh.ctypes.data,len(page_slot))
            source_batch = np.searchsorted(cuts[1:],incoming,side='right')
            prior_pages = image[fresh_bytes:].reshape(-1,4,ROW_BYTES)
            for earlier in np.unique(source_batch):
                choose = source_batch == earlier
                previous_keys, previous_bytes = retained[earlier]
                loc = np.searchsorted(previous_keys,incoming[choose])
                np.testing.assert_array_equal(previous_keys[loc],incoming[choose])
                prior_pages[choose] = previous_bytes[loc]
            keep = all_roots[np.searchsorted(all_roots,lo):np.searchsorted(all_roots,hi)]
            if len(keep):
                payload, gaps = store_returns(keep-lo,sq[keep],fresh,image[:fresh_bytes],original,inverse)
                retained[b] = keep, payload
                retained_digest.update(keep.astype('<i8',copy=False))
                retained_digest.update(np.ascontiguousarray(payload))
                gap_count += gaps
            baseline = None
            q = queries[(b%16)*64:(b%16+1)*64]
            for label in labels:
                n_hits, aliased_refs = 0,0
                slots = fresh
                if label != 'off':
                    matches = bound[label].hit_rows[b]
                    hits = matches[:,0]-lo
                    n_hits = len(hits)
                    retained_slot = np.searchsorted(incoming,matches[:,2])
                    slots, miss = bind_slots(fresh,hits,retained_slot,first,width,fresh_bytes)
                    aliased_refs = int((~miss[page_slot[phys//4]]).sum())
                bits, top = score_batch(lib,image,slots,page_slot,phys,ends,q,ext,keys[b,0])
                if baseline is None:
                    baseline = bits
                    recall[b//16] += int((top.astype('i4')[:,:,None] == truth[(b%16)*64:(b%16+1)*64, None,:]).any(2).sum())
                else:
                    np.testing.assert_array_equal(bits,baseline)
                np.testing.assert_array_equal(top,keys[b,-1])
                np.testing.assert_array_equal(top.astype('i4'),original_answers[query_slice])
                hashes = sha256(bits).hexdigest(),sha256(top).hexdigest()
                assert hashes == (gold[b]['distance_sha256'],gold[b]['top_sha256'])
                answers[f'b{b}_{label}'] = top
                writer.writerow((b,label,64,len(phys),len(pg),n_hits,aliased_refs,*hashes))
            for k in list(retained):
                if last_consumer[k] <= b:
                    del retained[k]
            page_slot[pg] = -1
            row_count += len(phys)
            table.flush()
            print('validated fresh and retained payloads for batch',b,flush=True)
    assert not retained and row_count==80_870_579 and recall == [9735,9735]
    np.savez_compressed(out/'keys.npz', **answers)
    result = dict(commands_sha256=sq_digest, binding_sha256={label:plan.digest for label,plan in bound.items()},
                  batches=32,all_distance_bits_match=True,all_ordered_keys_match=True,
                  candidate_distances_per_arm=row_count, ordered_queries_per_arm=32*64, recall_hits_per_pass=recall,
                  retained_distinct_roots_all_arms=len(all_roots), retained_padding_lanes=gap_count,
                  retained_roots_and_bytes_sha256=retained_digest.hexdigest(), arms=labels,
                  base_file=str(BASE_FILE.relative_to(fixture.ROOT)), base_file_bytes=BASE_FILE.stat().st_size)
    (out/'scores.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--plan',action='append',required=True,help='label=sealed hits.i64')
    args=p.parse_args()
    plans = dict(item.split('=',1) for item in args.plan)
    if len(plans)!=len(args.plan) or 'off' in plans:
        p.error('distinct affirmative arm labels required')
    with TemporaryDirectory(prefix='bounded-reuse-score-') as tmp:
        run(args.out,{label:Path(path) for label,path in plans.items()},fixture.lib_in(Path(tmp)))
