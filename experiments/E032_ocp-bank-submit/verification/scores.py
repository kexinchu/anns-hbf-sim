"""Compare the complete GPU address stream and score audit with independent raw inputs."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / 'experiments'
TRUTH = EXPERIMENTS / 'E025_shared-page/results/gpu-001/raw'
EARLIER = EXPERIMENTS / 'E031_spann-segment-submit/results/scores-001/raw'
GRAINS = (0, 262144)


def rows(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def audit(raw, host):
    canonical = np.memmap(TRUTH / 'old.pages.i32', '<i4', mode='r')
    masks = np.memmap(TRUTH / 'masks.u8', 'u1', mode='r', shape=(len(canonical),))
    sq = np.memmap(raw / 'commands.bin', '<u4', mode='r').reshape(-1, 2)
    assert len(sq) == len(canonical)
    with np.load(TRUTH / 'trace.npz') as trace:
        cuts = trace['cuts']
    assert cuts.shape == (33,) and cuts[0] == 0 and cuts[-1] == len(sq)
    with np.load(EXPERIMENTS / 'E023_page-prune/verification/oracle.npz') as prior:
        cpu_top = prior['final'].reshape(32, 64, 10)
    old = {(int(r['batch']), int(r['grain'])): r for r in rows(EARLIER / 'scores.csv')}
    measured = rows(raw / 'scores.csv')
    assert len(measured) == 64 and len({(r['batch'], r['grain']) for r in measured}) == 64
    with np.load(ROOT / 'build/tier30/spann/directory.npz') as directory:
        records_per_head = np.diff(directory['record_offsets'])
    with np.load(ROOT / 'build/tier30/spann/staged/p35.npz') as search:
        selected, active = search['selected_heads'], search['active']
    width = [0] * 16
    first = [0] * 16
    for mask in range(1, 16):
        used = [r for r in range(4) if mask & (1 << r)]
        first[mask], width[mask] = used[0], 1 + used[-1] - used[0]
    total_records = total_bytes = 0
    keys_input = nullcontext(None) if host else np.load(raw / 'keys.npz')
    with keys_input as answers:
        for batch in range(32):
            sl = slice(*map(int, cuts[batch:batch + 2]))
            pg = canonical[sl]
            mask = masks[sl]
            assert (np.diff(pg) > 0).all() and mask.min() >= 1 and mask.max() <= 15
            # Invert wire fields, checking alignment and all reserved bits.
            x, z = sq[sl].T
            bank, die = (x // 64) % 16, (x // 1024) % 4
            plane_row = x // (64 * 16 * 4)
            block, row_in_block = divmod(plane_row, 256)
            ch = z % 16
            slot = (((block * 256 + row_in_block) * 4 + die) * 16 + bank) * 16 + ch
            np.testing.assert_array_equal(slot, pg)
            np.testing.assert_array_equal(x % 64, np.take(first, mask) * 16)
            np.testing.assert_array_equal(z // 16, np.take(width, mask))
            total_bytes += int(np.sum(z // 16)) * 1024
            qs = slice(batch * 64, (batch + 1) * 64)
            records = int(records_per_head[selected[qs][active[qs]]].sum())
            total_records += records
            for grain in GRAINS:
                match, = [r for r in measured if (int(r['batch']), int(r['grain'])) == (batch, grain)]
                baseline = old[batch, 0]
                assert int(match['queries']) == 64 and int(match['pages']) == len(pg)
                assert int(match['records']) == records
                assert match['distance_sha256'] == baseline['distance_sha256']
                top = cpu_top[batch]
                assert top.dtype == np.uint64 and top.shape == (64, 10)
                assert hashlib.sha256(np.ascontiguousarray(top)).hexdigest() == match['top_sha256']
                if answers is not None:
                    np.testing.assert_array_equal(answers[f'b{batch}_g{grain}'], top)
    truth = np.load(ROOT / 'build/laion-ivf/scale/data/30m.gt.npy')[256:1280, :10]
    hits = (cpu_top.astype('i4').reshape(2, 1024, 10, 1) == truth[None, :, None, :]).any(3).sum((1, 2))
    return dict(source=('host reconstruction' if host else 'GPU SQ'), batches=32, pages_per_arm=len(sq), candidate_distances_per_arm=total_records,
                transmitted_bytes_per_arm=total_bytes, ordered_keys=64*64*10, hits_by_pass=hits.tolist(),
                commands_sha256=hashlib.sha256(sq).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('--host', action='store_true', help='host runner archives score/key hashes and SQ words')
    args = parser.parse_args()
    print(json.dumps(audit(args.raw, args.host), indent=2))
