"""Independent, read-only numerical audit of the two historical baselines."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def read_rows(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


def media_ticks(pages):
    """Exact W1 full-page service for one ready wave smaller than QD.

    Each read unit accepts its ith request at time 0 and senses it at 60000*i
    ticks. Each of a channel's simultaneous responses then consumes 64 ticks.
    There are no further arrivals before this wave has drained.
    """
    if not len(pages):
        return 0
    assert len(pages) <= 20000 and len(np.unique(pages)) == len(pages)
    unit_ids, counts = np.unique(pages % 20000, return_counts=True)
    channel_free = np.zeros(16, dtype=np.int64)
    for rank in range(1, counts.max()+1):
        burst = np.bincount(unit_ids[counts >= rank] % 16, minlength=16)
        active = burst > 0
        channel_free[active] = np.maximum(channel_free[active], rank*60000) + 64*burst[active]
    return int(channel_free.max())


def main():
    grid = read_rows('experiments/E021_software-feed/results/confirm-001/raw/grid.csv')
    stage_times = read_rows('experiments/E021_software-feed/results/confirm-001/raw/calibration.csv')
    result = {}
    for mode, arm in (('legacy', 'paired'), ('full', 'graph')):
        row, = (r for r in grid if r['key'] == arm + '_full_2048_2_2_0_0')
        records = [r for r in stage_times if r['mode'] == mode]
        assert len(records) == 32
        qps = 64e6 / float(row['wall_us'])
        useful = float(row['useful_MB_q']) * qps / 1000
        active = float(row['active_pct']) / 100
        assert math.isclose(qps, float(row['qps']), rel_tol=1e-10)
        assert math.isclose(useful, float(row['useful_gbs']), rel_tol=3e-8)
        result[mode] = dict(qps=qps, inflight_fraction=active, useful_gbs=useful,
                            useful_active_gbs=useful/active,
                            avg_front_wall_us=np.mean([float(r['wall_ms']) for r in records])*1000,
                            avg_non_kernel_residual_us=np.mean([float(r['unscaled_ms']) for r in records])*1000)
    gain = result['full']['qps'] / result['legacy']['qps'] - 1
    assert math.isclose(gain, 0.377015662, rel_tol=1e-8)
    archive = ROOT / 'build/tier-frontier/ivf/30m.p350.w256.n1024.npz'
    gt = np.load(ROOT / 'build/laion-ivf/scale/data/30m.gt.npy')[256:1280, :10]
    with np.load(archive) as d:
        ids = d['candidates']
        answers = d['answers']
        pages = d['pages']
        off = d['offsets']
        rep = int(d['repeat'])
        assert rep == 2 and ids.shape == (rep*1024,256)
        hits = ((answers[:, :, None] == np.tile(gt,(rep,1))[:, None, :]).any(2)).sum()
        assert hits == 19516
        assert np.all(np.diff(np.sort(ids, axis=1),axis=1)>0)
        lengths = np.diff(off).reshape(-1,3)
        assert not np.any(lengths[:,2])
        media = np.zeros((len(lengths),2),dtype=np.int64)
        for b in range(len(lengths)):
            cold = pages[off[3*b]:off[3*b+1]]
            raw = pages[off[3*b+1]:off[3*b+2]]
            assert np.array_equal(raw,np.unique(ids[4*b:4*b+4]//4))
            assert np.all(np.diff(cold)>0) and cold.min() >= 7_500_000 + 6_500_000//8
            assert cold.max() < 7_500_000 + 30_000_000//8
            media[b]=[media_ticks(cold),media_ticks(raw)]
        software_ticks = np.rint(d['gpu_sw_ms']*3_000_000).astype(np.int64)
        total_ticks=int(software_ticks.sum()+media.sum())
        qps=len(answers)*3e9/total_ticks
        assert abs(qps-1025.41804)<1e-4
        result['archived_ivf'] = dict(qps=qps, inflight_fraction=int(media.sum())/total_ticks,file_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                                    recall=float(hits/(rep*gt.size)), distinct_queries=1024, passes=rep,
                                    total_cold=int(lengths[:,0].sum()), total_raw=int(lengths[:,1].sum()),
                                    peak_gib=float(d['peak_gib']))
    print(json.dumps(result, indent=2))


if __name__=='__main__':
    main()
