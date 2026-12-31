"""Record three real GPU + software stages at the strict HBF fixture boundaries."""
import ctypes
import hashlib
import json
import mmap
import sys
import time
from pathlib import Path

import numpy as np

from service import OUT
from spill import Spill

DEST = Path("build/stronghbf")
CLOCK = time.perf_counter_ns
P = 480
ROWS = 30_000_000


class SyncTrace:
    def __init__(self, stream):
        self.stream = stream
        self.stamps = []

    def synchronize(self):
        self.stream.synchronize()
        self.stamps.append(CLOCK())


class MediaTrace:
    def __init__(self, hbf):
        self.hbf = hbf
        self.calls = []

    def reset(self, cold):
        return self.hbf.reset(cold)

    def estimate(self, ptr, count, stats):
        duration_ps = self.hbf.estimate(ptr, count, stats)
        ids = np.ctypeslib.as_array((ctypes.c_int32 * count).from_address(ptr)).copy()
        self.calls.append((ids, duration_ps / 1.e9))
        return duration_ps


class FixturePages:
    """Keep only the trace's real fixture bytes in host RAM; copies stay off-clock."""
    def __init__(self, mapping, pages):
        mapping._mmap.madvise(mmap.MADV_RANDOM)
        self.pages = pages
        self.data = mapping[pages]

    def __getitem__(self, ids):
        slots = np.searchsorted(self.pages, ids)
        if not np.array_equal(self.pages[slots], ids):
            raise ValueError("Page outside the fixed fixture")
        return self.data[slots]


def bench(ep, b, short, final, ref):
    # Prime the actual GPU kernels at this batch size, including cuBLAS workspace.
    ep.request(0, b, 'hbf-256')
    ep.memory()
    stages = {k: [] for k in ('pre_ms', 'post_ms', 'rerank_ms', 'old_code_ms',
                               'old_raw_ms', 'legacy_service_ms', 'accounting_delta_ms')}
    stream, media = ep.stream, ep.hbf
    ep.stream = SyncTrace(stream)
    ep.hbf = MediaTrace(media)
    code_groups, raw_groups = [], []
    exact_order, total_hits = 0, 0
    try:
        for start in range(256, 1280, b):
            ep.stream.stamps.clear()
            ep.hbf.calls.clear()
            t0 = CLOCK()
            ms, ids, n, old_media = ep.request(start, b, 'hbf-256')
            t1 = CLOCK()
            code0, code1, raw0, raw1 = ep.stream.stamps
            (code_pages, old_code_ms), (raw_pages, old_raw_ms) = ep.hbf.calls
            shortlist = short[start:start+b]
            expected_code = np.unique(shortlist[shortlist >= ep.hot_rows] // 8) + ROWS // 4
            expected_raw = np.unique(final[start:start+b] // 4)
            np.testing.assert_array_equal(code_pages, expected_code)
            np.testing.assert_array_equal(raw_pages, expected_raw)
            expected_answers = ref[start-256:start-256+b]
            np.testing.assert_array_equal(np.sort(ids, 1), np.sort(expected_answers, 1))
            exact_order += (ids == expected_answers).all(axis=1).sum()
            total_hits += (ids[:, :, None] == ep.truth[start:start+b, None, :]).any(axis=1).sum()
            assert n == len(raw_pages) and ep.code_pages == len(code_pages)
            assert np.isclose(old_media, old_code_ms + old_raw_ms)
            pre = (code0-t0)/1e6
            post = (raw0-code1)/1e6
            rerank = (t1-raw1)/1e6
            values = (pre, post, rerank, old_code_ms, old_raw_ms, ms,
                      pre + post + rerank + old_code_ms + old_raw_ms - ms)
            for dst, val in zip(stages.values(), values):
                dst.append(val)
            code_groups.append(code_pages)
            raw_groups.append(raw_pages)
    finally:
        ep.stream, ep.hbf = stream, media
    ep.memory()
    stage_bytes = ep.stage.nbytes
    per_slot = b * 512 * 4096  # maximum of cold shortlist and exact pages
    # Query, 512 shortlisted IDs/scores/slot indices, and 256 final IDs/scores/slots.
    metadata_bytes = b * (512*4 + 512*(8+4+4) + 256*(8+4+4))
    result = dict(b=b, nprobe=P, hot_rows=ep.hot_rows, shortlist=ep.k, candidates=256,
                  recall=total_hits/(1024*10), peak_gib=ep.peak/2**30,
                  exact_set_rows=1024, exact_order_rows=exact_order,
                  stage_buffer_bytes=stage_bytes, max_slot_page_buffer_bytes=per_slot,
                  slot_metadata_bytes=metadata_bytes, gpu_budget_gib=7.,
                  **{k:np.asarray(x, dtype='f8') for k,x in stages.items()})
    for name, groups in [('code',code_groups), ('raw',raw_groups)]:
        result[name+'_pages'] = np.concatenate(groups)
        result[name+'_offsets'] = np.r_[0, np.cumsum([len(group) for group in groups], dtype='i8')]
    assert result['peak_gib'] < 7 and stage_bytes >= 4*per_slot
    assert ep.peak + 4*metadata_bytes < 7*2**30
    path = DEST / f'stages.b{b}.npz'
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez(f, **result)
    temp.replace(path)
    print("batch", b, "pre,post,rerank,oldcode,oldraw,legacy,diff", 
          [round(np.mean(a),5) for a in stages.values()], "max_abs_diff",
          round(np.max(np.abs(result['accounting_delta_ms'])),5),
          "ordered", exact_order, "VRAM_GiB", result['peak_gib'], flush=True)


def main():
    DEST.mkdir(exist_ok=True)
    ep = Spill(30)
    ep.mode = 'hbf-256'
    ep.k = 512
    ep.freeze_short(P)
    ep.params = {'fixed': (P, 256)}
    short = np.load(OUT / '30m.p480.k512.short.npy')
    with np.load(OUT / '30m.p480.k512.final.npz') as frozen:
        final = frozen['ids']
    ref = np.load(OUT / '30m.strict.answers.npy')
    unique_code = np.unique(short[short >= ep.hot_rows] // 8)
    unique_raw = np.unique(final // 4)
    print("warming fixture", len(unique_code), len(unique_raw), flush=True)
    ep.ext = FixturePages(ep.ext, unique_code)
    ep.raw = FixturePages(ep.raw, unique_raw)
    print("fixture ready", flush=True)
    batches = [int(i) for i in sys.argv[1:]] or [4, 2, 1, 8, 16]
    for b in batches:
        bench(ep, b, short, final, ref)
    manifest = dict(nprobe=P, rows_total=ROWS, start_test=256, end_test=1280, batches=batches,
                    fixture_pages=dict(code=len(unique_code),raw=len(unique_raw)),
                    sha256={k:hashlib.sha256(a.tobytes()).hexdigest() for k,a in
                            [('short',short),('final',final),('top10',ref)]})
    (DEST / 'stages.json').write_text(json.dumps(manifest,indent=2))

if __name__ == '__main__':
    main()
