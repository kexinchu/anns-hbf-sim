"""Idealized cold-page cube. Compare link saturation with LAION B4's two finite page lists.

A sense slot is an assumed independent internal page-read resource. Each slot can
start its next read while the previous result waits for / uses its channel link.
No response buffering limit other than global QD, no address / command overhead.
Time units are 1/3 ns so the 4 KiB transfer takes exactly 64 ticks at 192 GB/s.
"""
import csv
import heapq
from pathlib import Path

import numpy as np


CHANNELS = 16
PAGE_BYTES = 4096
SENSE = 20_000 * 3
LINK = 64
TRACE = Path("build/stronghbf/stages.b4.npz")
OUTPUT = Path(__file__).resolve().parents[1] / "figure" / "hbf30_cube_calibration.csv"


def balanced(units, depth, warm=24_000, sample=96_000):
    # Equal channel loads with lockstep completions exactly reduce to one channel.
    assert depth % CHANNELS == 0
    credits = [0] * (depth // CHANNELS)
    sense_free = [0] * units
    link_free = 0
    for i in range(warm + sample):
        slot, credit = i % units, i % len(credits)
        ready = max(sense_free[slot], credits[credit]) + SENSE
        sense_free[slot] = ready
        link_free = max(ready, link_free) + LINK
        credits[credit] = link_free
        if i + 1 == warm:
            start = link_free
    return CHANNELS * sample * PAGE_BYTES * 3 / (link_free - start)


def finite_stage(pages, units, depth):
    # Issue addresses in trace order. When sense completes, serve available data
    # on each link in readiness order. Release credit only when the page returns.
    sense_free = [0] * (CHANNELS * units)
    link_free = [0] * CHANNELS
    pending = []
    now = 0
    next_page = 0
    inflight = 0
    while next_page < len(pages) or pending:
        while inflight < depth and next_page < len(pages):
            page = int(pages[next_page])
            ch = page % CHANNELS
            slot = page % (CHANNELS * units)
            ready = max(now, sense_free[slot]) + SENSE
            sense_free[slot] = ready
            heapq.heappush(pending, (ready, 0, ch))
            next_page += 1
            inflight += 1
        now, tx_done, ch = heapq.heappop(pending)
        if tx_done:
            inflight -= 1
        else:
            link_free[ch] = max(now, link_free[ch]) + LINK
            heapq.heappush(pending, (link_free[ch], 1, ch))
    return now


def main():
    rows = []
    with np.load(TRACE) as data:
        groups = [[data[k + "_pages"][a:b] for a, b in
                   zip(data[k + "_offsets"][:-1], data[k + "_offsets"][1:])]
                  for k in ("code", "raw")]
    assert len(groups[0]) == len(groups[1]) == 256
    for units in (16, 938, 1250):
        for qd in (256, 16_000, 20_000, 32_768):
            bw = balanced(units, qd)
            bound = min(CHANNELS * 192., CHANNELS * units * PAGE_BYTES * 3 / SENSE,
                        qd * PAGE_BYTES * 3 / (SENSE + LINK))
            assert .998 < bw / bound < 1.002, (units, qd, bw, bound)
            rows.append(dict(workload="balanced_steady_state", sense_slots_per_channel=units,
                             global_qd=qd, page_GBps=bw, ideal_ceiling_GBps=bound,
                             code_us_per_batch=None, raw_us_per_batch=None))
        for qd in (256, 20_000):
            stages = [sum(finite_stage(g, units, qd) for g in pool) for pool in groups]
            pages = sum(sum(map(len, pool)) for pool in groups)
            rows.append(dict(workload="LAION30M_strict256_batch4_finite_stages",
                             sense_slots_per_channel=units, global_qd=qd,
                             page_GBps=pages * PAGE_BYTES * 3 / sum(stages),
                             ideal_ceiling_GBps=None, code_us_per_batch=stages[0]/(3000*256),
                             raw_us_per_batch=stages[1]/(3000*256)))
    # The event simulator's balanced cold-page stream has the same steady rate
    # as the symmetry-reduced calculation once the initial transient is removed.
    for units,qd in ((16, 256), (938,16_000), (1250,20_000)):
        lo, hi = 64_000, 256_000
        span = finite_stage(range(hi), units, qd) - finite_stage(range(lo), units, qd)
        actual = (hi-lo)*PAGE_BYTES*3/span
        assert .995 < actual / balanced(units,qd) < 1.005, (actual,units,qd)
    with OUTPUT.open("w",newline="") as dest:
        writer=csv.DictWriter(dest,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["workload"], row["sense_slots_per_channel"], row["global_qd"], round(row["page_GBps"],3))

if __name__ == "__main__":
    main()
