"""Independently count adjacent-pair coverage using the actual E032 CUDA SQ."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[2]
E032 = EXPERIMENTS / "E032_ocp-bank-submit"
TRACE = EXPERIMENTS / "E025_shared-page/results/gpu-001/raw/trace.npz"
SQ = E032 / "results/scores-bounded-001/raw/commands.bin"


def load_trace():
    with np.load(TRACE) as data:
        cuts = data["cuts"].astype(np.int32)
    commands = np.memmap(SQ, "<u4", mode="r").reshape(-1, 2)
    assert len(cuts) == 33 and cuts[-1] == len(commands) == 31_143_678
    assert hashlib.sha256(commands).hexdigest() == "59f23e79dc143eeb3ddb661e84594d18909763754b792ff33d25d20b56409366"
    return cuts, commands


def fields(commands):
    x, z = commands.T
    address = ((x // 64) * 16 + (z % 16)).astype("i4")
    start = ((x % 64) // 16).astype("u1")
    width = (z // 16).astype("u1")
    assert np.all(x % 16 == 0) and np.all(start + width <= 4) and np.all(width > 0)
    return address, start, width


def opportunity_rows(cuts, commands):
    results = []
    for rep in range(2):
        for b in range(16 * rep, 16 * (rep+1)):
            pg, start, width = fields(commands[cuts[b]:cuts[b+1]])
            assert np.all(np.diff(pg)>0)
            if b % 16:
                # Binary search the already unique source list, independently of the live table.
                previous, first, length = prior
                source = np.searchsorted(previous, pg)
                valid = source < len(previous)
                target = np.flatnonzero(valid)
                source = source[valid]
                same = previous[source] == pg[target]
                target, source = target[same], source[same]
                covered = (first[source] <= start[target]) & (first[source]+length[source] >= start[target]+width[target])
                results.append(dict(rep=rep,consumer_batch=b,disjoint_pair=int(b%2==1),
                                    repeated=len(target),covered=int(covered.sum()),
                                    covered_wire_bytes=int(width[target[covered]].sum())*1024))
            prior = pg, start, width
    return results


def collect():
    cuts, commands = load_trace()
    rows = opportunity_rows(cuts, commands)
    fixed = [r for r in rows if r["disjoint_pair"]]
    assert len(fixed)==16 and len(rows)==30
    assert sum(r["repeated"] for r in fixed)==2_491_792
    assert sum(r["covered"] for r in fixed)==1_200_132
    return rows, {
        name: {k:sum(r[k] for r in subset) for k in ("repeated","covered","covered_wire_bytes")}
        for name, subset in [("fixed_disjoint_pairs", fixed), ("all_adjacent_within_pass", rows)]
    }


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    rows, result = collect()
    with (args.output/"opportunities.csv").open("x", newline="") as f:
        writer=csv.DictWriter(f,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result,indent=2))
