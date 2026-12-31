"""Joint SPANN threshold and depth search, holding head ordering fixed."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path("experiments/E006_tuned-pruning")
E2 = Path("experiments/E002_adaptive-postings")
SP = Path("build/tier30/spann")
DB = Path("build/laion-ivf")
CFG = json.loads((HERE/"configs/grid.json").read_text())
sys.path.insert(0,str(E2/"code"))
from prefix import squared_distances
from online import Policy

H = CFG["heads"]
B = CFG["batch"]
DEPTHS = np.arange(CFG["depth_min"], CFG["depth_max"]+1)
RATIOS = np.concatenate([np.linspace(r["first"],r["last"],
                         round((r["last"]-r["first"])/r["step"])+1)
                         for r in CFG["ratios"]]).round(6)


@dataclass
class Stage:
    rank: np.ndarray
    query: np.ndarray
    truth: np.ndarray

    def __post_init__(self):
        self.rank = self.rank.astype("i4")
        self.n = len(self.query)
        assert self.rank.shape == (self.n, H)
        d = dict(np.load(SP / "directory.npz"))
        vectors = np.memmap(SP / "index/SPTAGHeadVectors.bin", "<f4", mode="r",
                            offset=8, shape=(len(d["heads"]),512))
        self.score = squared_distances(self.query, self.rank, vectors).astype("f4")
        self.dmax = np.maximum.accumulate(self.score, axis=1)
        self.lengths = np.diff(d["offsets"])
        self.nonempty = self.lengths[self.rank] > 0
        self.ordinal = np.broadcast_to(np.arange(1,H+1,dtype="i4"), self.rank.shape)
        # The earliest active occurrence of a head in a batch pays all of its pages.
        key = self.rank + np.arange(self.n)[:,None]//B * len(self.lengths)
        flat = key.ravel()
        self.order = np.argsort(flat)
        keys = flat[self.order]
        self.breaks = np.r_[0,np.flatnonzero(np.diff(keys))+1]
        self.unique_cost = self.lengths[keys[self.breaks] % len(self.lengths)]
        members = dict(np.load(SP / "validation/gt_final.npz"))
        pos = np.searchsorted(members["ids"], self.truth)
        np.testing.assert_array_equal(members["ids"][pos], self.truth)
        owners = members["heads"][pos]
        resident = members["ids_that_are_heads"][pos]
        in_heads = (d["heads"][self.rank[:,None,:10]] == self.truth[:,:,None]).any(2)
        assert not np.any(in_heads & ~resident)
        match = (owners[:,:,:,None] == self.rank[:,None,None,:]).any(2)
        match &= (~resident)[:,:,None] & self.nonempty[:,None,:]
        first = np.where(match.any(2), match.argmax(2)+1, H+1)
        self.first = np.where(in_heads,0,first)
        self.resident_hits = in_heads
        self.matches = match
        self.online_mask = Policy(d["counts"],d["offsets"])(self.rank, self.score)

    def cutoff(self, ratio):
        # Native C++ uses a float product followed by 'limitDist > 0.1'.
        limit = self.score[:,:1] * np.float32(ratio)
        return (limit.astype("f8") <= .1) | (self.dmax <= limit)

    def grid(self):
        page_counts = np.zeros((len(RATIOS),H),dtype="i8")
        coverage = np.zeros_like(page_counts)
        for i,ratio in enumerate(RATIOS):
            within = self.cutoff(ratio)
            eligible = np.where(self.first <= within.sum(1)[:,None], self.first, H+1)
            bins = np.bincount(eligible.ravel(),minlength=H+2)
            coverage[i] = np.cumsum(bins)[1:H+1]
            ranks = np.where(within, self.ordinal, H+1).ravel()[self.order]
            first = np.minimum.reduceat(ranks, self.breaks)
            cost_at_rank = np.bincount(first, self.unique_cost, minlength=H+2)
            page_counts[i] = np.cumsum(cost_at_rank)[1:H+1]
        return dict(ratios=RATIOS, depths=DEPTHS, hits=coverage, pages=page_counts,
                    queries=self.n)

    def mask(self, point):
        return (self.cutoff(point["ratio"]) & self.nonempty &
                (self.ordinal <= point["depth"]))

    def validate_point(self, mask, point=None):
        hits = (self.resident_hits | (self.matches & mask[:,None,:]).any(2)).sum(1)
        reads = []
        for i in range(0,self.n,B):
            batch = slice(i,i+B)
            heads = np.unique(self.rank[batch][mask[batch]])
            reads.append(self.lengths[heads].sum())
        if point is not None:
            assert hits.sum() == point["hits"] and sum(reads) == point["pages"]
        return dict(hits=hits, pages=np.array(reads), selected=mask.sum(1), mask=mask)


def record(grid,i,j):
    return dict(ratio=float(RATIOS[i]),depth=int(DEPTHS[j]),hits=int(grid["hits"][i,j]),
                pages=int(grid["pages"][i,j]),queries=grid["queries"])


def best(grid,target):
    i,j = np.where(grid["hits"]/(10 * grid["queries"]) >= target)
    choices = np.lexsort((i,j,-grid["hits"][i,j],grid["pages"][i,j]))
    return record(grid,i[choices[0]],j[choices[0]])


def lookup(grid,ratio,depth):
    ri, = np.flatnonzero(RATIOS==ratio)
    return record(grid,ri,depth-1)


def run(raw):
    truth = np.load(DB/"scale/data/30m.gt.npy")
    cal_queries = np.load(DB/"data/query.npy")[128:384]
    cal_rank = np.load(SP/"validation/calibration_head_routes.npz")["rank"][:,:H]
    calibration = Stage(cal_rank, cal_queries, truth[:256])
    cal_grid = calibration.grid()
    choice = best(cal_grid,CFG["calibration_target"])
    calibration.validate_point(calibration.mask(choice),choice)
    np.savez_compressed(raw/"calibration.npz",**cal_grid)
    (raw/"frozen-native.json").write_text(json.dumps(choice,indent=2)+"\n")
    print("Frozen calibration choice",choice,flush=True)
    saved = np.load(SP/"staged/p64.npz")
    q = np.load(DB/"graph-v1/query.npy")[:1024]
    assert not ({x.tobytes() for x in q} & {x.tobytes() for x in cal_queries})
    test = Stage(saved["selected_heads"], np.tile(q,(2,1)), np.tile(truth[256:1280],(2,1)))
    np.testing.assert_array_equal(test.cutoff(1.8) & test.nonempty, saved["active"])
    frozen = test.validate_point(test.online_mask)
    previous = np.load(E2/"results/prefix-001/raw/p64.npz")
    np.testing.assert_array_equal(frozen["hits"],previous["price_0.953_hits"].ravel())
    np.testing.assert_array_equal(frozen["pages"],previous["price_0.953_pages"].ravel())
    # The calibration selection above is immutable. Test-set minima are diagnostic only.
    grid = test.grid()
    np.savez_compressed(raw/"heldout.npz", **grid)
    selected = dict(calibrated=lookup(grid,choice["ratio"],choice["depth"]),
                    envelope=best(grid,CFG["test_target"]),
                    matched_envelope=best(grid,frozen["hits"].mean()/10),
                    historical=lookup(grid,1.8,34),
                    upstream_default=lookup(grid,10000.,64))
    results = {"learned": frozen}
    for label,pt in selected.items():
        results[label] = test.validate_point(test.mask(pt),pt)
    np.testing.assert_array_equal(results["historical"]["hits"],previous["fixed_34_hits"].ravel())
    np.testing.assert_array_equal(results["historical"]["pages"],previous["fixed_34_pages"].ravel())
    (raw/"comparators.json").write_text(json.dumps(selected,indent=2)+"\n")
    np.savez_compressed(raw/"points.npz", **{label+"_"+k:v
                        for label,stats in results.items() for k,v in stats.items()})
    for label,stats in results.items():
        print(label,selected.get(label,{}),stats["hits"].mean()/10,stats["pages"].mean()/B)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw",type=Path)
    run(parser.parse_args().raw)
