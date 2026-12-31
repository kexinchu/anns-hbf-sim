"""Aggregate paired batches and native coverage frontiers after threshold tuning."""
from pathlib import Path
import csv
import json
import sys

import numpy as np

EXPERIMENT = Path("experiments/E006_tuned-pruning")
CONFIG = json.loads((EXPERIMENT / "configs/grid.json").read_text())


def save(path,rows):
    with path.open("w",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(name):
    folder = EXPERIMENT / "results" / name / "raw"
    summary = json.loads((folder/"comparators.json").read_text())
    with np.load(folder/"heldout.npz") as raw:
        grid = dict(raw)
    obs = np.load(folder/"points.npz")
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    draws = rng.integers(0,256,(CONFIG["bootstrap_draws"],256))
    rows=[]
    learned = obs["learned_pages"].reshape(2,256).mean(0)
    picked = obs["learned_hits"].reshape(2,256,4).mean((0,2))/10
    for label in ["learned",*summary]:
        point = summary.get(label,{})
        pages = obs[label+"_pages"].reshape(2,256)
        hits = obs[label+"_hits"].reshape(2,256,4)
        coverage = hits.mean((0,2))/10
        pair = pages.mean(0)
        savings = 1 - learned[draws].sum(1)/pair[draws].sum(1)
        lower,upper = np.percentile(savings,[2.5,97.5])
        low_diff,high_diff = np.percentile((picked - coverage)[draws].mean(1),[2.5,97.5])
        rows.append(dict(label=label,ratio=point.get("ratio",""),depth=point.get("depth",""),
                         coverage=coverage.mean(),coverage1=hits[0].mean()/10,coverage2=hits[1].mean()/10,
                         pages_q=pages.mean()/4, pages_b4_p95=np.percentile(pages,95),
                         saves_relative_to_row=1-learned.sum()/pair.sum(),savings025=lower,savings975=upper,
                         paired_coverage_diff025=low_diff,paired_coverage_diff975=high_diff,
                         more_pages_batches=np.sum(learned>pair)))
    save(EXPERIMENT / "analysis" / f"{name}-table.csv",rows)
    front=[]
    best_hit=-1
    candidates = np.lexsort((-grid["hits"].ravel(),grid["pages"].ravel()))
    for idx in candidates:
        i,j = np.unravel_index(idx,grid["hits"].shape)
        cover = grid["hits"][i,j]
        if cover > best_hit:
            best_hit=cover
            front.append(dict(ratio=grid["ratios"][i],depth=grid["depths"][j],
                              coverage=cover/(10*int(grid["queries"])),pages_q=grid["pages"][i,j]/int(grid["queries"])))
    save(EXPERIMENT / "analysis" / f"{name}-envelope.csv",front)
    print(len(grid["ratios"]),len(grid["depths"]),len(front))


if __name__=="__main__":
    main(sys.argv[1])
