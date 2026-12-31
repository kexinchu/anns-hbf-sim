"""Independently verify saved ranks, sampled exact scores, page counts and stability."""
import json
from pathlib import Path

import numpy as np

OUT = Path("build/tier-frontier/ivf")
queries = np.load("build/laion-ivf/graph-v1/query.npy", mmap_mode="r")
rows = []
for path in sorted(OUT.glob("*m.p*.w*.n*.npz")):
    size, p, width, n = [int(part.strip("mpwn")) for part in path.stem.split(".")]
    source = Path("build/laion-ivf/scale/data")
    corpus = np.memmap(source / f"{size}m.f16", mode="r", dtype="f2", shape=(size*1_000_000, 512))
    gt = np.load(source / f"{size}m.gt.npy")[256:256+n]
    with np.load(path) as data:
        answers, ids, counts = data["answers"], data["candidates"], data["scanned"]
        repeat = int(data["repeat"])
        truth = np.tile(gt, (repeat, 1))
        duplicate_slots = (np.diff(np.sort(ids,axis=1),axis=1)==0).sum(1)
        assert np.all(np.diff(np.sort(answers,axis=1),axis=1) != 0)
        if size != 1 or p != 4:
            assert np.all(duplicate_slots == 0)
        rec = (answers[:,:,None] == truth[:,None,:]).any(1).sum() / truth.size
        assert abs(rec - float(data["recall"])) < 1.e-12
        assert (counts >= 10).all() and (counts <= ids.shape[1]).all()
        if width != 32:
            assert np.all(counts == abs(width))
        # Strict distance comparison with a tolerance for FP32 reduction order.
        for r in np.linspace(0,len(ids)-1,40,dtype=int):
            scanned = ids[r,:counts[r]]
            d = ((np.array(corpus[scanned], dtype="f4") - queries[r % n])**2).sum(1)
            ranks = np.array([d[np.flatnonzero(scanned == a)[0]] for a in answers[r]])
            assert np.max(ranks) <= np.partition(d,9)[9] + 2.e-5
            assert (np.diff(ranks) >= -2.e-5).all()
        flat = data["pages"]
        stages = data["gpu_sw_ms"]
        offsets = data["offsets"].reshape(-1)  # shared trailing offset
        for group in range(len(stages)):
            q = slice(4*group,4*group+4)
            exact = np.unique(np.concatenate([a[:c]//4 for a,c in zip(ids[q], counts[q])]))
            span = flat[offsets[group*stages.shape[1]]:offsets[(group+1)*stages.shape[1]]]
            raw = span[span < size*250_000]
            assert np.array_equal(np.sort(raw), exact)
        rows.append(dict(point=path.stem,checked_answers=40,checked_page_sets=len(stages),
                         earliest_stop_fraction=float(np.mean(counts==96)) if width==32 else None,
                         score_counts=[int(counts.min()),int(counts.max())],recall=float(rec),
                         queries_with_duplicate_candidate_slots=int(np.sum(duplicate_slots>0)),
                         max_duplicate_slots=int(duplicate_slots.max())))
(OUT/"validation.json").write_text(json.dumps(rows, indent=2)+"\n")
print("verified",len(rows),"points")
