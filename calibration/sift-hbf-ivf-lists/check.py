"""Reconstruct returned pages, shortlist and scores from original TexMex records."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from prepare import DATA, HERE, PAGE, SIFT, digest


def texmex(path, width, dtype):
    original = np.memmap(path,mode="r",dtype="<i4").reshape(-1,width+1)
    assert np.all(original[:,0] == width)
    return original[:,1:].view(dtype)


def verify(args):
    result = json.loads((args.out/"result.json").read_text())
    image = result["image"]
    list_base = image["list_base"]
    assert digest(args.data/"sift_base.fvecs") == image["raw_base_sha256"]
    vectors = texmex(args.data/"sift_base.fvecs",128,"<f4")
    queries = texmex(args.data/"sift_query.fvecs",128,"<f4")
    truth = texmex(args.data/"sift_groundtruth.ivecs",100,"<i4")
    centers = np.load(args.sift/"centers.npy")
    order = np.load(args.sift/"by-cell.npy",mmap_mode="r")
    starts = np.load(args.sift/"starts.npy")
    sizes = np.diff(starts)
    labels = np.full(len(order),-1,dtype="<i4")
    labels[order] = np.repeat(np.arange(len(sizes)),sizes)
    assert not (labels < 0).any()
    assert hashlib.sha256(labels.tobytes()).hexdigest() == image["labels_sha256"]
    assert hashlib.sha256(centers.tobytes()).hexdigest() == image["centers_sha256"]
    first = np.r_[list_base, list_base+np.cumsum((sizes*40+PAGE-1)//PAGE)]
    assert first[-1]-list_base == image["list_pages"]
    canonical = []
    checksums = {}
    for qid in range(4):
        q = queries[qid]
        coarse_d = np.sum((centers-q)**2,axis=1)
        cells = sorted(range(len(centers)),key=lambda c:(coarse_d[c],c))[:8]
        pages = []
        pool = []
        for c in cells:
            ids = order[starts[c]:starts[c+1]].astype("<i8")
            assert np.all(np.diff(ids)>0)
            codes = vectors[ids,::4].astype("u1")
            assert np.array_equal(vectors[ids,::4],codes)
            contents = codes.tobytes() + ids.tobytes()
            contents += bytes(-len(contents)%PAGE)
            for i, j in enumerate(range(0,len(contents),PAGE)):
                p = int(first[c]+i)
                pages.append(p)
                value = hashlib.sha256(contents[j:j+PAGE]).hexdigest()
                assert checksums.setdefault(p,value) == value
            pool.extend(ids.tolist())
        def dist(i):
            delta = vectors[i,::4]-q[::4]
            return int(np.dot(delta,delta)),i
        ranked = sorted(pool,key=dist)[:256]
        def exact(i):
            delta = vectors[i]-q
            return int(np.dot(delta,delta)),i
        answer = sorted(ranked,key=exact)[:10]
        vec_pages = sorted({i//8 for i in ranked})
        for p in vec_pages:
            checksums[p] = hashlib.sha256(vectors[p*8:p*8+8].tobytes()).hexdigest()
        canonical.append((cells,ranked,answer,pages,vec_pages,len(pool)))
    check = {}
    images = set()
    for tag in result["cases"]:
        case = json.loads((args.out/(tag+".json")).read_text())
        images.add((case["image_sha256"],case["page_map_sha256"]))
        ledger = args.out/case["ledger"]
        assert digest(ledger) == case["ledger_sha256"]
        page_returns = defaultdict(list)
        group_times = {}
        with gzip.open(ledger,"rt") as f:
            for row in csv.DictReader(f,delimiter="\t"):
                key = int(row["query"]),row["stage"]
                page = int(row["page"])
                assert row["sha256"] == checksums[page]
                page_returns[key].append(page)
                times = int(row["offered_ps"]),int(row["group_done_ps"])
                assert group_times.setdefault(key,times) == times
        counts = Counter()
        previous = 0
        for q in case["cases"]:
            i = q["qid"]
            cells,ranked,answer,list_pages,vec_pages,entries = canonical[i]
            assert (q["cells"],q["ordered_candidates"],q["answer"],q["list_entries"]) == (cells,ranked,answer,entries)
            assert q["official_hits"] == len(set(answer)&set(truth[i,:10]))
            assert q["begin_ps"] == previous
            for stage,expected in (("list",list_pages if case["mode"]=="device" else []),("vector",vec_pages)):
                rows = page_returns.pop((i,stage),[])
                assert sorted(rows) == sorted(expected)
                counts[stage] += len(rows)
                assert len(rows) == q[stage+"_pages"]
                if rows:
                    start,end = group_times.pop((i,stage))
                    assert start == previous and end-start == q[stage+"_ps"]
                    previous = end
                else: assert q[stage+"_ps"] == 0
            assert previous == q["end_ps"]
        assert not page_returns and not group_times
        check[tag] = dict(verified_list_returns=counts["list"],verified_vector_returns=counts["vector"],
                          verified_ordered_shortlists=4,verified_ordered_top10=4)
    assert images == {(image["image_sha256"],image["page_map_sha256"])}
    return dict(cases=check, distinct_list_pages_verified=sum(p>=list_base for p in checksums),
                distinct_vector_pages_verified=sum(p<list_base for p in checksums),
                total_page_returns=sum(c["verified_list_returns"]+c["verified_vector_returns"] for c in check.values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--sift",type=Path,default=SIFT)
    cli.add_argument("--out",type=Path,default=HERE)
    args = cli.parse_args()
    report = verify(args)
    (args.out/"independent.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)
