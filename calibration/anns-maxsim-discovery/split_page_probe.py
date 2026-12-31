"""Split requested SciFact (document, token-cell) pages into a pilot and a selected continuation."""
import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from paid_page_scores import PAGE, ROW, page_union
from scifact_oracle import HERE, ROOT, load_data


K, VERIFY = 1024, 32
METHODS = ("centroid", "feedback")
WIDTHS = (256, 512)


class PageReader:
    """Read aligned page bytes from one array into a private query-local cache."""
    def __init__(self, source, rows, pa, pb, owner, starts, q):
        self.source, self.rows = source, rows
        self.pa, self.pb, self.owner, self.starts, self.q = pa, pb, owner, starts, q
        self.cache = np.empty_like(source)
        self.loaded = np.zeros(len(source), dtype=bool)
        self.scored = np.zeros(len(rows), dtype=bool)
        self.dots = np.full((len(q),len(rows)), -np.inf, dtype=np.float32)

    def fetch_score(self, requested, active):
        paid = page_union(self.pa[requested], self.pb[requested], len(self.loaded))
        new_pages = paid & ~self.loaded
        self.cache[new_pages] = self.source[new_pages]
        self.loaded |= paid
        complete = self.loaded[self.pa] & self.loaded[self.pb]
        assert np.all(complete[requested])
        new_rows = np.flatnonzero(complete & active[self.owner] & ~self.scored)
        vectors = self.cache.ravel()[:self.source.token_count*ROW].view(np.float16).reshape(-1,self.q.shape[1])
        for first in range(0,len(new_rows),8192):
            batch = new_rows[first:first+8192]
            self.dots[:,batch] = self.q @ vectors[self.rows[batch]].astype(np.float32).T
        self.scored[new_rows] = True
        return dict(pages=int(new_pages.sum()), rows=len(new_rows))

    def maxima(self):
        return np.maximum.reduceat(self.dots, self.starts, axis=1)


class PackedPages(np.ndarray):
    """Full-page padded view with the number of valid 192-byte token records."""
    token_count: int


def shortlist(q,centers,counts,occupied):
    sim = q @ centers.T
    proxy = np.empty(len(counts), dtype=np.float64)
    desired = np.zeros_like(counts,dtype=bool)
    pilot = np.empty(len(counts),dtype=np.int32)
    pos = np.arange(len(q))
    for d, choices in enumerate(occupied):
        chosen = choices[np.argmax(sim[:,choices],axis=1)]
        desired[d,chosen] = True
        proxy[d] = np.sum(sim[pos,chosen],dtype=np.float64)
        pilot[d] = np.bincount(chosen,minlength=len(centers)).argmax()
    order = np.lexsort((np.arange(len(counts)),-proxy))
    return np.sort(order[:K]), proxy, desired, pilot, sim


def run_query(q, centers, counts, occupied, offsets, owner, cells, source, released, existing):
    docs, orig, desired, pilot, sim = shortlist(q,centers,counts,occupied)
    ref = np.flatnonzero(np.isin(owner,docs))
    local = np.searchsorted(docs,owner[ref])
    short_cells = cells[ref]
    pa, pb = ref*ROW//PAGE, ((ref+1)*ROW-1)//PAGE
    starts = np.r_[0,np.diff(offsets)[docs].cumsum()[:-1]]
    all_active = np.ones(K,dtype=bool)
    needed = desired[docs[local],short_cells]
    pilot_rows = (pilot[docs[local]] == short_cells)
    assert np.all(needed[pilot_rows])
    gold = released[:,1].astype(int)
    truth = dict(zip(gold,released[:,3]))
    assert int(np.isin(gold,docs).sum()) == existing["shortlist_top10"]

    def new_reader():
        return PageReader(source,ref,pa,pb,local,starts,q)

    def finish(reader, active, stage1, stage2):
        evidence = reader.maxima().sum(axis=0,dtype=np.float64)
        eligible = np.flatnonzero(active)
        shortlist_order = np.lexsort((docs[eligible],-evidence[eligible]))
        verified = eligible[shortlist_order[:VERIFY]]
        before_final = reader.loaded.copy()
        finalists = np.zeros(K,dtype=bool)
        finalists[verified] = True
        final = reader.fetch_score(finalists[local],finalists)
        assert np.all(reader.scored[finalists[local]])
        accurate = reader.maxima()[:,verified].sum(axis=0,dtype=np.float64)
        assert all(abs(v-truth[d])<3e-5 for d,v in zip(docs[verified],accurate) if d in truth)
        returned = docs[verified[np.lexsort((docs[verified],-accurate))[:10]]]
        stages = [stage1,stage2,final]
        assert sum(x["pages"] for x in stages) == reader.loaded.sum()
        assert sum(x["rows"] for x in stages) == reader.scored.sum()
        result = dict(pilot=stage1, continuation=stage2, verification=final,
                      unique_pages=int(reader.loaded.sum()),
                      token_dots=int(reader.scored.sum()*len(q)),
                      finalist_ids=docs[verified].tolist(), returned=returned.tolist(),
                      hits=int(np.isin(returned,gold).sum()),
                      winners_remaining_after_m=int(np.isin(gold,docs[eligible]).sum()))
        return result, before_final

    full = new_reader()
    fetched = full.fetch_score(needed,all_active)
    direct,_ = finish(full,all_active,dict(pages=0,rows=0),fetched)
    control = existing["policies"]["all_resident_candidate_rows"]["budgets"][str(VERIFY)]
    assert direct["unique_pages"] == control["pages"] and direct["hits"] == control["hits"]
    assert direct["token_dots"] == control["token_rows_scored"] * len(q)
    assert direct["returned"] == control["top10"] and direct["finalist_ids"] == control["finalists"]
    del full
    modes = {"direct_all":direct}
    fixed_rank = np.lexsort((docs,-orig[docs]))
    for n in (256,375,384,512,597,768):
        # A fixed plan need not pay the pilot on candidates it already knows
        # will be discarded. Open only cells nominated for these n documents.
        fixed = new_reader()
        active = np.zeros(K,dtype=bool)
        active[fixed_rank[:n]] = True
        paid = fixed.fetch_score(needed & active[local],active)
        modes[f"direct_{n}"], _ = finish(fixed,active,dict(pages=0,rows=0),paid)
        del fixed
    changes = {}
    pilot_order = None
    for width in WIDTHS:
        masks = {}
        pages = {}
        for method in METHODS:
            reader = new_reader()
            first = reader.fetch_score(pilot_rows,all_active)
            pilot_pages = reader.loaded.copy()
            # Every component may use a raw token found for another component.
            # Keep centroid representatives for cells that still have unscored
            # rows. This is an estimator without a guaranteed score bound.
            if method == "feedback" and pilot_order is None:
                unseen = np.zeros((K, len(centers)),dtype=bool)
                unseen[local[~reader.scored],short_cells[~reader.scored]] = True
                est = reader.maxima().astype(np.float64)
                for d,u in enumerate(unseen):
                    if u.any():
                        est[:,d] = np.maximum(est[:,d], sim[:,u].max(axis=1))
                pilot_order = np.lexsort((docs,-est.sum(axis=0,dtype=np.float64)))
            rank = np.lexsort((docs,-orig[docs])) if method == "centroid" else pilot_order
            active = np.zeros(K,dtype=bool)
            active[rank[:width]] = True
            masks[method] = active
            second = reader.fetch_score(needed & active[local],active)
            value, paid = finish(reader,active,first,second)
            pages[method] = paid & ~pilot_pages
            modes[f"{method}_{width}"] = value
            del reader
        a,b = masks["centroid"], masks["feedback"]
        p0,p1 = pages["centroid"],pages["feedback"]
        assert int((a & ~b).sum()) == int((b & ~a).sum())
        changes[str(width)] = dict(changed_docs_each_way=int((b & ~a).sum()),
            continuation_pages_both=int((p0 & p1).sum()),centroid_only_pages=int((p0 & ~p1).sum()),
            feedback_only_pages=int((p1 & ~p0).sum()))
    return dict(shortlist_hits=int(np.isin(gold,docs).sum()),methods=modes,changes=changes)


def summarize(rows):
    groups = {}
    for name in rows[0]["methods"]:
        vals = [r["methods"][name] for r in rows]
        totals = {key:sum(v[key] for v in vals) for key in
            ("unique_pages","token_dots","hits","winners_remaining_after_m")}
        for stage in ("pilot","continuation","verification"):
            totals[stage] = {k:sum(v[stage][k] for v in vals) for k in ("pages","rows")}
        groups[name] = totals
    delta = {}
    boot = np.random.default_rng(20261216).integers(len(rows),size=(5000,len(rows)))
    for width in WIDTHS:
        diffs = np.array([r["methods"][f"feedback_{width}"]["hits"]-r["methods"][f"centroid_{width}"]["hits"] for r in rows])
        delta[str(width)] = {k:sum(r["changes"][str(width)][k] for r in rows) for k in rows[0]["changes"][str(width)]}
        delta[str(width)].update(hit_change=int(diffs.sum()),
            recall_difference_percentage_points=float(10*diffs.mean()),
            query_bootstrap_95_points=np.quantile(10*diffs[boot].mean(axis=1),[.025,.975]).tolist(),
            queries_better_equal_worse=[int((diffs>0).sum()),int((diffs==0).sum()),int((diffs<0).sum())])
    against_fixed = {}
    for m, controls in ((256,(256,375,384,512)),(512,(512,597,768))):
        f = f"feedback_{m}"
        for width in controls:
            direct = f"direct_{width}"
            d = np.array([r["methods"][f]["hits"]-r["methods"][direct]["hits"] for r in rows])
            against_fixed[f"{f}_minus_{direct}"] = dict(hit_change=int(d.sum()),
                recall_delta_points=float(10*d.mean()),
                query_bootstrap_95_points=np.quantile(10*d[boot].mean(axis=1),[.025,.975]).tolist(),
                additional_distinct_pages=groups[f]["unique_pages"]-groups[direct]["unique_pages"],
                additional_token_dots=groups[f]["token_dots"]-groups[direct]["token_dots"])
    return dict(queries=len(rows),against_fixed=against_fixed,obtainable_hits=sum(r["shortlist_hits"] for r in rows),
                methods=groups, second_stage_change=delta)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--primary-only",action="store_true")
    args = ap.parse_args()
    cache = ROOT/"build/anns-maxsim-discovery"
    a, gt, hashes = load_data(cache)
    with np.load(cache/"ivf-256-spherical-v1.npz") as ix:
        native,centers = ix["ids"],ix["centers"]
    lens = a["doclens"]
    offsets = np.r_[0,np.cumsum(lens)]
    owner = np.repeat(np.arange(len(lens),dtype=np.int32),lens)
    counts = np.bincount(owner*len(centers)+native,minlength=len(lens)*len(centers)).reshape(-1,len(centers))
    occupied = [np.flatnonzero(cs) for cs in counts]
    perm = np.argsort(owner*len(centers)+native,kind="stable")
    cells = native[perm]
    assert np.array_equal(owner,owner[perm])
    data = a["documents"][perm]
    total_bytes = data.nbytes
    raw = np.zeros(((total_bytes+PAGE-1)//PAGE, PAGE),np.uint8).view(PackedPages)
    raw.token_count = len(data)
    raw.ravel()[:total_bytes] = data.view(np.uint8).ravel()
    del data
    out = dict(source_sha256=hashes,page_bytes=PAGE,vector_bytes=ROW,shortlist=K,finalists=VERIFY,
        design="Single stable doc-then-token-cell embedding copy. All arms share the 1024 nearest documents by centroid MaxSim. The pilot loads one represented cell per shortlisted document, chosen by the most query-position nominations, ties lowest cell ID. It scores all 32 positions against every complete row in the paid pages belonging to the shortlist. A ranks the M documents by original centroid MaxSim. B uses the maximum of observed raw scores and the strongest centroid for cells still containing unscored rows, summed over positions. Both next load all remaining previously nominated cells for their M; all already resident complete rows in those M can be used. Rank within M by the sum of raw per-position maxima so far; fully verify the top 32 from raw bytes. The direct controls select their 256/375/384/512/597/768 or all 1024 documents solely by original centroid MaxSim, fetch every cell nominated for those selected documents immediately, score every already resident selected row, then verify 32. They pay no pilot for the other documents.",
        units="Each policy reads and copies every distinct aligned 4KiB page once from an in-memory byte image to a private cache, then scores only rows whose complete bytes have arrived (192-byte FP16 token rows can span two pages). Each logical token dot is a 96-component FP32 inner product with one query position. Dots are cached across phases. Costs exclude centroid/routing directory work, allocation, disk/controller or device timing. M and verification width are matched; page and dot counts may differ. Recall is against released exact MaxSim Top-10; this is a fixed-shortlist experiment.",
        fixed_width_selection="The 256/384/512/768/1024 static widths are the coarse controls. Added 375 and 597 after the original run by linearly interpolating the primary 16-query total page and dot counts between bracketing static widths to the feedback budget; take the smaller of the two widths and floor. No labels enter this width calculation. Report observed costs separately on the 64 queries; these are aggregate approximate budget matches, not equal per-query limits.",
        direct_control="Per query assert equality to the earlier direct-all-resident arm for predicted finalist order, returned top-10, number of pages and number of dots.", samples={})
    for label,filename in (("primary16","paid-page-scores.json"),("validation64","paid-page-scores-validation.json")):
        if args.primary_only and label!="primary16":
            continue
        old = json.loads((HERE/filename).read_text())
        old_rows = {t["query"]:t for t in old["trials"] if t["shortlist"]==K}
        rows = []
        for qid in old["query_ids"]:
            q = a["queries"][qid,:a["query_lens"][qid]]
            release = gt[(gt[:,0]==qid)&(gt[:,2]<=10)]
            row = run_query(q,centers,counts,occupied,offsets,owner,cells,raw,release,old_rows[qid])
            rows.append(dict(query=qid,**row))
            if len(rows)%8==0:
                print(label,len(rows),flush=True)
        out["samples"][label] = dict(summary=summarize(rows),trials=rows)
        path = HERE/"split_page_probe.json"
        temp = path.with_suffix(".part")
        temp.write_text(json.dumps(out,indent=2)+"\n")
        temp.replace(path)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
