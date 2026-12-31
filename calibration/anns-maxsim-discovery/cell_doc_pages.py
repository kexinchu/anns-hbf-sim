"""Measure physical page unions, contiguous runs and break-even startup costs on fixed SciFact edges."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scifact_oracle import HERE, ROOT

CANDIDATES = (128, 1024)
CELLS = 256
ROW_BYTES = 192
UNITS = (64, 4096, 16384)


def io_counts(wanted):
    # Coalesce the selected row intervals first. Map their inclusive byte endpoints to units,
    # then union globally; a row straddling any unit boundary contributes to both units.
    boundaries = np.flatnonzero(np.diff(np.r_[False, wanted, False])).reshape(-1,2)
    starts = boundaries[:,0]*ROW_BYTES
    ends = boundaries[:,1]*ROW_BYTES
    count = int(np.count_nonzero(wanted))
    result = dict(rows=count, exact_bytes=count*ROW_BYTES, token_runs=len(starts), units={})
    for size in UNITS:
        left, right = starts//size, (ends+size-1)//size
        new = np.r_[True, left[1:]>right[:-1]]
        final = np.r_[new[1:], True]
        nr = int((right[final]-left[new]).sum())
        gaps = left[new][1:] - right[final][:-1]
        assert np.all(gaps > 0)
        # Bridging gap g costs g more unit reads and saves one startup. Each gap decision is independent.
        coalesced = {}
        for alpha in (1, 4, 16):
            bridge = gaps <= alpha
            paid = nr+int(gaps[bridge].sum())
            runs = int(new.sum()-bridge.sum())
            cost = (paid+alpha*runs)*size
            assert cost == size*(nr+alpha+np.minimum(gaps,alpha).sum())
            coalesced[str(alpha)] = dict(bytes=paid*size, runs=runs, bytes_plus_startups=cost)
        result["units"][str(size)] = dict(units=nr, runs=int(new.sum()), bytes=nr*size, coalesced=coalesced)
    assert result["units"]["64"]["units"] == count*3
    assert result["units"]["64"]["runs"] == len(starts)
    return result


def audit_page_math():
    # Include 192B lines crossing page boundaries and two ranges sharing a page.
    cells = np.array([0,1,21,22,30,77,84,85,86,4000,4001])
    mask = np.isin(np.arange(4010), cells)
    got = io_counts(mask)
    for block in UNITS:
        touched = sorted({i for r in cells for i in range((r*ROW_BYTES)//block, ((r+1)*ROW_BYTES-1)//block+1)})
        runs = 1+sum(b!=a+1 for a,b in zip(touched,touched[1:]))
        observed = got["units"][str(block)]
        assert (observed["units"],observed["runs"],observed["bytes"]) == (len(touched),runs,len(touched)*block)


def contrast(gb, gr, fb, fr):
    diff = gr-fr
    return dict(fine_bytes=gb, full_bytes=fb, fractional_bytes_saved=(fb-gb)/fb,
                fine_runs=gr, full_runs=fr, run_ratio=gr/fr, extra_runs=diff,
                break_even_extra_startup_bytes_per_run=(fb-gb)/diff if diff>0 else None)


def main(args):
    gold = json.loads((HERE/"cell_doc_cover.json").read_text())
    with np.load(args.cache/"ivf-256-spherical-v1.npz") as z:
        cells, centers = z["ids"], z["centers"]
    lens = np.load(args.cache/"doclens.npy")
    queries = np.load(args.cache/"queries.npy")
    qlens = np.load(args.cache/"query_lens.npy")
    raw = np.load(args.cache/"documents.npy", mmap_mode="r")
    assert raw.flags.c_contiguous and raw.shape==(len(cells),96) and raw.dtype.itemsize*96==ROW_BYTES
    owners = np.repeat(np.arange(len(lens)),lens)
    counts = np.bincount(owners*CELLS+cells,minlength=len(lens)*CELLS).reshape(-1,CELLS)
    occupied = [np.flatnonzero(row) for row in counts]
    # All three are alternative single copies with the same row payload, no item or page padding.
    natural = np.arange(len(cells))
    layouts = dict(original_document_order=natural,
                   document_then_cell=np.argsort(owners*CELLS+cells, kind="stable"),
                   cell_then_document=np.argsort(cells.astype(np.int64)*len(lens)+owners, kind="stable"))
    for idx in layouts.values():
        assert len(idx)==len(cells) and np.array_equal(np.sort(idx),natural)
    sample = list(dict.fromkeys(t["query_index"] for t in gold["trials"]))
    assert len(sample)==16
    prior = {(r["query_index"],r["shortlist"]):r for r in gold["trials"]}
    trials = []
    for qid in sample:
        q = queries[qid,:qlens[qid]]
        dots = q @ centers.T
        wanted = np.zeros_like(counts,dtype=bool)
        proxy = np.empty(len(lens), dtype=np.float64)
        for d,c in enumerate(occupied):
            winning = c[dots[:,c].argmax(axis=1)]
            proxy[d] = dots[np.arange(len(q)),winning].sum(dtype=np.float64)
            wanted[d,winning] = True
        order = np.lexsort((np.arange(len(lens)),-proxy))
        for n in CANDIDATES:
            shortlist = order[:n]
            ref = prior[(qid,n)]
            assert hashlib.sha256(shortlist.astype("<i4").tobytes()).hexdigest()==ref["shortlist_sha256"]
            candidate = np.zeros(len(lens),dtype=bool)
            candidate[shortlist] = True
            full = candidate[owners]
            fine = full & wanted[owners,cells]
            touched_cells = wanted[candidate].any(axis=0)[cells]
            assert np.count_nonzero(fine)==ref["gather_required_rows"] and np.count_nonzero(full)==ref["pure_document_rows"]
            assert np.count_nonzero(touched_cells)==ref["pure_cell_rows"] and int(wanted[candidate].sum())==ref["edges"]
            stats = {}
            for label, idx in layouts.items():
                stats[label] = dict(required_edges=io_counts(fine[idx]), all_candidate_documents=io_counts(full[idx]),
                                    all_incident_cells=io_counts(touched_cells[idx]))
                for size in UNITS:
                    micro = stats[label]["required_edges"]["units"][str(size)]
                    for control in ("all_candidate_documents","all_incident_cells"):
                        entire = stats[label][control]["units"][str(size)]
                        assert micro["bytes"] <= entire["bytes"]
            for size in UNITS:
                assert stats["original_document_order"]["all_candidate_documents"]["units"][str(size)] == stats["document_then_cell"]["all_candidate_documents"]["units"][str(size)]
            trials.append(dict(query_index=qid,shortlist=n,edge_count=ref["edges"],layouts=stats))
    summary = {}
    for n in CANDIDATES:
        cases = [t for t in trials if t["shortlist"]==n]
        out = {}
        for label in layouts:
            by_unit = {}
            for size in UNITS:
                def cell(row,action, metric):
                    return row["layouts"][label][action]["units"][str(size)][metric]
                def total(action,metric):
                    return sum(cell(r,action,metric) for r in cases)
                gb,gr=[total("required_edges",k) for k in ("bytes","runs")]
                controls = {}
                for action in ("all_candidate_documents", "all_incident_cells"):
                    fb,fr=[total(action,k) for k in ("bytes","runs")]
                    paired = [contrast(cell(r,"required_edges","bytes"),cell(r,"required_edges","runs"),
                                       cell(r,action,"bytes"),cell(r,action,"runs")) for r in cases]
                    controls[action] = dict(pooled=contrast(gb,gr,fb,fr),
                                            per_query_median_fraction_bytes_saved=float(np.median([v["fractional_bytes_saved"] for v in paired])),
                                            fine_strictly_fewer_bytes_queries=sum(v["fractional_bytes_saved"]>0 for v in paired),
                                            fine_strictly_more_runs_queries=sum(v["extra_runs"]>0 for v in paired))
                controls["gap_coalescing"] = {}
                for alpha in (1, 4, 16):
                    def paid(plan, action, col):
                        return sum(r["layouts"][plan][action]["units"][str(size)]["coalesced"][str(alpha)][col] for r in cases)
                    action = "required_edges"
                    gv = paid(label,action,"bytes_plus_startups")
                    fv = paid(label,"all_candidate_documents","bytes_plus_startups")
                    assert gv <= fv
                    # Controls can choose whichever SINGLE physical layout is best for the whole query stream.
                    # Additionally allow each query, on that layout, to select the cheaper doc/cell bulk scan.
                    alt = {}
                    for plan in layouts:
                        alt[plan] = sum(min(r["layouts"][plan][a]["units"][str(size)]["coalesced"][str(alpha)]["bytes_plus_startups"]
                                            for a in ("all_candidate_documents","all_incident_cells")) for r in cases)
                    controls["gap_coalescing"][alpha] = dict(fine_bytes=paid(label,action,"bytes"),
                            fine_runs=paid(label,action,"runs"), fine_bytes_plus_startups=gv,
                            full_documents_bytes_plus_startups=fv, fraction_saved_vs_same_layout_full=1-gv/fv,
                            best_bulk_single_layout=min(alt,key=alt.get),
                            best_bulk_bytes_plus_startups=min(alt.values()),
                            fraction_saved_vs_best_bulk_single_layout=1-gv/min(alt.values()))
                by_unit[size] = controls
            out[label] = by_unit
        summary[n] = out
    result = dict(dataset=gold["dataset"],model=gold["model"],query_indices=sample,shortlist_sizes=CANDIDATES,
                  reference_cover_result_sha256=hashlib.sha256((HERE/"cell_doc_cover.json").read_bytes()).hexdigest(),
                  vectors="96 FP16 = 192 bytes per original token row; all three layouts model alternative single copies of the same token vectors in a flat payload starting at byte zero. No extraneous headers or alignment gaps. Raw .npy header excluded. All query positions and winners are identical to cell_doc_cover.json and shortlist/demand row counts were cross-checked per query.",
                  layouts="Use source token order, stable sort by (document, token IVF cell), or stable sort by (token IVF cell, document). In the latter two layouts equal-cell tokens within a document retain original order. No duplication or paid directory modeled; higher-level postings are needed to find the rows.",
                  measured="Within each query and action, union all selected physical units across ALL requested rows/documents/cells and coalesce adjacent units without reading intervening holes. A straddling row includes every overlapping unit, and a referenced final partial page is charged a full page. Add per-query budgets with a fresh cache for each query. Counts are logical layout effects, not measured cache misses, storage latency or ranking quality.",
                  break_even="Costs = bytes + alpha * number_of_contiguous_runs; alpha has equivalent byte units. When fine gather introduces extra runs, pooled alpha=(B_full-B_fine)/(R_fine-R_full) is break-even. For equal or fewer runs, null indicates that no nonnegative startup cost makes fine gather strictly worse in this model. The separate gap_coalescing control optimally bridges gaps when the extra unit bytes cost no more than one startup, for alpha of 1, 4 or 16 physical units. Compare also with the best single-layout bulk strategy choosing full documents or full cells per query. No device latency is inferred.",
                  summary=summary,trials=trials)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    for n,row in summary.items():
        for name,v in row.items():
            print(n,name,[(size,round(r["all_candidate_documents"]["pooled"]["fractional_bytes_saved"],4),
                           round(r["all_candidate_documents"]["pooled"]["run_ratio"],3),
                           r["all_candidate_documents"]["pooled"]["break_even_extra_startup_bytes_per_run"]) for size,r in v.items()],flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"cell_doc_pages.json")
    parser.add_argument("--cache",type=Path,default=ROOT/"build/anns-maxsim-discovery")
    audit_page_math()
    main(parser.parse_args())
