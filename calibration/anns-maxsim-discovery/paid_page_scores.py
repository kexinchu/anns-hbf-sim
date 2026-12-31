"""Test whether scoring extra token rows on already requested pages changes later document verification."""
import argparse
import hashlib
import json

import numpy as np

from scifact_oracle import HERE, ROOT, load_data

PAGE = 4096
ROW = 192
SIZES = (128, 1024)
FINALISTS = (16,32,64)


def page_union(starts, ends, size):
    delta = np.bincount(starts,minlength=size+1) - np.bincount(ends+1,minlength=size+1)
    return delta.cumsum()[:size] > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--validation',action='store_true',help='repeat on 64 disjoint query IDs from the previous routing study')
    args = ap.parse_args()
    cache = ROOT/'build/anns-maxsim-discovery'
    arrays,gt,hashes = load_data(cache)
    reference = json.loads((HERE/'cell_doc_cover.json').read_text())
    source = json.loads((HERE/'scifact-oracle.json').read_text())
    queries = arrays['queries']
    lens = arrays['doclens']
    offsets = np.r_[0,np.cumsum(lens)]
    owner = np.repeat(np.arange(len(lens),dtype=np.int32),lens)
    with np.load(cache/'ivf-256-spherical-v1.npz') as ix:
        cells, centers = ix['ids'], ix['centers']
    ncell = len(centers)
    perm = np.argsort(owner*ncell + cells,kind='stable')
    layout = arrays['documents'][perm]
    cells = cells[perm]
    counts = np.bincount(owner*ncell+cells,minlength=len(lens)*ncell).reshape(-1,ncell)
    occupied = [np.flatnonzero(cs) for cs in counts]
    pa = (np.arange(len(layout),dtype=np.int64)*ROW)//PAGE
    pb = ((np.arange(len(layout),dtype=np.int64)+1)*ROW-1)//PAGE
    total_pages = int(pb[-1]+1)
    qids = [s['query_index'] for s in source['trials'][:reference['query_count']]]
    if args.validation:
        other = json.loads((HERE/'witness-route.json').read_text())
        extra = [r['query'] for r in other['trials'][:64]]
        assert not set(qids).intersection(extra)
        qids = extra
    trials = []
    for qi in qids:
        q = queries[qi,:arrays['query_lens'][qi]]
        sim = q @ centers.T
        proxy = np.empty(len(lens),dtype=np.float64)
        needed = np.zeros_like(counts,dtype=bool)
        for d,choices in enumerate(occupied):
            winners = choices[sim[:,choices].argmax(axis=1)]
            proxy[d] = sim[np.arange(len(q)),winners].sum(dtype=np.float64)
            needed[d,winners] = True
        order = np.lexsort((np.arange(len(lens)),-proxy))
        published = gt[(gt[:,0]==qi)&(gt[:,2]<=10)]
        gold = published[:,1].astype(int)
        for n in SIZES:
            ids = np.sort(order[:n])
            in_shortlist = np.zeros(len(lens),dtype=bool)
            in_shortlist[ids] = True
            required = needed[owner,cells] & in_shortlist[owner]
            if not args.validation:
                check = next(t for t in reference['trials'] if t['shortlist']==n and t['query_index']==qi)
                assert hashlib.sha256(order[:n].astype('<i4').tobytes()).hexdigest()==check['shortlist_sha256']
                assert int(required.sum()) == check['gather_required_rows']
            pages = page_union(pa[required],pb[required],total_pages)
            complete = pages[pa] & pages[pb] & in_shortlist[owner]
            assert np.all(complete[required])
            ref_rows = np.flatnonzero(in_shortlist[owner])
            starts = np.r_[0,lens[ids].cumsum()[:-1]]
            scores = q @ layout[ref_rows].astype(np.float32).T
            exact = np.maximum.reduceat(scores,starts,axis=1).sum(axis=0,dtype=np.float64)
            for d,value in zip(gold,published[:,3]):
                if in_shortlist[d]:
                    assert abs(exact[np.searchsorted(ids,d)]-value) < 3e-5
            trial = dict(query=qi,shortlist=n,shortlist_top10=int(np.isin(gold,ids).sum()),
                         first_stage_pages=int(pages.sum()),policies={})
            required_here = required[ref_rows]
            initial = np.maximum.reduceat(np.where(required_here[None,:],scores,-np.inf),starts,axis=1).sum(axis=0,dtype=np.float64)
            initial_rank = np.lexsort((ids,-initial))
            for name in ('requested_rows','resident_top2r','resident_top4r','all_resident_candidate_rows'):
                result = {}
                for r in FINALISTS:
                    cached = required_here.copy()
                    if name != 'requested_rows':
                        active = ids
                        if name in ('resident_top2r','resident_top4r'):
                            mult = 2 if name == 'resident_top2r' else 4
                            active = ids[initial_rank[:mult*r]]
                        cached |= complete[ref_rows] & np.isin(owner[ref_rows],active)
                    score = np.maximum.reduceat(np.where(cached[None,:],scores,-np.inf),starts,axis=1).sum(axis=0,dtype=np.float64)
                    assert np.isfinite(score).all() and np.all(score<=exact+1e-6)
                    rank = np.lexsort((ids,-score))
                    selected = rank[:r]
                    docs = ids[selected]
                    selected_pages = page_union(pa[offsets[docs]],pb[offsets[docs+1]-1],total_pages)
                    top = docs[np.lexsort((docs,-exact[selected]))[:10]]
                    paid = pages | selected_pages
                    # Count only the dots a policy would need; the exhaustive matrix serves as a replay oracle.
                    known_rows = np.add.reduceat(cached.astype(int),starts)
                    total_scored = int(cached.sum()+(lens[docs]-known_rows[selected]).sum())
                    result[r] = dict(hits=int(np.isin(top,gold).sum()),first_scored_rows=int(cached.sum()),pages=int(paid.sum()),
                                     extra_pages=int((selected_pages & ~pages).sum()), token_rows_scored=total_scored,
                                     finalists=docs.tolist(), top10=top.tolist())
                trial['policies'][name] = dict(budgets=result)
            # Give the original ranking the same compute budget as selective 2r scoring.
            # A second control also respects the selective policy's actual page count.
            known = np.add.reduceat(required_here.astype(int),starts)
            increment = lens[ids]-known
            for cap_pages in (False,True):
                result = {}
                for r in FINALISTS:
                    target = trial['policies']['resident_top2r']['budgets'][r]
                    nrows = int(required_here.sum())
                    touched = pages.copy()
                    npages = int(touched.sum())
                    selected = []
                    for local in initial_rank:
                        doc = ids[local]
                        portion = slice(pa[offsets[doc]],pb[offsets[doc+1]-1]+1)
                        extra = int((~touched[portion]).sum())
                        if nrows+increment[local] > target['token_rows_scored']:
                            break
                        if cap_pages and npages+extra > target['pages']:
                            break
                        selected.append(local)
                        nrows += int(increment[local])
                        npages += extra
                        touched[portion] = True
                    chosen = np.asarray(selected,dtype=int)
                    finalists = ids[chosen]
                    top = finalists[np.lexsort((finalists,-exact[chosen]))[:10]]
                    assert npages == int(touched.sum())
                    result[r] = dict(hits=int(np.isin(top,gold).sum()),pages=npages,extra_pages=npages-int(pages.sum()),
                                     first_scored_rows=int(required_here.sum()),token_rows_scored=nrows,
                                     finalists=finalists.tolist(),top10=top.tolist())
                label = 'expand_matched_rows_and_pages' if cap_pages else 'expand_matched_rows'
                trial['policies'][label] = dict(budgets=result)
            trials.append(trial)
    summary = {}
    for n in SIZES:
        ts = [r for r in trials if r['shortlist']==n]
        total = dict(all_shortlist_top10=sum(r['shortlist_top10'] for r in ts),
                     first_stage_pages=sum(r['first_stage_pages'] for r in ts), policies={})
        for name in ts[0]['policies']:
            stats = {}
            for k in FINALISTS:
                outcomes = [r['policies'][name]['budgets'][k] for r in ts]
                stats[k] = {key:sum(v[key] for v in outcomes) for key in ('hits','pages','extra_pages','token_rows_scored')}
            total['policies'][name] = stats
        summary[n] = total
    name = 'paid-page-scores-validation.json' if args.validation else 'paid-page-scores.json'
    (HERE/name).write_text(json.dumps(dict(source_sha256=hashes,query_ids=qids,summary=summary,trials=trials,
        additional_controls='Expand the initial unmodified shortlist in priority order until the next entire document would exceed the per-query 2r policy\'s actual dot budget; in the second control also impose its actual page budget. Costs are retrospective allowances, with no score/target leakage.',
        design='Same required document-cell protocol as cell_doc_cover, doc-major layout sorted by cell within each doc, stable original row order, exact 192-byte rows, aligned payload start. Charge all distinct 4KiB pages. Requested row policy scores all 32 positions on required original vectors. Surplus policies also score every complete already-resident row for all shortlisted docs or the best 2r/4r by the initial partial scores, where r is the final verification width. Rank by the resulting partial MaxSim sums, then score the chosen finalists fully from original vectors with cache reuse. Extra dots are counted. Common centroid work, routing directories, CPU/SSD/cache costs and dependencies are outside this accounting. Full scores serve as offline replay checks only. This tests returning extra evidence to finalist selection, not a native engine or comparison with a budget-matched learned reranker.'),indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
