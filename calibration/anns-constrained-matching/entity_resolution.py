"""Test independent and matching-guided candidate widening on the full public DBLP-ACM catalogs."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
from collections import Counter
from urllib.request import urlretrieve

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[1]/"build/anns-constrained-matching-er"
SOURCE="https://dbs.uni-leipzig.de/files/datasets/DBLP-ACM.zip"
SHA="e37e7ed8e06722499e6d9e94583fdec279207b13ce6270a37595b6a5d594bc40"
THRESHOLD=.35
DIMS=64
CAP=8
SEED=20261222

def corpus():
    CACHE.mkdir(exist_ok=True,parents=True)
    arc=CACHE/"DBLP-ACM.zip"
    if not arc.exists():urlretrieve(SOURCE,arc)
    assert hashlib.sha256(arc.read_bytes()).hexdigest()==SHA
    with zipfile.ZipFile(arc) as z:
        def read(name):
            with z.open(name) as raw,io.TextIOWrapper(raw,encoding="latin1",newline="") as f:
                return list(csv.DictReader(f))
        left,right,mapped=read("DBLP2.csv"),read("ACM.csv"),read("DBLP-ACM_perfectMapping.csv")
    def ids(rows):
        mapping={r["id"]:j for j,r in enumerate(rows)}
        assert len(rows)==len(mapping)
        return mapping
    dl,dr=ids(left),ids(right)
    pairs=[(dl[r["idDBLP"]],dr[r["idACM"]]) for r in mapped]
    left_conflicts=sum(v>1 for v in Counter(l for l,_ in pairs).values())
    right_conflicts=sum(v>1 for v in Counter(r for _,r in pairs).values())
    assert len(pairs)==len(set(pairs))==2224 and left_conflicts==right_conflicts==0
    return left,right,set(pairs),[left_conflicts,right_conflicts]

def features(left,right):
    # Exactly one lexical vector per record, same basis for both catalogs.
    # ID, release order, labels, year and venue are unavailable to this score.
    joined=[(r["title"]+" "+r["authors"]).strip() for r in left+right]
    model=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,4),strip_accents="unicode",
                          lowercase=True,sublinear_tf=True,dtype=np.float32)
    x=model.fit_transform(joined)
    coarse=normalize(TruncatedSVD(n_components=DIMS,n_iter=5,random_state=SEED).fit_transform(x))
    approx=coarse[:len(left)]@coarse[len(left):].T
    ranking=np.argsort(-approx,axis=1,kind="stable")
    # Offline truth only. Acquisition functions see at most the revealed prefix per row.
    exact=(x[:len(left)]@x[len(left):].T).toarray()
    return ranking,approx,exact,x.shape[1]

def solve(nl,nr,rows,cols,scores):
    valid=scores>THRESHOLD
    # Every left record has its own unmatched dummy. With a max-weight full row
    # assignment, all real positive-surplus edges compete with the same unit dummy.
    mat=sparse.csr_matrix((np.r_[1+scores[valid].astype(np.float64)-THRESHOLD,np.ones(nl)],
                          (np.r_[rows[valid],np.arange(nl)],np.r_[cols[valid],nr+np.arange(nl)])),shape=(nl,nr+nl))
    rr,cc=min_weight_full_bipartite_matching(mat,maximize=True)
    assert np.array_equal(rr,np.arange(nl))
    return np.where(cc<nr,cc,-1)

def revealed(depth,rank,truth):
    rows,j=np.nonzero(np.arange(CAP)<depth[:,None])
    cols=rank[rows,j]
    return rows,cols,truth[rows,cols]

def report(matching,rows,cols,full,gold,oracle):
    ids=np.flatnonzero(matching>=0)
    pairs=set(zip(ids,matching[ids]))
    gold_in_pool=len(gold&set(zip(rows,cols))) if rows is not None else len(gold)
    hits=len(pairs&gold)
    obj=float(np.sum(full[ids,matching[ids]].astype(np.float64)-THRESHOLD))
    return dict(pairs=len(pairs),truth_hits=hits,precision=hits/len(pairs),recall=hits/len(gold),
                f1=2*hits/(len(pairs)+len(gold)),truth_in_acquired_edges=gold_in_pool,
                objective=obj,optimality_gap=0.0 if oracle is None else oracle-obj)

def snapshot(depth,rank,full,shape):
    rows,cols,scores=revealed(depth,rank,full)
    match=solve(*shape,rows,cols,scores)
    active=match>=0
    current=np.full(len(match),THRESHOLD)
    current[active]=full[np.flatnonzero(active),match[active]]
    return match,current

def experiment():
    left,right,gold,conflict=corpus()
    nl,nr=len(left),len(right)
    rank,approx,full,dim=features(left,right)
    unit=np.ones(nl,dtype=np.int32)
    ri,ci=np.nonzero(full>THRESHOLD)
    complete=solve(nl,nr,ri,ci,full[ri,ci])
    oracle=report(complete,None,None,full,gold,None)
    # A separate dense assignment on zero-surplus nonedges matches the partial
    # objective: an optimal partial solution leaves only zero-surplus pairs among free endpoints.
    dense_surplus=np.maximum(full.astype(np.float64)-THRESHOLD,0.0)
    left_ref,right_ref=linear_sum_assignment(dense_surplus,maximize=True)
    dense_obj=float(dense_surplus[left_ref,right_ref].sum())
    assert abs(oracle["objective"]-dense_obj)<1e-8
    oracle["dense_solver_objective"]=dense_obj
    first,current=snapshot(unit,rank,full,(nl,nr))
    report_by_depth={}
    for d in (1,2,4,8):
        depth=d*unit
        rows,cols,scores=revealed(depth,rank,full)
        result=solve(nl,nr,rows,cols,scores)
        report_by_depth[str(d)]=report(result,rows,cols,full,gold,oracle["objective"])
    gold_left,gold_right=np.array(sorted(gold)).T
    raw_ranks=(rank[gold_left]==gold_right[:,None]).argmax(axis=1)+1
    assert np.all(rank[gold_left,raw_ranks-1]==gold_right)
    extra=nl  # Exactly one second candidate per left on average.
    chunks=[len(x) for x in np.array_split(np.arange(extra),4)]
    choices={}
    final_depth={}
    for name in ("uniform","frozen","updated"):
        depth=unit.copy()
        snapshots=[]
        freezes=current.copy()
        for budget in chunks:
            if name=="uniform":
                chosen=np.flatnonzero(depth==1)[:budget]
                depth[chosen]+=1
                snapshots.append({"paid":int(depth.sum())})
                continue
            if name=="updated":_,priority=snapshot(depth,rank,full,(nl,nr))
            else:priority=freezes
            # Score each unseen proxy rank by improvement over the row's actual
            # incumbent in the currently feasible matching (theta if unmatched).
            # Because a row's proxies decrease by rank, the global purchases
            # always extend prefixes. Stable (row, rank) tie breaking is explicit.
            row,pos=np.nonzero(np.arange(CAP)>=depth[:,None])
            gain=approx[row,rank[row,pos]]-priority[row]
            ordered=np.lexsort((pos,row,-gain))[:budget]
            selected=row[ordered]
            inc=np.bincount(selected,minlength=nl)
            assert all(depth[r]<=p<depth[r]+inc[r] for r,p in zip(selected,pos[ordered]))
            depth+=inc
            snapshots.append({"paid":int(depth.sum()),"recipient_rows":int((inc>0).sum()),
                              "extra_to_unassigned":int((priority[selected]==THRESHOLD).sum())})
        assert depth.sum()==2*nl and np.all((depth>=1)&(depth<=CAP))
        rows,cols,scores=revealed(depth,rank,full)
        match=solve(nl,nr,rows,cols,scores)
        summary=report(match,rows,cols,full,gold,oracle["objective"])
        summary.update(audit=snapshots,depth_histogram=np.bincount(depth,minlength=CAP+1).tolist())
        choices[name]=summary;final_depth[name]=depth.tolist()
    assert choices["uniform"]["objective"]==report_by_depth["2"]["objective"]
    changed=nl*2-sum(np.minimum(final_depth["frozen"],final_depth["updated"]))
    top_row=np.arange(nl); independent_best=np.argmax(full,axis=1)
    indep=set(zip(top_row,independent_best))
    valid=full[top_row,rank[:,0]]>THRESHOLD
    claims=Counter(rank[valid,0].tolist())
    result=dict(source=SOURCE,zip_sha256=SHA,n_left=nl,n_right=nr,known_pairs=len(gold),gt_conflicted_endpoints=conflict,
        feature="One joint-catalog unsupervised normalized char_wb TF-IDF 3–4 gram vector of title + authors, sublinear TF; 64 SVD components L2-normalized for cheap approximate ordering. Gold for evaluation only. Row-wise initial/exact lexical search scores, graph solver and oracle are distinct.",
        dims=dim,seed=SEED,threshold=THRESHOLD,objective="Partial 1:1 maximum sum of exact TFIDF cosine minus 0.35 per real edge; a left or right record may be unmatched.",
        budget="Every policy reveals 2616 initial and 2616 additional exact pair scores; per-left prefix at most 8. All future proxy ranks/values are equally available; their full-scan cost and matching runtime excluded. Updated recomputes incumbent before each of four chunks; frozen once before first chunk.",
        coarse_truth_candidates={str(k):int((raw_ranks<=k).sum()) for k in (1,2,4,8,16,32)},
        eligible_initial_claims=int(valid.sum()),contested_right_initially=sum(c>1 for c in claims.values()),
        left_records_in_initial_collisions=sum(c for c in claims.values() if c>1),initial_unassigned=int((first<0).sum()),
        label_hits_independent_full_top1=len(gold&indep),full_matching=oracle,fixed_depth=report_by_depth,
        equal_budget=choices,changed_exact_edges_updated_vs_frozen=int(changed),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/"entity-resolution.json").write_text(json.dumps(result,indent=2)+"\n")
    np.savez_compressed(CACHE/"depth-audit.npz",**{k:np.array(v) for k,v in final_depth.items()})
    print(json.dumps({k:result[k] for k in ("n_left","n_right","known_pairs","coarse_truth_candidates","full_matching","equal_budget","changed_exact_edges_updated_vs_frozen")},indent=2),flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=2):experiment()
