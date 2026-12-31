"""Constructed top-10 by cosine with at most one training paper per subject and year."""
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import coo_matrix

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parents[1]/"build/anns-relational-probes/arxiv.zip"
SHA="49f85c801589ecdcc52cfaca99693aaea7b8af16a9ac3f41dd85a5f3193fe276"
K=10
WIDTH=64
BUDGET=256
SEED=715223
NQUERY=48


def load():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()==SHA
    with ZipFile(ARCHIVE) as z:
        def read(path,dtype):
            with z.open("arxiv/"+path+".csv.gz") as raw, gzip.GzipFile(fileobj=raw) as f:
                return np.loadtxt(f,dtype=dtype,delimiter=",")
        return (read("raw/node-feat",float),read("raw/node-label",int),read("raw/node_year",int),
                np.sort(read("split/time/train",int)),np.sort(read("split/time/test",int)))


def match(cells,k):
    # k real-to-real assignments; all other rows/columns match dummy nodes.
    a,b=cells.shape
    weight=np.zeros((a+b-k,a+b-k),dtype=float)
    weight[:a,:b]=cells
    weight[a:,b:]=-np.inf
    rows,cols=linear_sum_assignment(weight,maximize=True)
    real=(rows<a)&(cols<b)
    ix=rows[real]*b+cols[real]
    assert len(ix)==k
    return ix,float(cells.ravel()[ix].sum())


class Matcher:
    def __init__(self,a,b,ids):
        self.a=int(a.max())+1
        self.b=int(b.max())+1
        self.pairs=a*self.b+b
        self.ids=ids
        cells=np.arange(self.a*self.b)
        self.lhs=coo_matrix((-np.ones(3*len(cells)),(np.repeat(cells,3),
            np.column_stack((cells//self.b,self.a+cells%self.b,np.full(len(cells),self.a+self.b))).ravel())),
            shape=(len(cells),self.a+self.b+1)).tocsr()
        self.cost=np.r_[np.ones(self.a+self.b),K]

    def heads(self,values,indices=None):
        ix=np.arange(len(values)) if indices is None else indices
        groups=self.pairs[ix]
        val=values[ix]
        heads=np.full(self.a*self.b,-np.inf)
        np.maximum.at(heads,groups,val)
        tie=val==heads[groups]
        where=np.full(len(heads),len(values),dtype=int)
        # Train IDs are sorted, providing a stable tie rule within a pair.
        np.minimum.at(where,groups[tie],ix[tie])
        return heads.reshape(self.a,self.b),where

    def primal(self,values,indices=None):
        val,where=self.heads(values,indices)
        cells,obj=match(val,K)
        return where[cells],obj

    def dual(self,values,indices):
        scores=self.heads(values,indices)[0].ravel()
        mask=np.isfinite(scores)
        d=linprog(self.cost,A_ub=self.lhs[mask],b_ub=-scores[mask],
                  bounds=[(0,None)]*(self.a+self.b)+[(None,None)],method="highs")
        assert d.success,d.message
        u=d.x[:self.a];v=d.x[self.a:-1];lam=d.x[-1]
        prices=(u[:,None]+v[None,:]+lam).ravel()
        assert np.min(prices[mask]-scores[mask])>=-2e-7
        return prices,d.fun


def evaluate(m,x,q,tail_norm,qid):
    truth=x@q
    partial=x[:,:WIDTH]@q[:WIDTH]
    upper=partial+tail_norm*np.linalg.norm(q[WIDTH:])
    assert np.all(truth<=upper+1e-12)
    allidx=np.arange(len(x))
    actual,best=m.primal(truth)
    # An independently derived dual bounds every raw paper, including those omitted by pair collapse.
    full_prices,ub=m.dual(truth,allidx)
    assert np.max(truth-full_prices[m.pairs])<2e-7 and abs(ub-best)<2e-7
    plain=np.lexsort((allidx,-truth))[:K]
    a,b=np.divmod(m.pairs,m.b)
    pilot=m.primal(partial)[0]
    order=np.lexsort((allidx,-partial))
    seen0=np.zeros(len(x),bool)
    seen0[pilot]=True
    seen0[order[~seen0[order]][:64-K]]=True
    assert seen0.sum()==64
    first_prices,_=m.dual(truth,np.flatnonzero(seen0))
    pilot_optimistic=np.where(seen0,truth,upper)
    static_prices,_=m.dual(pilot_optimistic,allidx)
    heads=m.heads(partial)[1]
    is_proxy_head=np.zeros(len(x),bool)
    is_proxy_head[heads[heads<len(x)]]=True
    pilot_obj=m.primal(truth,np.flatnonzero(seen0))[1]

    def trial(policy):
        seen=seen0.copy()
        trace=[]
        matching_calls=0
        reprice_calls=0
        interval={"adaptive16":16,"adaptive":32,"adaptive64":64,"adaptive96":96}.get(policy,32)
        while int(seen.sum())<BUDGET:
            remaining=BUDGET-int(seen.sum())
            if policy=="static_proxy_matchings":
                # Run a sequence of disjoint best feasible slates without using
                # any of the exact scores acquired after the shared pilot.
                nominees,_=m.primal(partial,np.flatnonzero(~seen))
                matching_calls+=1
                new=nominees[np.lexsort((nominees,-partial[nominees]))][:remaining]
            elif policy in ("optimistic_matching","static_optimistic_matchings"):
                if policy=="optimistic_matching":
                    optimistic=np.where(seen,truth,upper)
                else:
                    # Keep pilot scores. Enumerate other optimistic alternative edges
                    # without receiving any later exact answer.
                    optimistic=np.where(seen & ~seen0,-np.inf,pilot_optimistic)
                nominees,_=m.primal(optimistic)
                matching_calls+=1
                new=nominees[~seen[nominees]]
                if len(new)==0:
                    break
                # If the final budget cuts through the current uncertain matching, use decreasing uncertainty.
                new=new[np.lexsort((new,-(upper[new]-partial[new])))][:remaining]
            else:
                if policy=="global":
                    priority=upper
                elif policy=="pair_heads_first":
                    priority=upper+4*is_proxy_head
                elif policy=="frozen_optimistic_prices":
                    priority=upper-static_prices[m.pairs]
                else:
                    if policy=="frozen" or (policy.startswith("adaptive") and not trace):
                        prices=first_prices
                    else:
                        prices,_=m.dual(truth,np.flatnonzero(seen))
                        reprice_calls+=1
                    priority=upper-prices[m.pairs]
                new=np.lexsort((allidx,-priority))
                new=new[~seen[new]][:min(interval,remaining)]
            seen[new]=True
            trace.append(new.tolist())
        result,obj=m.primal(truth,np.flatnonzero(seen))
        assert len(np.unique(a[result]))==len(np.unique(b[result]))==K and obj<=best+1e-10
        return dict(achieved=obj,per_item_regret=(best-obj)/K,
                    reference_id_hits=len(set(result)&set(actual)),exact_obj=abs(best-obj)<1e-10,
                    paid=int(seen.sum()),matching_choices=matching_calls,reprice_calls=reprice_calls),seen
    runs={}
    plans={}
    for p in ("global","pair_heads_first","static_proxy_matchings","frozen","frozen_optimistic_prices",
              "static_optimistic_matchings","adaptive16","adaptive","adaptive64","adaptive96","optimistic_matching"):
        runs[p],plans[p]=trial(p)
    return dict(qid=int(qid),unique_subjects_plain=int(len(np.unique(a[plain]))),unique_years_plain=int(len(np.unique(b[plain]))),
                unconstrained_mean=truth[plain].mean(),optimal_constrained_mean=best/K,pilot_mean=pilot_obj/K,
                head_solution_ids=m.ids[actual].tolist(),all_raw_dual_gap=ub-best,
                adaptive_vs_frozen_exchanged=int((plans["adaptive"]&~plans["frozen"]).sum()),
                optimistic_feedback_vs_static_exchanged=int((plans["optimistic_matching"]&~plans["static_optimistic_matchings"]).sum()),
                runs=runs)


def main():
    x,labels,years,train,test=load()
    assert len(train)==90941 and np.max(years[train])<=2017 and np.min(years[test])>=2019
    prior=np.random.default_rng(20261212).choice(test,size=256,replace=False)
    qids=np.random.default_rng(SEED).choice(np.setdiff1d(test,prior),size=NQUERY,replace=False)
    x/=np.linalg.norm(x,axis=1)[:,None]
    corpus=np.ascontiguousarray(x[train])
    _,a=np.unique(labels[train],return_inverse=True)
    actual_years,b=np.unique(years[train],return_inverse=True)
    matcher=Matcher(a,b,train)
    tail=np.linalg.norm(corpus[:,WIDTH:],axis=1)
    rows=[evaluate(matcher,corpus,x[q],tail,q) for q in qids]
    summary={}
    for p in rows[0]["runs"]:
        v=[r["runs"][p] for r in rows]
        summary[p]={k:float(np.mean([r[k] for r in v])) for k in v[0]}
    diff=np.array([r["runs"]["adaptive"]["achieved"]-r["runs"]["frozen"]["achieved"] for r in rows])/K
    bootstrap=np.random.default_rng(712).choice(diff,(10000,NQUERY),replace=True).mean(axis=1)
    assert abs(diff.mean()-(summary["frozen"]["per_item_regret"]-summary["adaptive"]["per_item_regret"]))<1e-10
    fixed_differences={}
    for name in ("frozen_optimistic_prices","adaptive96","adaptive64","adaptive","adaptive16","optimistic_matching"):
        d=np.array([(r["runs"][name]["achieved"]-r["runs"]["static_optimistic_matchings"]["achieved"])/K for r in rows])
        ci=np.quantile(np.random.default_rng(712).choice(d,(10000,NQUERY),replace=True).mean(axis=1),[.025,.975])
        fixed_differences[name]=dict(mean=float(d.mean()),paired_query_CI95=ci.tolist(),wins=int((d>1e-10).sum()),
                                     ties=int((abs(d)<=1e-10).sum()),losses=int((d< -1e-10).sum()))
    out=dict(dataset="ogbn-arxiv v1, exact official train/test time split; all years in the training split are included",
        official_url="https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv",sha256=SHA,
        constraints="Constructed slate of 10, at most one paper per primary arXiv subject and publication year; maximize total cosine similarity. It is not the OGB classification task or an observed user request.",
        method="Trial begins with the maximum-weight matching using first-64-coordinate proxy inner products plus the highest-proxy unseen items, totaling 64 paid full vector scores. All policies pay at most 256 exact scores and share the full 90,941-row 64-coordinate scan and per-row residual norms. All exact scores precomputed only to replay charged reveals and score ground truth. Global uses Cauchy-Schwarz upper bound. Pair_heads_first puts the highest proxy in each pair first. Static_proxy_matchings chooses disjoint feasible slates from remaining proxy scores without using later exact observations. Frozen and adaptive rank by upper bound minus LP prices; adaptive recalculates after each 32 extra scores. Optimistic_matching repeatedly solves the matching with exact revealed/upper unrevealed weights and evaluates uncertain chosen items. LP/solver operations not translated to latency.",
        q_seed=SEED,queries=NQUERY,corpus=len(train),dimensions=128,subjects=matcher.a,years=actual_years.tolist(),
        stronger_fixed_controls="Frozen_optimistic_prices obtains its initial prices from the entire upper-bound matrix, using exact scores wherever the common pilot observed a value. Static_optimistic_matchings retains the pilot as anchors and repeatedly solves this same optimistic assignment, removing previously proposed non-pilot edges without receiving any of their subsequent scores. Both additional plans can be generated without any feedback after the shared pilot.",
        occupied_attribute_pairs=int(len(np.unique(matcher.pairs))),first_coordinates=WIDTH,full_score_budget=BUDGET,
        plain_violates_subject=sum(r["unique_subjects_plain"]<K for r in rows),
        plain_violates_year=sum(r["unique_years_plain"]<K for r in rows),
        plain_violates_either=sum(min(r["unique_subjects_plain"],r["unique_years_plain"])<K for r in rows),
        mean_unique_subjects_in_plain=float(np.mean([r["unique_subjects_plain"] for r in rows])),
        mean_unique_years_in_plain=float(np.mean([r["unique_years_plain"] for r in rows])),
        pair_head_raw_certificates_passed=len(rows),max_abs_raw_objective_gap=max(abs(r["all_raw_dual_gap"]) for r in rows),
        mean_paid_exchange_frozen_vs_adaptive=float(np.mean([r["adaptive_vs_frozen_exchanged"] for r in rows])),
        policies_minus_static_optimistic_matchings_per_item=fixed_differences,
        maximum_new_exact_candidates_from_feedback_in_optimistic_matched_plan=max(r["optimistic_feedback_vs_static_exchanged"] for r in rows),
        adaptive_minus_frozen_per_item=dict(mean=float(diff.mean()),CI95=np.quantile(bootstrap,[.025,.975]).tolist(),
            wins=int((diff>1e-10).sum()),ties=int((abs(diff)<=1e-10).sum()),losses=int((diff< -1e-10).sum())),
        policies=summary,details=rows)
    (HERE/"result.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k!="details"},indent=2),flush=True)


if __name__=="__main__":
    main()
