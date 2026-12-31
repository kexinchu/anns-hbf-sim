"""A paired promotion and anchor-eligibility factorial with one historical query per episode."""
import hashlib
import json
from pathlib import Path
import numpy as np
from probe import A,B,K,SEED,graph,load,ndcg,nominate

OUT=Path(__file__).resolve().parent
FRACTION=.05
SEED_HIST=20261222
LOOKAHEAD=256
H=64
EPISODE=4

def diversity(old_norm,known,shared,options):
    # Farthest-first, distance to the nearest materialized OLD embedding. The
    # candidates all come from the historical query's old ranks 65..320.
    source=np.r_[np.flatnonzero(known),shared]
    values=old_norm[options] @ old_norm[source].T
    closest=values.max(axis=1)
    sim=old_norm[options] @ old_norm[options].T
    chosen=[]
    for _ in range(H):
        pos=int(np.argmin(closest)) # tie -> earliest old rank
        chosen.append(int(options[pos]))
        closest=np.maximum(closest,sim[:,pos])
        closest[pos]=np.inf
    assert len(set(chosen))==H
    return np.asarray(chosen)

def costs(docs,words,tokens):
    return dict(docs=len(docs),words=int(words[docs].sum()),
                tokenizer_ids=int(tokens[docs].sum()) if tokens is not None else None)

def describe(delta,eps):
    episodes=np.unique(eps)
    # Paired percentile cluster bootstrap, weight each future query equally.
    sums=np.array([delta[eps==e].sum() for e in episodes])
    counts=np.array([(eps==e).sum() for e in episodes])
    ix=np.random.default_rng(SEED_HIST+9).integers(len(sums),size=(5000,len(sums)))
    means=sums[ix].sum(axis=1)/counts[ix].sum(axis=1)
    return dict(n=len(delta),total=float(sum(delta)),mean=float(np.mean(delta)),
                bootstrap95=np.quantile(means,[.025,.975]).tolist(),
                win_tie_loss=[int((delta>1e-10).sum()),int((np.abs(delta)<=1e-10).sum()),int((delta< -1e-10).sum())])

def experiment(ds):
    old,oq,new,nq,words,token_counts,qrels,qids,hashes=load(ds)
    # Raw Contriever dot product for old queries, unit old vectors for index geometry.
    oldrank=np.argsort(-(oq@old.T),axis=1,kind="stable")
    y=old/np.linalg.norm(old,axis=1)[:,None]
    edges=graph(old);allids=np.arange(len(old));queries=np.arange(len(qids))
    future_truth=np.argsort(-(nq@new.T),axis=1,kind="stable")[:,:K]
    order=np.random.default_rng(SEED_HIST).permutation(queries)
    rows=[];episodes=[]; unused=[]
    for e,lo in enumerate(range(0,len(order),EPISODE)):
        group=order[lo:lo+EPISODE]
        if len(group)<2:
            unused.extend(qids[i] for i in group)
            continue
        h=int(group[0])
        init=np.zeros(len(old),dtype=bool)
        init[np.random.default_rng([SEED_HIST,31,e]).permutation(len(old))[:round(FRACTION*len(old))]]=True
        hist_rank=oldrank[h][~init[oldrank[h]]]
        shared=hist_rank[:H]
        choices={"oldtail":hist_rank[H:H+H],"diverse":diversity(y,init,shared,hist_rank[H:H+LOOKAHEAD])}
        base=init.copy();base[shared]=True
        history_known={a:base.copy() for a in choices}
        extra_mask={a:np.zeros(len(old),dtype=bool) for a in choices}
        for a,opt in choices.items():history_known[a][opt]=True;extra_mask[a][opt]=True
        union=history_known["oldtail"]|history_known["diverse"]
        hg=set(future_truth[h].tolist())
        episodes.append(dict(episode=e,historical=qids[h],future=[qids[i] for i in group[1:]],
                             shared_ids=shared.tolist(),optional={k:v.tolist() for k,v in choices.items()},
                             overlap=len(set(choices["oldtail"].tolist())&set(choices["diverse"].tolist())),
                             current={a:dict(reachable_hits=len(hg&set(np.flatnonzero(m))),promote_cost=costs(np.r_[shared,choices[a]],words,token_counts)) for a,m in history_known.items()}))
        for i in group[1:]:
            gold=set(future_truth[i].tolist())
            record={"q":qids[i],"episode":e,"native":{},"common_universe":{}}
            # All future queries independently see just the one historical batch.
            for a,mask in history_known.items():
                avail=allids[mask]
                exact=new[avail]@nq[i]
                ar=avail[np.lexsort((avail,-exact))]
                for setting,eligible in [("native",~mask),("common_universe",~union)]:
                    output={}
                    for toggle,allow in (("initial",init),("off",base),("on",mask)):
                        anchors=ar[allow[ar]]
                        assert len(anchors)>=A
                        ids=np.asarray(nominate(eligible,oldrank[i],anchors,edges))
                        assert len(set(ids.tolist()))==B and eligible[ids].all()
                        both=np.r_[avail,ids];scores=np.r_[exact,new[ids]@nq[i]]
                        answer=both[np.lexsort((both,-scores))[:K]]
                        entering=len(gold&set(ids))
                        known_hits=len(gold&set(avail))
                        hits=len(gold&set(answer))
                        assert hits==known_hits+entering
                        output[toggle]=dict(hits=hits,known_hits=known_hits,new_hits=entering,ndcg10=ndcg(answer,qrels[i]),present_anchors=anchors[:A].tolist(),
                               optional_anchor_count=int(extra_mask[a][anchors[:A]].sum()),future_promote=costs(ids,words,token_counts),
                               picked=ids.tolist(),answer=answer.tolist())
                    record[setting][a]=output
            rows.append(record)
    eps=np.array([r["episode"] for r in rows])
    summary={}
    for setting in ("native","common_universe"):
        x=[r[setting] for r in rows]
        def arr(a,t,k):return np.array([r[a][t][k] for r in x])
        def interaction(k):
            return (arr("diverse","on",k)-arr("diverse","off",k))-(arr("oldtail","on",k)-arr("oldtail","off",k))
        for row in x:
            assert row["diverse"]["off"]["present_anchors"]==row["oldtail"]["off"]["present_anchors"]
            if setting=="common_universe":assert row["diverse"]["off"]["picked"]==row["oldtail"]["off"]["picked"]
        arms={}
        for a in choices:
            arms[a]={}
            for t in ("initial","off","on"):
                arms[a][t]={k:float(arr(a,t,k).sum()) for k in ("hits","new_hits","known_hits","ndcg10","optional_anchor_count")}
            arms[a]["on_minus_off"]=describe(arr(a,"on","hits")-arr(a,"off","hits"),eps)
            arms[a]["on_minus_initial"]=describe(arr(a,"on","hits")-arr(a,"initial","hits"),eps)
            arms[a]["queries_with_changed_paid_set"]=sum(set(r[a]["on"]["picked"])!=set(r[a]["off"]["picked"]) for r in x)
            arms[a]["mean_replacements_per_query"]=float(np.mean([len(set(r[a]["on"]["picked"])-set(r[a]["off"]["picked"])) for r in x]))
            arms[a]["queries_using_optional_anchor"]=int((arr(a,"on","optional_anchor_count")!=0).sum())
        assert np.array_equal(interaction("hits"),interaction("new_hits"))
        summary[setting]=dict(arms=arms,interaction_hits=describe(interaction("hits"),eps),
            interaction_ndcg10=describe(interaction("ndcg10"),eps),
            choice_on=describe(arr("diverse","on","hits")-arr("oldtail","on","hits"),eps),
            choice_off=describe(arr("diverse","off","hits")-arr("oldtail","off","hits"),eps))
    return dict(data_sha=hashes,n_docs=len(old),n_queries=len(qids),unused=unused,n_episodes=len(episodes),n_future=len(rows),
                current={a:{"total_hits":sum(e["current"][a]["reachable_hits"] for e in episodes),
                                "promoted_tokenizer_ids":(sum(e["current"][a]["promote_cost"]["tokenizer_ids"] for e in episodes) if token_counts is not None else None),
                                "words":sum(e["current"][a]["promote_cost"]["words"] for e in episodes)} for a in choices},
                mean_history_choice_overlap=float(np.mean([e["overlap"] for e in episodes])),summary=summary,episodes=episodes,rows=rows)

if __name__=="__main__":
    import gzip
    desc=dict(seed=SEED_HIST,initial_fraction=FRACTION,first_fixed=H,optional=H,historical_optional_pool=LOOKAHEAD,future_budget=B,anchors=A,
              assignment="Stable random episodes of 1 history plus up to 3 independent future BEIR queries. Every future resets to identical posthistory state. No recorded session or chronological relation.",
              choice="Buy top 64 still-old docs by old dot; optional baseline buys next 64; diverse farthest-first picks 64 from next 256, maximizing minimum old cosine distance to old embeddings of every paid document and prior choices. Future embeddings, labels, and future query identities are unavailable to this selector.",
              routing="All arms rank and return all really paid items using new scores. initial permits only prehistory 5% anchors; off permits these plus shared 64; on also permits the selected 64. Anchor navigation uses old-graph 64-neighbor rows. Half future purchases use old ranking. No updated new-graph edges or offline labels used to generate candidates.",
              diagnostic="common_universe removes both histories' optional choices from eligibility in all arms without making unseen documents scoreable. Thus off candidate IDs must be identical across choices; equal opportunity diagnostic, native is actual routing.",
              tokenizer="If available, Cohere tokenizer on stripped title + single space + body with tokenizer special tokens, max 512 and no padding; no API-specific formatting or batching; counts are a proxy. Exactly 128 document conversions per historical/future step. Full scan of paid embeddings and old oracle rank, no measured latency.")
    result={"design":desc}
    for name in ("scifact","nfcorpus"):
        result[name]=experiment(name)
        z=result[name]
        print(name,z["n_episodes"],z["n_future"],z["current"],z["summary"]["native"]["interaction_hits"],z["summary"]["common_universe"]["interaction_hits"],flush=True)
    detail={d:{"episodes":result[d].pop("episodes"),"rows":result[d].pop("rows")} for d in ("scifact","nfcorpus")}
    with gzip.GzipFile(filename=str(OUT/"anchor_investment_details.json.gz"),mode="wb",mtime=0) as f:
        f.write(json.dumps(detail,separators=(",",":")).encode())
    result["details_sha256"]=hashlib.sha256((OUT/"anchor_investment_details.json.gz").read_bytes()).hexdigest()
    (OUT/"anchor_investment.json").write_text(json.dumps(result,indent=2)+"\n")
