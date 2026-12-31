"""Paired old-window vs paid-new-anchor discovery in two real BEIR model migrations."""
import argparse
import gzip
import hashlib
import json
import pickletools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[1]/"build/anns-model-migration"
TOKEN_REV="a73b09960122f77a78083ff79084162793ed9c39"
GATE=.20
OLD=("rryisthebest/Contreiever_BEIR_Embeddings","56834fa1a11e1054898aa4b525b25e54ac8a0e97")
NEW=("CohereLabs/beir-embed-english-v3","f018922a46a51388348a307ec2fef28019a33026")
SEED=291203
B=128
A=4
K=10
DEG=64
EP=8
POLICIES=("old_window","old_anchors","frozen_new_anchors","all_new_anchors")


def files(ds):
    table={}
    def dl(item):
        source,file=item
        repo,revision=source
        name=ds+'/'+file
        dest=CACHE/name.replace('/','-')
        if not dest.exists():
            temp=dest.with_suffix(dest.suffix+".part")
            urllib.request.urlretrieve(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}',temp)
            temp.replace(dest)
        return dest
    specs=[(OLD,f) for f in ('original_corpus/split00.pt','original_query/qry.pt')]+[
        (NEW,f) for f in ('corpus/0000.parquet','queries/test.parquet','qrels/test.parquet')]
    with ThreadPoolExecutor(5) as e:
        paths=list(e.map(dl,specs))
    return paths


def read_old(path):
    # Parse the raw data + literal IDs only; never execute pickle instructions.
    ops=list(pickletools.genops(path.read_bytes()))
    blocks=[(i,a) for i,(o,a,p) in enumerate(ops) if o.name=='BINBYTES']
    (start,raw),=blocks
    ids=[arg for o,arg,_ in ops[start+1:] if o.name=='BINUNICODE']
    assert len(set(ids))==len(ids) and len(raw)==len(ids)*768*4
    return ids,np.frombuffer(raw,dtype='<f4').reshape(len(ids),768)


def load(ds):
    od,oq,nd,nq,rel=files(ds)
    did,old=read_old(od)
    qid,oqx=read_old(oq)
    def align(path,ids):
        t=pq.read_table(path)
        keys=t['_id'].to_pylist()
        row={v:i for i,v in enumerate(keys)}
        assert len(row)==len(keys)==len(ids) and set(keys)==set(ids)
        pos=[row[i] for i in ids]
        x=np.asarray(t['emb'].to_pylist(),dtype=np.float32)[pos]
        return x,[t['text'][r].as_py() for r in pos], t.take(pos)
    new,text,tab=align(nd,did)
    nqx,_,_=align(nq,qid)
    title=tab['title'].to_pylist()
    source=[t+" "+v for t,v in zip(title,text)]
    words=np.array([len(doc.split()) for doc in source])
    tokenfile=CACHE/"cohere-english-v3.tokenizer.json"
    if not tokenfile.exists():
        urllib.request.urlretrieve(f"https://huggingface.co/Cohere/Cohere-embed-english-v3.0/resolve/{TOKEN_REV}/tokenizer.json",tokenfile)
    tokenizer=Tokenizer.from_file(str(tokenfile))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.no_padding()
    token_cost=np.array([len(x.ids) for x in tokenizer.encode_batch(source)])
    di={k:i for i,k in enumerate(did)}
    qi={k:i for i,k in enumerate(qid)}
    qrels=[{} for _ in qid]
    for r in pq.read_table(rel).to_pylist():
        if int(r['score'])>0:
            qrels[qi[r['query_id']]][di[r['corpus_id']]]=int(r['score'])
    assert all(qrels) and np.isfinite(new).all() and np.isfinite(old).all()
    return old,oqx,new,nqx,words,token_cost,qrels,qid,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (od,oq,nd,nq,rel)}


def graph(x):
    y=x/np.linalg.norm(x,axis=1)[:,None]
    res=[]
    for off in range(0,len(x),200):
        s=y[off:off+200]@y.T
        s[np.arange(len(s)),off+np.arange(len(s))]=-np.inf
        res.append(np.argsort(-s,axis=1,kind='stable')[:,:DEG])
    return np.vstack(res)


def ndcg(ranking, grades):
    dcg=lambda rel:sum((2**g-1)/np.log2(i+2) for i,g in enumerate(rel))
    return dcg([grades.get(i,0) for i in ranking[:K]])/dcg(sorted(grades.values(),reverse=True)[:K])


def nominate(eligible,order,anchor_order,edges):
    if anchor_order is None:
        return list(order[eligible[order]][:B])
    out=list(order[eligible[order]][:B//2])
    picked=set(out)
    for d in edges[anchor_order[:A]].T.flat:
        if eligible[d] and d not in picked:
            out.append(d)
            picked.add(d)
            if len(out)==B: return out
    for d in order:
        if eligible[d] and d not in picked:
            out.append(d)
            if len(out)==B: break
    assert len(out)==B
    return out


def stats(rows):
    return {k:float(np.mean([x[k] for x in rows])) for k in rows[0]}


def paired(rows,x,y,key,cluster):
    delta=np.array([r[x][key]-r[y][key] for r in rows])
    # Paired episode bootstrap (within an episode later routes reuse previous paid documents).
    groups=np.unique(cluster)
    sums=np.array([delta[cluster==g].sum() for g in groups])
    counts=np.array([sum(cluster==g) for g in groups])
    draw=np.random.default_rng(131205).integers(len(groups),size=(4000,len(groups)))
    b=sums[draw].sum(axis=1)/counts[draw].sum(axis=1)
    return dict(mean=float(delta.mean()),cluster_bootstrap_CI95=np.quantile(b,[.025,.975]).tolist(),
                wins=int(sum(delta>1e-10)),ties=int(sum(abs(delta)<=1e-10)),losses=int(sum(delta< -1e-10)))


def run(ds):
    old,oq,new,nq,words,tokens,rel,qids,hashes=load(ds)
    edges=graph(old)
    old_scores=oq@old.T
    old_order=np.argsort(-old_scores,axis=1,kind='stable')
    truth=np.argsort(-(nq@new.T),axis=1,kind='stable')[:,:K]
    ranks=np.arange(len(old))
    def score(i,known,init,order):
        ids=ranks[known]
        eligible=~known
        priced=new[ids]@nq[i]
        # These are the authoritative exact NEW scores of already paid items.
        anchor_order=ids[np.argsort(-priced,kind='stable')]
        frozen=anchor_order[init[anchor_order]]
        oldanchors=order[known[order]]
        olds=np.asarray(nominate(eligible,order,None,edges))
        gold=set(truth[i].tolist())
        fixed=set(olds.tolist())
        results={}
        def metrics(C):
            assert len(set(C))==len(C)<=B and eligible[C].all()
            both=np.r_[ids,C]
            s=np.r_[priced,new[C]@nq[i]]
            answer=both[np.lexsort((both,-s))[:K]]
            hits=len(gold & set(answer))
            assert hits==len(gold & set(both))
            return dict(top10_hits=hits,ndcg10=ndcg(answer,rel[i]),newly_promoted_top10_hits=len(gold&set(C)),
                            recovered_outside_old_paid_window=len((gold&set(C))-fixed),
                            lost_inside_old_paid_window=len((gold&fixed)-set(C)),documents=len(C),words=int(words[C].sum()),approx_new_tokens=int(tokens[C].sum()),
                            reachable_k=sum(d in gold for d in ids),new_ids_vs_old_window=len(set(C)-fixed))
        for m,anchors in zip(POLICIES,(None,oldanchors,frozen,anchor_order)):
            C=np.asarray(nominate(eligible,order,anchors,edges))
            assert len(C)==B
            results[m]=metrics(C)
            if m=="all_new_anchors":
                # Strong control: stop before the first over-budget document in the
                # selected order; impose both the OLD policy's document count and token cap.
                cap=tokens[olds].sum()
                limited=C[np.cumsum(tokens[C])<=cap]
                results["all_new_token_capped"]=metrics(limited)
        use_new=len(ids)/len(old)>=GATE
        results["progress_gate"]=dict(results["all_new_anchors" if use_new else "old_window"])
        results["gated_token_capped"]=dict(results["all_new_token_capped" if use_new else "old_window"])
        return results,olds

    order=np.random.default_rng(SEED).permutation(len(qids))
    # Fixed independent query order; short episodes prevent full migration of these small corpora.
    episodes=[order[j:j+EP] for j in range(0,len(order),EP)]
    reports={}
    for frac in (.01,.05,.20):
        rows=[]
        for e,episode in enumerate(episodes):
            initial=np.zeros(len(old),dtype=bool)
            perm=np.random.default_rng(SEED+31+e).permutation(len(old))
            initial[perm[:round(frac*len(old))]]=True
            known=initial.copy()
            for t,i in enumerate(episode):
                results,pay=score(i,known,initial,old_order[i])
                rows.append(dict(qid=qids[i],episode=e,position=t,known=int(known.sum()),**results))
                # Paired history: every policy may use these same previously paid items in the answer.
                # Future nomination alone can change between frozen and updated anchors.
                known[pay]=True
        first=[r for r in rows if r["position"]==0]
        later=[r for r in rows if r["position"]>0]
        def summarize(subset):
            groups=np.array([r["episode"] for r in subset])
            return dict(n=len(subset),gated_anchor_fraction=float(np.mean([r["known"]/len(old)>=GATE for r in subset])),
                means={m:stats([r[m] for r in subset]) for m in (*POLICIES,"all_new_token_capped","progress_gate","gated_token_capped")},
                paired={f"{x}_minus_{y}":{k:paired(subset,x,y,k,groups) for k in ("top10_hits","ndcg10")}
                    for x,y in (("all_new_anchors","old_window"),("all_new_anchors","old_anchors"),("all_new_anchors","frozen_new_anchors"),
                                ("progress_gate","old_window"),("gated_token_capped","old_window"),
                                ("all_new_token_capped","old_window"))})
        reports[str(frac)]=dict(first=summarize(first),later=summarize(later),all=summarize(rows),rows=rows)
    return dict(docs=len(old),queries=len(qids),old_dimension=old.shape[1],new_dimension=new.shape[1],
                old_qrels_ndcg10=float(np.mean([ndcg(r,rel[i]) for i,r in enumerate(old_order)])),
                new_qrels_ndcg10=float(np.mean([ndcg(r,rel[i]) for i,r in enumerate(truth)])),input_sha256=hashes,fractions=reports)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=CACHE)
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    CACHE=args.cache.resolve(); CACHE.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    result=dict(tokenizer_revision=TOKEN_REV,progress_gate=GATE,gating="If current known/N>=0.20 route via new anchors, otherwise use old window. Rule specified after the 1%, 5%, 20% pilot; exploratory, no fitted parameters.",old_source=OLD,new_source=NEW,old_name="Contriever as labeled by third-party archive; exact checkpoint subvariant unpublished. Original q and d dot product.",
                new_name="Cohere embed-english-v3.0, published vectors with unmodified inner product (as in publisher evaluation)",budget=B,anchors=A,old_graph_degree=DEG,
                seed=SEED,episode_length=EP,selector="old_window = best 128 still-unencoded old-ranked documents. Hybrid = best 64 unencoded + 64 from OLD cosine-neighbor lists of 4 anchors, round-robin and deduplicate before falling back to old order. old_anchors chooses from materialized docs using OLD query score; frozen uses NEW score but restricts routing to pre-episode anchors; all_new enables every previously materialized item. Full old scores and exact local adjacency deliberately favor the old baseline. New scores are used only for already paid vectors, current nominations, and isolated exact ground truth.",
                history="identical for all policies: after each real BEIR query, append the current first 128 still-unencoded old-window documents. This isolates the routing value of past paid vectors. Episodes are random order, not dated sessions. Main policies: equal fresh document count. Token-capped arms ALSO cannot exceed the old window’s estimated input tokens, using official English Embed v3 tokenizer, title + one space + text, truncated to 512 including specials. Model-internal compute, latency, billed tokens and ingestion not measured; source encodings are published.",
                cohorts={s:run(s) for s in ('scifact','nfcorpus')})
    details={name:{f:r.pop("rows") for f,r in x["fractions"].items()} for name,x in result["cohorts"].items()}
    with (args.out/"queries.json.gz").open("wb") as out, gzip.GzipFile(filename="",fileobj=out,mode="wb",mtime=0) as zipped:
        zipped.write((json.dumps(details,separators=(",",":"))+"\n").encode())
    result["per_query_file"]="queries.json.gz"
    result["per_query_sha256"]=hashlib.sha256((args.out/"queries.json.gz").read_bytes()).hexdigest()
    result["program_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["dataset_urls"]={ds:[f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{ds}/{file}"
        for (repo,rev),files in ((OLD,("original_corpus/split00.pt","original_query/qry.pt")),
                                (NEW,("corpus/0000.parquet","queries/test.parquet","qrels/test.parquet"))) for file in files]
        for ds in result["cohorts"]}
    (args.out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    for ds,x in result['cohorts'].items():
        print(ds,x['docs'],x['queries'],x['old_qrels_ndcg10'],x['new_qrels_ndcg10'])
        for frac,y in x['fractions'].items():
            summ=y['later']
            print(frac,'hits',[(p,round(summ['means'][p]['top10_hits'],3)) for p in POLICIES],
                  'extra/lost',round(summ['means']['all_new_anchors']['recovered_outside_old_paid_window'],3),round(summ['means']['all_new_anchors']['lost_inside_old_paid_window'],3),
                  'gain over frozen',summ['paired']['all_new_anchors_minus_frozen_new_anchors']['top10_hits'])
