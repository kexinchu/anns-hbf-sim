"""Counterfactual exchange of a private IVF list for a partner's committed list."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

from webdancer_groups import load_groups, cross_trajectory_permutation, EXPECTED, HERE, ROOT

MODEL = ROOT/"build/anns-cross-feedback/native-search-traces/minilm"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
WEIGHT = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
DATA = Path("/home/kexin/agentic-rag-contention-20261121/corpus.sqlite")
CACHE = ROOT/"build/anns-cross-feedback/webdancer"
SEED = 20261212
CELLS = 128


def fingerprint_text(texts):
    return hashlib.sha256(json.dumps(texts,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def inputs(sqlite, cache):
    db = sqlite3.connect(f"file:{sqlite.resolve()}?mode=ro",uri=True)
    try:
        rows = db.execute("SELECT min(id),title FROM documents GROUP BY title ORDER BY min(id)").fetchall()
        raw_count = db.execute("SELECT count(*) FROM documents").fetchone()[0]
    finally:
        db.close()
    titles = [row[1] for row in rows]
    assert raw_count == 66635 and len(titles) == 66581 and all(s and s.strip() for s in titles)
    groups = load_groups(cache/"sample_traj.jsonl")
    queries = [q for _,group in groups for q in group]
    return titles,queries,groups


def encode(titles,queries,cache,model_path,device):
    import torch
    from transformers import AutoModel, AutoTokenizer
    assert hashlib.sha256((model_path/"model.safetensors").read_bytes()).hexdigest()==WEIGHT
    signature = fingerprint_text([REV,device,128,titles,queries])
    target = cache/f"hotpot-titles-minilm-{signature}.npy"
    if target.exists():
        matrix = np.load(target,mmap_mode="r")
    else:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        tok = AutoTokenizer.from_pretrained(model_path,local_files_only=True)
        model = AutoModel.from_pretrained(model_path,local_files_only=True).to(device).eval()
        texts = titles+queries
        order = sorted(range(len(texts)),key=lambda i:len(texts[i]))
        matrix = np.empty((len(texts),384),dtype=np.float32)
        with torch.inference_mode():
            for start in range(0,len(order),192):
                indices = order[start:start+192]
                batch = tok([texts[i] for i in indices],truncation=True,max_length=128,padding=True,
                            return_tensors="pt").to(device)
                output = model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = torch.nn.functional.normalize((output*mask).sum(1)/mask.sum(1),dim=1)
                matrix[indices] = pooled.cpu().numpy()
        np.save(target,matrix)
    assert matrix.shape == (len(titles)+len(queries),384)
    assert np.allclose(np.linalg.norm(matrix,axis=1),1.,rtol=2e-6)
    return matrix[:len(titles)],matrix[len(titles):],hashlib.sha256(matrix.tobytes()).hexdigest()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite",type=Path,default=DATA)
    parser.add_argument("--cache",type=Path,default=CACHE)
    parser.add_argument("--model",type=Path,default=MODEL)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--encode-only",action="store_true")
    parser.add_argument("--output",type=Path,default=HERE/"webdancer-exchange.json")
    return parser.parse_args()


def unit64(v):
    result = np.asarray(v,dtype=np.float64)
    return result/np.linalg.norm(result,axis=1,keepdims=True)


def search_index(docs, qvecs):
    import faiss
    faiss.omp_set_num_threads(4)
    sample = np.random.default_rng(SEED).choice(len(docs),32768,replace=False)
    kmeans = faiss.Kmeans(384,CELLS,niter=15,spherical=True,seed=SEED,gpu=False)
    kmeans.train(np.ascontiguousarray(docs[sample]))
    centers = unit64(kmeans.centroids)
    database,queries = unit64(docs),unit64(qvecs)
    labels = np.concatenate([np.argmax(database[i:i+2048]@centers.T,axis=1)
                             for i in range(0,len(database),2048)])
    sizes = np.bincount(labels,minlength=CELLS)
    assert np.all(sizes>0)
    cent_scores = queries@centers.T
    rank = np.argsort(-cent_scores,axis=1,kind="stable")[:,:12]
    ranked_similarity = np.take_along_axis(cent_scores,rank,axis=1)
    truth = []
    ties = 0
    for q in queries:
        scores = np.einsum("ij,j->i",database,q,optimize=False)
        first = np.argsort(-scores,kind="stable")[:11]
        truth.append(first[:10])
        ties += int(scores[first[9]] == scores[first[10]])
    truth = np.array(truth)
    local_ids = np.empty((len(queries),12,10),dtype=int)
    local_scores = np.empty_like(local_ids,dtype=np.float64)
    # Score every candidate in each selected list and retain that list's exact top ten.
    for cell in range(CELLS):
        ids = np.flatnonzero(labels==cell)
        data = database[ids]
        assert len(ids)>=10
        rows,ranks = np.where(rank==cell)
        for i,r in zip(rows,ranks,strict=True):
            scores = np.einsum("ij,j->i",data,queries[i],optimize=False)
            best = np.argsort(-scores,kind="stable")[:10]
            local_ids[i,r] = ids[best]
            local_scores[i,r] = scores[best]
    # Precompute exact returned IDs for every allowed single-step action. The planner
    # receives only centroid ranks/similarities, group membership and list sizes.
    plans = [list(range(5)),list(range(4))]
    for r in range(5,12):
        plans += [list(range(4))+[r],list(range(5))+[r]]
    answers = np.empty((len(queries),len(plans),10),dtype=np.int32)
    hits = np.empty((len(queries),len(plans)),dtype=np.int32)
    for i,correct in enumerate(truth):
        true_cells = labels[correct]
        for j,rs in enumerate(plans):
            ids = local_ids[i,rs].ravel()
            scores = local_scores[i,rs].ravel()
            answer = ids[np.lexsort((ids,-scores))[:10]]
            answers[i,j] = answer
            hits[i,j] = np.isin(answer,correct).sum()
            assert hits[i,j] == np.isin(true_cells,rank[i,rs]).sum()
    info = dict(faiss=faiss.__version__,training_title_count=len(sample),training_seed=SEED,
        k=CELLS,training_iterations=15,metric="spherical K-means, cosine assignment",index_training_uses_queries=False,
        cell_size_min_median_max=[int(sizes.min()),float(np.median(sizes)),int(sizes.max())],
        labels_sha256=hashlib.sha256(labels.astype("<u4").tobytes()).hexdigest(),
        centers_sha256=hashlib.sha256(centers.astype("<f8").tobytes()).hexdigest(),
        truth_sha256=hashlib.sha256(truth.astype("<u4").tobytes()).hexdigest(),
        true_kth_boundary_ties=ties,
        exact_search="FP64 renormalized stored FP32 vectors and exhaustive cosine, ties by increasing document ID. Separately dot and rank all scanned vectors, merge lists, assert exact truth coverage.")
    return rank,ranked_similarity,sizes,answers,hits,info


def action_for_group(group, rank, similarities, sizes):
    first_four = [set(rank[q,:4]) for q in group]
    fifth = Counter(rank[q,4] for q in group)
    fixed_union = set.union(*first_four)
    baseline = fixed_union|fifth.keys()
    eligible = []
    for q in group:
        a = rank[q,4]
        if a in fixed_union or fifth[a]>1:
            continue
        options = [r for r in range(5,12) if rank[q,r] in fixed_union]
        fitting = [r for r in options if sizes[rank[q,r]]<=sizes[a]]
        if fitting:
            r = fitting[0]
            eligible.append((int(q),r,float(similarities[q,4]-similarities[q,r])))
    return baseline,eligible


METHODS = ("keep_A","stop","replace_A_with_B","keep_A_add_B")
GAPS = (("0.01",0.01),("0.03",0.03),("unlimited",float("inf")))


def measure(schedule, source_ids, index, detailed):
    rank,similarities,sizes,answers,hits = index
    base_hits = int(hits[:,0].sum())
    result = {}
    per_group = [action_for_group(g,rank,similarities,sizes) for g in schedule]
    for label,limit in GAPS:
        choices = np.zeros((4,len(rank)),dtype=int)
        loads = np.zeros(4,dtype=np.int64)
        scores = np.zeros(4,dtype=np.int64)
        cases = []
        groups_changed = 0
        for gid,(group,(baseline,eligible)) in enumerate(zip(schedule,per_group,strict=True)):
            selected = [(q,r,gap) for q,r,gap in eligible if gap<=limit]
            base_load = int(sum(sizes[c] for c in baseline))
            base_scores = int(sizes[rank[group,:5]].sum())
            load = np.full(4,base_load)
            scored = np.full(4,base_scores)
            delta_a = set()
            for q,r,gap in selected:
                a,b = rank[q,4],rank[q,r]
                delta_a.add(a)
                scored[1:] += [-sizes[a],sizes[b]-sizes[a],sizes[b]]
                choices[:,q] = [0,1,2+(r-5)*2,3+(r-5)*2]
                if detailed:
                    actual = hits[q,choices[:,q]]
                    h_a = int(actual[0]-actual[1])
                    h_b = int(actual[2]-actual[1])
                    assert actual[3]-actual[1] == h_a+h_b
                    cases.append(dict(group=gid,trajectory=int(source_ids[gid]),query=q,A=int(a),B=int(b),
                                      B_rank=r+1,cosine_gap=gap,A_rows=int(sizes[a]),B_rows=int(sizes[b]),
                                      extra_true_hits_A=h_a,extra_true_hits_B=h_b,
                                      hits_keep_stop_replace_add=actual.tolist()))
            assert len(delta_a)==len(selected)
            load[1:3] -= sum(sizes[a] for a in delta_a)
            # Audit the full, deduplicated, actual schedule for each real group.
            if detailed:
                mutable = {q:r for q,r,_ in selected}
                for j in range(4):
                    routes = []
                    for q in group:
                        if q not in mutable or j==0:
                            actual = list(rank[q,:5])
                        else:
                            actual = list(rank[q,:5 if j==3 else 4])
                            if j>1:actual.append(rank[q,mutable[q]])
                        routes.append(actual)
                    distinct = {c for x in routes for c in x}
                    assert sum(sizes[c] for c in distinct)==load[j]
                    assert sum(sizes[c] for x in routes for c in x)==scored[j]
            assert load[2]<=load[0] and scored[2]<=scored[0]
            groups_changed += int(bool(selected))
            loads += load
            scores += scored
        ii = np.arange(len(rank))
        switched = choices[2]>0
        per_method = {}
        for j,name in enumerate(METHODS):
            actual_hits = hits[ii,choices[j]]
            delta = actual_hits-hits[:,0]
            per_method[name] = dict(hits=int(actual_hits.sum()),hits_vs_keep=int(delta.sum()),
                loaded_rows=int(loads[j]),score_evaluations=int(scores[j]),
                improved_queries=int((delta>0).sum()),worsened_queries=int((delta<0).sum()))
            if detailed:
                per_method[name]["ordered_top10_sha256"] = hashlib.sha256(answers[ii,choices[j]].astype("<u4").tobytes()).hexdigest()
        assert per_method["keep_A"]["hits"]==base_hits
        result[label]=dict(swapped_queries=int(switched.sum()),affected_groups=groups_changed,methods=per_method)
        if detailed:
            group_delta = np.array([sum(hits[q,choices[2,q]]-hits[q,0] for q in g) for g in schedule])
            ids,ix = np.unique(source_ids,return_inverse=True)
            by_traj = np.bincount(ix,weights=group_delta)
            denominators = np.bincount(ix,weights=[len(g)*10 for g in schedule])
            draw = np.random.default_rng(SEED+1).integers(len(ids),size=(4000,len(ids)))
            ci = 100*by_traj[draw].sum(axis=1)/denominators[draw].sum(axis=1)
            def oracle(chosen):
                return dict(queries=len(chosen),avoided_unique_loaded_rows=sum(c["A_rows"] for c in chosen),
                            saved_scoring_rows=sum(c["A_rows"]-c["B_rows"] for c in chosen),
                            net_gained_hits=sum(c["extra_true_hits_B"]-c["extra_true_hits_A"] for c in chosen))
            def diff(c):
                return c["extra_true_hits_B"]-c["extra_true_hits_A"]
            no_a_hit = [c for c in cases if c["extra_true_hits_A"]==0]
            needs_b = [c for c in cases if c["extra_true_hits_A"]>0 and diff(c)>=0]
            stop_rows = sum(c["A_rows"] for c in no_a_hit)
            result[label].update(per_swap=cases,recall_percentage_point_delta_95=np.quantile(ci,[.025,.975]).tolist(),
                oracle=dict(better=sum(diff(c)>0 for c in cases),equal=sum(diff(c)==0 for c in cases),
                       worse=sum(diff(c)<0 for c in cases),
                       preserve_per_query_recall_count=oracle([c for c in cases if diff(c)>=0]),
                       preserve_all_previously_found_true_ids=oracle(no_a_hit),
                       stop_with_no_A_hits_without_scanning_B=dict(queries=len(no_a_hit),
                           avoided_unique_loaded_rows=stop_rows,saved_scoring_rows=stop_rows,net_gained_hits=0),
                       require_B_to_replace_positive_A_without_per_query_recall_loss=oracle(needs_b),
                       require_B_avoided_load_fraction_of_keep=sum(c["A_rows"] for c in needs_b)/int(loads[0])))
    return result


def execute(args,titles,queries,groups,docs,qvecs,emb_hash):
    *index,geometry = search_index(docs,qvecs)
    print("Exact truth and scored list candidates verified",flush=True)
    owners = np.array([tid for tid,_ in groups])
    widths = [len(g) for _,g in groups]
    edges = np.r_[0,np.cumsum(widths)]
    slots = [np.arange(a,b) for a,b in zip(edges[:-1],edges[1:],strict=True)]
    actual = measure(slots,owners,index,True)
    rng = np.random.default_rng(SEED)
    placebo = []
    for _ in range(64):
        perm = cross_trajectory_permutation(owners,slots,rng)
        placebo.append(measure([perm[s] for s in slots],owners,index,False))
    null = {}
    for limit,_ in GAPS:
        stats = [p[limit] for p in placebo]
        def summary(values):
            return dict(mean=float(np.mean(values)),p025_p975=np.quantile(values,[.025,.975]).tolist())
        null[limit]=dict(swaps=summary([s["swapped_queries"] for s in stats]),
            replaced_hits_minus_keep=summary([s["methods"]["replace_A_with_B"]["hits_vs_keep"] for s in stats]),
            loaded_rows_saved=summary([s["methods"]["keep_A"]["loaded_rows"]-s["methods"]["replace_A_with_B"]["loaded_rows"] for s in stats]),
            score_evaluations_saved=summary([s["methods"]["keep_A"]["score_evaluations"]-s["methods"]["replace_A_with_B"]["score_evaluations"] for s in stats]))
    report = dict(inputs=dict(raw_sha256=EXPECTED,queries=len(queries),original_groups=len(groups),trajectories=len(set(owners)),
                raw_hotpot_articles=66635,deduplicated_titles=len(titles),title_order="keep exact title once, order by smallest original SQLite ID",
                titles_sha256=fingerprint_text(titles),model="sentence-transformers/all-MiniLM-L6-v2",revision=REV,
                weights_sha256=WEIGHT,embedding_matrix_sha256=emb_hash,
                encoding=f"{args.device} FP32, no TF32, 128 tokens, attention-mask mean pooling and normalization"),
        geometry=geometry,policy=dict(fixed_prefix=4,private_rank=5,partner_candidate_ranks=[6,12],
                shared="B must already be in the group's top-four union. A must be absent from that union and uniquely fifth in group.",
                selection="First surviving B in the query's centroid order, B rows <= A rows. Gap is centroid cosine(A)-centroid cosine(B).",
                score_denominator=len(queries)*10,methods_order=list(METHODS),gaps_are_exploratory=True,
                loaded_rows="Distinct IVF lists in each native group; sum row counts once per group. No cross-group caching.",
                score_evaluations="One exact cosine score per query and per row scanned. Logical work, no wall time.",
                oracle_scope="Post hoc exact maximum avoided unique rows over the fixed A/B opportunities, allowing keep or swap if each individual query keeps its recall count. The identity-preserving subset has h_A=0 and can also stop without scoring B. This does not bound other partner lists or policies that transfer recall across queries.",
                bootstrap="4000 resamples of source trajectories, 95% percentile difference in full recall percentage points."),
        natural_groups=actual,shuffled_64_permutations=null,
        scope="Offline counterfactual with real ready groups, independent HotpotQA titles and exact vector truth. No real web-backend relevance, observed arrival times, or production throughput.")
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    for k,a in actual.items():
        print(k,a["swapped_queries"],a["affected_groups"],a["methods"],flush=True)


if __name__=="__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    args = arguments()
    titles,queries,groups = inputs(args.sqlite,args.cache)
    docs,qvecs,emb_hash = encode(titles,queries,args.cache,args.model,args.device)
    print("Verified embeddings",docs.shape,qvecs.shape,emb_hash,flush=True)
    if not args.encode_only:
        execute(args,titles,queries,groups,docs,qvecs,emb_hash)
