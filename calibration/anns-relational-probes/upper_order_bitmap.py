"""Exact vector-first top-k with the same 8-bit bounds and bitmap predicate as the regional plans.

Run movielens.py --prepare once for the pinned MiniLM catalog cache, then run this script
with the same Python environment. The default output is upper-order-bitmap.json.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from movielens import HERE, ROOT, REVISION, bitmap_point, csr, graph_and_queries, load_data
from scalar_bounds import EPS, quantize


@njit
def ordered_points(order, score, upper, seed, minimum, bitmap, word_ptr, words):
    """Stop only after the next remaining score is certified below the current kth."""
    verified = intersections = exact = count = 0
    top = np.full(10, -1, dtype=np.int64)
    for movie in order:
        if count == 10 and upper[movie] + EPS < score[top[-1]]:
            break
        verified += 1
        ok, work = bitmap_point(seed, movie, minimum, bitmap, word_ptr, words)
        intersections += work
        if not ok:
            continue
        exact += 1
        # One newly revealed score. The sorted buffer stores exact scores of
        # previously verified rows. Lower original movie ID wins an exact tie.
        position = count
        while position:
            other = top[position - 1]
            if score[movie] < score[other] or (score[movie] == score[other] and movie > other):
                break
            position -= 1
        if position < 10:
            for slot in range(min(count, 9), position, -1):
                top[slot] = top[slot - 1]
            top[position] = movie
        count = min(10, count + 1)
    return top[:count], verified, intersections, exact


def summarize(rows, regional):
    keys = ["summary_rows", "code_bytes", "residual_bytes", "rows_sorted", "membership_tests",
            "bitmap_word_intersections", "exact_scores"]
    totals = {key:sum(r[key] for r in rows) for key in keys}
    totals["summary_bytes"] = totals["code_bytes"] + totals["residual_bytes"]
    count = len(rows)
    updated = regional["updated"]
    joint = {key:updated[key] for key in ["summary_total_bytes", "exact_vectors", "user_to_movie_posting_visits",
                                         "seed_id_visits", "bucket_lookups", "logical_adjacency_entries"]}
    # Full-scan bitmap baseline in the earlier study uses a different exact scoring budget.
    return {"cases":count,"totals":totals,
            "per_query_means":{key:v/count for key,v in totals.items()},
            "regional_updated_totals_same_cases":joint,
            "regional_updated_per_query_means":{key:v/count for key,v in joint.items()},
            "regional_minus_this_per_query":{
                "logical_summary_bytes":(joint["summary_total_bytes"]-totals["summary_bytes"])/count,
                "exact_scores":(joint["exact_vectors"]-totals["exact_scores"])/count,
                "uncached_code_norm_plus_fp32_payload_bytes":(
                    joint["summary_total_bytes"]+1536*joint["exact_vectors"]
                    -totals["summary_bytes"]-1536*totals["exact_scores"])/count}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT/"build/anns-relational-probes")
    p.add_argument("--model-cache", type=Path, default=ROOT/"build/anns-cross-feedback/native-search-traces")
    p.add_argument("--regional", type=Path, default=HERE/"causal-blocks.json")
    p.add_argument("--out", type=Path, default=HERE/"upper-order-bitmap.json")
    args = p.parse_args()
    archive = args.cache/"ml-1m.zip"
    if not archive.is_file():
        p.error("run movielens.py --prepare to cache the original MovieLens archive and catalog vectors")
    movie_ids,text,ratings = load_data(archive)
    signature = sha256(json.dumps([REVISION,128,text],ensure_ascii=False).encode()).hexdigest()
    vector_file = args.model_cache/("minilm-"+signature+".npy")
    if not vector_file.is_file():
        p.error("run movielens.py --prepare with the same --model-cache")
    source = np.load(vector_file,allow_pickle=False)
    users,items,pairs = graph_and_queries(movie_ids,ratings)
    item_ptr,raters = csr(items)
    degrees = np.diff(item_ptr)
    bitmap = np.zeros((len(movie_ids),(len(users)+63)//64),dtype=np.uint64)
    for movie,ids in enumerate(items):
        ids = np.array(ids,dtype=np.int64)
        np.bitwise_or.at(bitmap[movie],ids//64,np.left_shift(np.uint64(1),(ids%64).astype(np.uint64)))
    word_ptr,words = csr([np.flatnonzero(row) for row in bitmap])
    incidence = csr_matrix((np.ones(len(raters),dtype=np.int32),raters,item_ptr),shape=(len(movie_ids),len(users)))
    counts = (incidence @ incidence[[s for _,s,_ in pairs]].T).toarray().T
    with threadpool_limits(limits=1):
        v = source.astype(np.float64)
        v /= np.linalg.norm(v,axis=1,keepdims=True)
        recon,err,layout = quantize(v,8)
        qvec = v[[a for _,_,a in pairs]]
        upper = qvec @ recon.T + err[None,:] + EPS
        scores = qvec @ v.T
        gold32 = source[[a for _,_,a in pairs]] @ source.T
    assert np.all(upper >= scores)
    joint_run = json.loads(args.regional.read_text())
    summary = {}
    result_hash = sha256()
    num_check = 0
    for m in [2,8,32,128]:
        rows = []
        for qi,(_,seed,anchor) in enumerate(pairs):
            valid = counts[qi] >= m
            valid[[seed,anchor]] = False
            legal = np.flatnonzero(valid)
            gold = legal[np.argsort(-scores[qi,legal],kind="stable")[:10]]
            assert np.array_equal(gold,legal[np.argsort(-gold32[qi,legal],kind="stable")[:10]])
            allowed = degrees >= m
            allowed[[seed,anchor]] = False
            candidates = np.flatnonzero(allowed) if degrees[seed] >= m else np.empty(0,dtype=np.int64)
            order = candidates[np.argsort(-upper[qi,candidates],kind="stable")]
            top,tested,ands,exact = ordered_points(order,scores[qi],upper[qi],seed,m,bitmap,word_ptr,words)
            assert np.array_equal(top,gold) and exact <= tested <= len(candidates)
            result_hash.update(np.asarray([qi,m,len(top),*movie_ids[top]],dtype="<i4").tobytes())
            num_check += 1
            rows.append({"full":len(top)==10,"summary_rows":len(candidates),"code_bytes":384*len(candidates),
                         "residual_bytes":4*len(candidates),"rows_sorted":len(candidates),"membership_tests":tested,
                         "bitmap_word_intersections":ands,"exact_scores":exact})
        section = {}
        for key in ["all","full_top10_only"]:
            subset = rows if key=="all" else [r for r in rows if r["full"]]
            joint = joint_run["by_threshold"][str(m)][key]
            assert len(subset)==joint["cases"]
            section[key]=summarize(subset,joint)
        summary[str(m)] = section
    report = {"source":"Same seeded MovieLens graph split, query templates, catalog vectors and 8-bit reconstruction as movielens.py / causal_blocks.py.",
              "inputs_sha256":{"ml1m_zip":sha256(archive.read_bytes()).hexdigest(),
                               "float32_catalog_npy":sha256(vector_file.read_bytes()).hexdigest(),
                               "regional_reference_json":sha256(args.regional.read_bytes()).hexdigest()},
              "algorithm":"Apply cheap seed and candidate degree >=m bounds; remove anchor and seed. Pay for all remaining 384-byte codes, 4-byte per-row residuals, and one query-code dot each. Sort all remaining row IDs by decreasing certified upper cosine. Check membership only until next upper is strictly below the current exact legal 10th. Use the original nonzero-word bitmap AND/popcount implementation with early success/impossibility; compute only successful point checks' FP32-vector inner products. Keep a sorted 10-row buffer, retaining lower original movie ID on equal scores.",
              "validation":{"tested_templates_times_thresholds":num_check,
                            "all_full_and_short_rows_equal_independent_sparse_counts_and_dense_top10":True,
                            "ordered_results_sha256_threshold_then_query_original_movie_ids":result_hash.hexdigest()},
              "ledger":"The same catalog 384D FP32 embeddings are renormalized and scored in double for auditing; the initial FP32 ordered gold was also verified. The replay precomputes full exact/summarized scores as an oracle, but the planner only accesses exact scores after the predicate has succeeded; the retained top10 scores are cached. Total code scans, rows sorted (stable global sort), sequential bitmap-word-ID visits (one per nonzero-word intersection), 64-bit AND pairs, logical FP32 scores, and code/norm payload bytes are distinct units. No elapsed timing, sorted-order oracle, free query-specific code order, or cached relation materialization. Word-array payloads, bitmap word reads, depth checks, sorting memory and compute, 1536-byte shared scale table, and top10 maintenance have no assigned byte/time price. The optional uncached vector payload sum excludes relationship operations and sorting.",
              "code_layout":layout,"membership_index_bytes":{"bitmap":bitmap.nbytes,
                         "nonzero_word_ids":words.nbytes,"nonzero_word_offsets":word_ptr.nbytes},
              "by_threshold":summary}
    args.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
