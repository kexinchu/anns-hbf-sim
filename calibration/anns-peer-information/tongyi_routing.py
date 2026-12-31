"""Native simultaneous search queries on a small exact dense retrieval corpus, CPU only."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from urllib.request import urlopen
from shutil import copyfileobj

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from native_search_calls import DEFAULT_CACHE, HERE, rows, tongyi_groups

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = ("config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json",
               "tokenizer_config.json", "vocab.txt")
URL_MARKER = re.compile(r"\*\s+【\d+†(https?://[^】]+)】")
PREFIX, END_RANK = 2, 6
SHUFFLES = 128


def fetch_model(cache):
    path = cache / "minilm"
    path.mkdir(exist_ok=True)
    for name in MODEL_FILES:
        target = path / name
        if target.exists():
            continue
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        tmp = target.with_suffix(".part")
        with urlopen(url) as response, tmp.open("wb") as output:
            copyfileobj(response, output)
        tmp.replace(target)
    return path


def documents(records, groups):
    """Keep the first nonempty title+snippet per URL in each corpus; exclude query headers."""
    source_docs = []
    raw, empty = 0, 0
    for ordinal, record in enumerate(records):
        session = []
        known = set(record["retrieved_urls"])
        messages = record["full_messages"]
        for group in (g for g in groups if g["ordinal"] == ordinal):
            i = group["message_index"]
            for response in messages[i+1:i+1+group["width"]]:
                text = " ".join(re.findall(r"^L\d+: ?(.*)$", response["content"], re.MULTILINE))
                matches = list(URL_MARKER.finditer(text))
                assert matches
                for n, match in enumerate(matches):
                    url = "".join(match[1].split())  # browser wraps long URL strings
                    assert url in known
                    end = matches[n+1].start() if n+1 < len(matches) else len(text)
                    passage = " ".join(text[match.end():end].strip().removeprefix("Title:").split())
                    raw += 1
                    if passage:
                        session.append((url, passage))
                    else:
                        empty += 1
        source_docs.append(session)
    return source_docs, {"matched_return_url_occurrences": raw, "empty_result_occurrences": empty}


def index_texts(source_docs, allowed):
    by_url = {}
    for ordinal in allowed:
        for url, passage in source_docs[ordinal]:
            by_url.setdefault(url, passage)
    # One indexed document per distinct, non-empty exact passage. Resolve URL aliases lexically.
    passages = {}
    for url in sorted(by_url):
        passages.setdefault(by_url[url], url)
    return list(passages), len(by_url)


def embeddings(texts, cache):
    import torch
    from transformers import AutoModel, AutoTokenizer

    path = fetch_model(cache)
    weights_hash = sha256((path/"model.safetensors").read_bytes()).hexdigest()
    assert weights_hash == "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
    signature = sha256(json.dumps([REVISION, 128, texts], ensure_ascii=False).encode()).hexdigest()
    filename = cache / ("minilm-"+signature+".npy")
    if filename.exists():
        return np.load(filename, allow_pickle=False), weights_hash
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True).eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            batch = tokenizer(texts[start:start+32], padding=True, truncation=True, max_length=128,
                              return_tensors="pt")
            output = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (output*mask).sum(1) / mask.sum(1)
            vectors.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
    matrix = np.concatenate(vectors)
    assert matrix.shape == (len(texts), 384)
    np.save(filename, matrix)
    return matrix, weights_hash


def prepare(cache):
    records = rows("tongyi", cache)
    groups = tongyi_groups(records)
    source_docs, counts = documents(records, groups)
    sets = {
        "all": list(range(32)),
        "odd_corpus_even_queries": list(range(1, 32, 2)),
        "even_corpus_odd_queries": list(range(0, 32, 2)),
    }
    corpora = {key: index_texts(source_docs, allowed) for key, allowed in sets.items()}
    strings = sorted({t for texts, _ in corpora.values() for t in texts} |
                     {q for g in groups for q in g["queries"]})
    vectors, weights_hash = embeddings(strings, cache)
    index = {t:i for i,t in enumerate(strings)}
    return groups, corpora, counts, index, vectors, weights_hash


if __name__ == "__main__" and os.environ.get("ENCODE_ONLY"):
    prepare(DEFAULT_CACHE)
    print("Verified and cached embeddings")
    raise SystemExit

def score_group(q, donors, rank, hits, sizes):
    """One candidate replacement, chosen without exact hits and bounded by the private score budget."""
    extras = rank[q, PREFIX:END_RANK]
    private = extras[0]
    opened = np.unique(rank[donors, :PREFIX]) if len(donors) else []
    candidates = extras[np.isin(extras, opened)]
    affordable = candidates[sizes[candidates] <= sizes[private]]
    selected = affordable[0] if len(affordable) else private
    assert sizes[selected] <= sizes[private]
    return selected, np.array([
        int(len(candidates) > 0),
        int(hits[q, candidates].sum() > 0),
        int(len(affordable) > 0),
        int(selected != private),
        hits[q, selected]-hits[q, private],
        sizes[private]-sizes[selected],
    ], dtype=np.int64)


def evaluate(groups, passages, by_url, index, vectors, seed):
    base = vectors[[index[t] for t in passages]]
    group_idx, queries, sessions = [], [], []
    for g in groups:
        idx = list(range(len(queries), len(queries)+g["width"]))
        queries.extend(g["queries"])
        sessions.extend([g["qid"]]*g["width"])
        group_idx.append(idx)
    q = vectors[[index[t] for t in queries]]
    sessions = np.array(sessions)
    # Normalize the centroids after training, then reassign *both* documents and queries to
    # normalized centroids by inner product. All routing and exact top-10 use the same vectors.
    km = KMeans(n_clusters=64, n_init=3, max_iter=100, random_state=731).fit(base)
    centers = km.cluster_centers_
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    assigned = np.argmax(base @ centers.T, axis=1)
    rank = np.argsort(-(q @ centers.T), axis=1, kind="stable")[:, :END_RANK]
    truth = np.argsort(-(q @ base.T), axis=1, kind="stable")[:, :10]
    sizes = np.bincount(assigned, minlength=64)
    hits = np.zeros((len(q),64), dtype=np.int64)
    np.add.at(hits, (np.arange(len(q))[:, None], assigned[truth]), 1)
    assert np.all(hits.sum(axis=1)==10)
    raw_qids = np.arange(len(q))
    native = np.zeros((len(q),6),dtype=np.int64)
    private_load = chosen_load = prefix_load = 0
    private_score=chosen_score=0
    for members in group_idx:
        selected = []
        for i in members:
            donor = [n for n in members if n != i]
            c, native[i] = score_group(i, donor, rank, hits, sizes)
            selected.append(c)
        p = rank[members,:PREFIX].ravel()
        prefix_load += sizes[np.unique(p)].sum()
        private_load += sizes[np.unique(rank[members,:PREFIX+1])].sum()
        chosen_load += sizes[np.unique([*p, *selected])].sum()
        private_score += sizes[rank[members,:PREFIX+1]].sum()
        chosen_score += sizes[p].sum()+sizes[selected].sum()
    assert chosen_score <= private_score and chosen_load <= private_load
    multi = np.array([i for slot in group_idx if len(slot)>1 for i in slot], dtype=np.int64)
    n = len(multi)
    conditional_rng = np.random.default_rng(seed)
    control = np.zeros((SHUFFLES,len(q),6),dtype=np.int64)
    # Keep each focal string and its real width. Draw B−1 different sessions other than its
    # own and one originally batched query from each, uniformly. Partners may recur for
    # different focal queries. These focal controls do not define whole-batch memory traffic.
    pool = {s:multi[sessions[multi]==s] for s in np.unique(sessions[multi])}
    eligible = {s:np.array([k for k in pool if k != s]) for s in pool}
    for group in group_idx:
        if len(group)==1:
            continue
        for i in group:
            for it in range(SHUFFLES):
                ss = conditional_rng.choice(eligible[sessions[i]], len(group)-1, replace=False)
                donors = [conditional_rng.choice(pool[s]) for s in ss]
                _, control[it,i] = score_group(i, donors, rank, hits, sizes)
    work = {
        "all_queries":len(q), "multi_queries":n, "multi_search_turns":sum(len(m)>1 for m in group_idx),
        "nonempty_url_docs":by_url, "indexed_distinct_passages":len(base),
        "clusters":len(sizes), "min_median_max_list_rows":[int(sizes.min()),float(np.median(sizes)),int(sizes.max())],
        "prefix2_exact_hits":int(hits[raw_qids[:,None],rank[:,:PREFIX]].sum()),
        "private3_exact_hits":int(hits[raw_qids[:,None],rank[:,:PREFIX+1]].sum()),
        "prefix2_union_rows":int(prefix_load), "private3_union_rows":int(private_load),
        "chosen_union_rows":int(chosen_load),
        "private3_scored_pairs":int(private_score), "chosen_scored_pairs":int(chosen_score),
    }
    list_only = np.array([g["kind"] == "one_list" for g in groups for _ in g["queries"]])
    return work, native[multi], control[:,multi,:], sessions[multi], list_only[multi]


METRICS = ["peer_prefix_intersects_own_ranks_3_to_6",
           "intersection_contains_at_least_one_exact_top10_document",
           "an_intersecting_list_costs_no_more_than_own_third",
           "own_third_is_replaced",
           "chosen_minus_private3_exact_hits",
           "private3_minus_chosen_scored_pairs"]


def summarize(parts):
    obs = np.concatenate([r[1] for r in parts])
    ctrl = np.concatenate([r[2] for r in parts], axis=1)
    qids = np.concatenate([r[3] for r in parts])
    sessions = np.unique(qids)
    session_mask = (sessions[:,None] == qids).astype(float)
    sampling = np.random.default_rng(991).multinomial(len(sessions), np.ones(len(sessions))/len(sessions), 2000)
    effect = (sampling @ session_mask) @ (obs-ctrl.mean(0)) / (sampling @ session_mask).sum(1)[:,None]
    metrics = {}
    for i, name in enumerate(METRICS):
        metrics[name] = {
            "native_total":int(obs[:,i].sum()), "native_per_multi_query":float(obs[:,i].mean()),
            "mixed_per_multi_query_mean":float(ctrl[:,:,i].mean()),
            "native_minus_mixed_cluster_bootstrap_95pct":list(np.quantile(effect[:,i],[.025,.975])),
        }
    work = [r[0] for r in parts]
    private_hits=sum(w["private3_exact_hits"] for w in work)
    new_hits=private_hits+int(obs[:,4].sum())
    nq=sum(w["all_queries"] for w in work)
    list_only = np.concatenate([r[4] for r in parts])
    return {"work_by_index":work, "multi_query_metrics":metrics,
            "native_list_only": {
                "queries":int(list_only.sum()),
                "relevant_extra_list_exists":int(obs[list_only,1].sum()),
                "relevant_extra_list_exists_mixed_control_mean":float(ctrl[:,list_only,1].mean()),
                "chosen_minus_private3_exact_hits":int(obs[list_only,4].sum()),
            },
            "private3_all_query_exact_recall":private_hits/(10*nq),
            "chosen_all_query_exact_recall":new_hits/(10*nq),
            "chosen_all_query_exact_hits":new_hits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=HERE/"tongyi-routing.json")
    args=parser.parse_args()
    groups, corpora, counts, index, vectors, weights_hash=prepare(args.cache)
    outputs={}
    with threadpool_limits(limits=1):
        for n,(key,(passages, by_url)) in enumerate(corpora.items()):
            test = groups if key=="all" else [g for g in groups if g["ordinal"]%2==n-1]
            outputs[key]=evaluate(test, passages, by_url, index, vectors, seed=91281+n)
    import sklearn, torch, transformers
    report={"source":"native-search-calls.json Tongyi only; first 32 full sessions",
            "dependencies":{"numpy":np.__version__,"sklearn":sklearn.__version__,
                            "torch":torch.__version__,"transformers":transformers.__version__},
            "model":{"name":MODEL,"sha":REVISION,"weights_sha256":weights_hash,
                     "encoding":"128-token transformer masked mean pool then unit normalization; CPU float32"},
            "design":{"base":"first nonempty browser-returned title+snippet per full URL; collapse whitespace; de-duplicate identical passages across URLs; no reply query header or reason text",
                      "same_session_corpus":"all 32 sessions contribute search results and queries",
                      "crossfit_corpus":"separate indexes using 0-based even/odd sessions only, with queries from the opposite half; a URL may occur on both halves",
                      "index":"64 KMeans centroids fit on corpus only, normalized and reassigned by cosine; random_state=731, n_init=3. Exact truth by exhaustive cosine top10; ties stable by corpus order",
                      "private":"first two lists mandatory, then scan rank 3",
                      "chosen":"try own ranks 3..6 already opened by a different query's mandatory top two in the same original search turn; choose best-ranked costing at most own rank 3; otherwise own rank 3; score all chosen rows for focal. Uses no exact hit information",
                      "control":"for each multi-query focal, preserve text and width. 128 controls independently sample B-1 distinct other sessions uniform, then one originally batched search per donor session uniform. Same control test corpus. Seed 91281 for pooled, 91282/3 for held-out; no timestamps or arrivals",
                      "bootstrap":"paired native minus average mixed scalar per focal, 2000 bootstrap draws clustered by contributing query session, denominator summed per resampled session; conditional on fixed indexes, corpus and model",
                      "work":"scored pairs include repeat scoring across queries; union rows count each opened list once per entire real group even for private3. These are static work counts with ideal sharing, not runtime or DRAM traffic",
                      "limitations":"printed snippets condition the candidate corpus. Held-out index removes a query session's personal contributions, changes its retrieval problem, and still uses a benchmark-selected corpus. The actor used an AgentIR retrieval backend that can receive reasoning context. This gate embeds search strings alone. Gold is the local encoder exact top10, not published AgentIR output or judged relevance."},
            "input_counts":counts, "same_session_corpus":summarize([outputs["all"]]),
            "crossfit_session_disjoint_corpus":summarize([outputs["odd_corpus_even_queries"],outputs["even_corpus_odd_queries"]])}
    args.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
