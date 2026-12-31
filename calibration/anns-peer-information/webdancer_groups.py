"""Verify WebDancer's explicit search groups and compare lexical similarity to shuffled groups."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMIT = "ce278d31c0632bdd0710c451e0e4ca1d549d44d5"
PATH = "WebAgent/WebDancer/datasets/sample_traj.jsonl"
URL = f"https://raw.githubusercontent.com/Alibaba-NLP/DeepResearch/{COMMIT}/{PATH}"
EXPECTED = "269a4c063d7fa02a01ece5d865b9614b6f34ce422f412fa33d26c016eff6d2ba"
TOKEN = re.compile(r"(?u)\b\w\w+\b")


def load_groups(raw_path):
    data = raw_path.read_bytes() if raw_path.exists() else urlopen(URL,timeout=30).read()
    assert hashlib.sha256(data).hexdigest() == EXPECTED
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True,exist_ok=True)
        raw_path.write_bytes(data)
    lines = data.splitlines()
    groups = []
    for tid,line in enumerate(lines):
        transcript = json.loads(line)["messages"]
        for step,message in enumerate(transcript):
            if message["role"] != "assistant":
                continue
            for inner in re.findall(r"<tool_call>(.*?)</tool_call>",message["content"],re.S):
                tool = json.loads(inner)
                if tool["name"] != "search":
                    continue
                queries = tool["arguments"]["query"]
                if isinstance(queries,str):
                    queries = [queries]
                assert all(isinstance(q,str) and q.strip() for q in queries)
                assert len(queries) == len(set(queries))
                following = transcript[step+1]
                assert following["role"] == "user" and "<tool_response>" in following["content"]
                headers = re.findall(r"^A Google search for '(.*)' found \d+ results?:",following["content"],re.M)
                assert headers == queries
                groups.append((tid,queries))
    assert len(lines) == 200
    assert Counter(len(queries) for _,queries in groups) == {1:10,2:23,3:153,4:17,5:1}
    return groups


def lexical_similarity(queries):
    terms = [Counter(TOKEN.findall(q.lower())) for q in queries]
    assert all(terms)
    frequency = Counter(t for row in terms for t in row)
    vocabulary = {t:i for i,t in enumerate(sorted(frequency))}
    weights = np.zeros((len(queries),len(vocabulary)),dtype=np.float64)
    for i,row in enumerate(terms):
        for word,tf in row.items():
            weights[i,vocabulary[word]] = tf*(np.log((1+len(queries))/(1+frequency[word]))+1)
    weights /= np.linalg.norm(weights,axis=1,keepdims=True)
    return weights @ weights.T, len(vocabulary)


def cross_trajectory_permutation(group_owners,slots,rng):
    starts = np.r_[0,np.cumsum([len(s) for s in slots])]
    targets = np.repeat(group_owners,np.diff(starts))
    group_for_slot = np.repeat(np.arange(len(slots)),np.diff(starts))
    perm = rng.permutation(len(targets))
    # Swap conflicting positions until no query remains in its source trajectory
    # and no two queries supplied to the same group came from one trajectory.
    for g,indices in enumerate(slots):
        for i in indices:
            source = targets[perm[i]]
            if source != group_owners[g] and source not in targets[perm[indices[indices<i]]]:
                continue
            others = set(targets[perm[indices[indices!=i]]])
            for j in rng.permutation(len(perm)):
                h = group_for_slot[j]
                replacement = targets[perm[j]]
                if h == g or replacement == group_owners[g] or replacement in others or source == group_owners[h]:
                    continue
                if source not in targets[perm[slots[h][slots[h]!=j]]]:
                    perm[i],perm[j] = perm[j],perm[i]
                    break
            else:
                raise RuntimeError("No feasible cross-trajectory swap")
    assert np.array_equal(np.sort(perm),np.arange(len(perm)))
    assert np.all(targets[perm]!=targets)
    assert all(len(set(targets[perm[s]]))==len(s) for s in slots)
    return perm


def measure(groups):
    queries = [q for _,group in groups for q in group]
    owners = np.array([tid for tid,_ in groups])
    sizes = np.array([len(g) for _,g in groups])
    ends = np.r_[0,np.cumsum(sizes)]
    slots = [np.arange(a,b) for a,b in zip(ends[:-1],ends[1:],strict=True)]
    pairs = [(i,a,b) for i,s in enumerate(slots) for a,b in combinations(s,2)]
    group_id,left,right = np.asarray(pairs,dtype=int).T
    multi = sizes>1
    pair_count = np.bincount(group_id,minlength=len(groups))[multi]
    sim,n_terms = lexical_similarity(queries)
    def group_means(permutation):
        values = sim[permutation[left],permutation[right]]
        return np.bincount(group_id,weights=values,minlength=len(groups))[multi]/pair_count
    original = group_means(np.arange(len(queries)))
    rng = np.random.default_rng(20261212)
    shuffled = np.array([group_means(cross_trajectory_permutation(owners,slots,rng)) for _ in range(512)])
    placebo = shuffled.mean(axis=0)
    # Resample trajectories as clusters. The sampling unit can contain several calls.
    active,ix = np.unique(owners[multi],return_inverse=True)
    m = active.size
    draws = np.random.default_rng(20261213).integers(m,size=(8000,m))
    denominator = np.bincount(ix)[draws].sum(axis=1)
    def metric(x):
        bootstrap = np.bincount(ix,weights=x)[draws].sum(axis=1)/denominator
        return dict(mean=float(x.mean()),trajectory_bootstrap_95=np.quantile(bootstrap,[.025,.975]).tolist())
    return dict(
        source=dict(url=URL,commit=COMMIT,sha256=EXPECTED,source_type="Published sampled agent trajectories, recorded web search responses."),
        structure=dict(trajectories=200,search_calls=len(groups),queries=len(queries),width_counts=dict(sorted(Counter(int(s) for s in sizes).items())),
                       multi_query_groups=int(multi.sum()),trajectories_with_multi=int(m),within_group_duplicate_query_strings=0,
                       exact_ordered_response_headers_verified=len(queries),distinct_query_strings=len(set(queries))),
        specification=dict(tokenization=TOKEN.pattern,case="lowercase",word_counts="raw",idf="1+ln((1+588)/(1+document_frequency)), all queries, descriptive only",
                 stopword_removal=False,stemming=False,vocabulary_size=n_terms,normalization="L2",metric="cosine",
                 estimand="Mean cosine across unordered pairs within each call, then equally weighted mean over nonsingleton calls.",
                 placebo="512 seeded permutations of the same 588 original query instances; retain all destination group widths. No source trajectory equals the destination trajectory and all sources inside a placebo group differ.",
                 seeds=dict(placebo=20261212,trajectory_bootstrap=20261213),pair_count=len(pairs),
                 ci="Percentile trajectory cluster bootstrap, 8000 resamples among trajectories with at least one multi-query call. Fixed vocabulary, IDF and permutation ensemble."),
        equal_call_means=dict(original=metric(original),placebo=metric(placebo),paired_difference=metric(original-placebo),
                 placebo_mean_permutation_range_95=np.quantile(shuffled.mean(axis=1),[.025,.975]).tolist()),
        by_original_width={int(w):dict(calls=int(np.sum(sizes[multi]==w)),original_mean=float(original[sizes[multi]==w].mean()),
                                  placebo_mean=float(placebo[sizes[multi]==w].mean())) for w in np.unique(sizes[multi])},
        scope="Observed within-call lexical similarity only. Original search backend was web search. No dense embeddings, ANN neighbors, global arrival timestamps or response-time measurements.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw",type=Path,default=ROOT/"build/anns-cross-feedback/webdancer/sample_traj.jsonl")
    cli.add_argument("--output",type=Path,default=HERE/"webdancer-groups.json")
    args = cli.parse_args()
    report = measure(load_groups(args.raw))
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["equal_call_means"]))
