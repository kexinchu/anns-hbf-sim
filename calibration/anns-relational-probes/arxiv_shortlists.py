"""Exact short-list generation and long-list verification for the grouped citation predicate."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def contains(sorted_ids, query):
    lo, hi, probes = 0, len(sorted_ids), 0
    while lo < hi:
        mid = (lo+hi)//2
        value = int(sorted_ids[mid])
        probes += 1
        if value == query:
            return True, probes
        if value < query:
            lo = mid+1
        else:
            hi = mid
    return False, probes


def cursor_membership(ids,target,state):
    # Candidate IDs arrive in increasing order. Keep the first posting at
    # or beyond the previous target; gallop to bracket the next target.
    pos,value=state
    n=len(ids)
    reads=0
    if pos==n:
        return False,state,0
    if value is None:
        value=int(ids[pos]); reads+=1
    if value>=target:
        return value==target,(pos,value),reads
    lower=pos
    upper=n
    upper_value=None
    jump=1
    while pos+jump<n:
        probe=pos+jump
        v=int(ids[probe]); reads+=1
        if v==target:
            return True,(probe,v),reads
        if v>target:
            upper,upper_value=probe,v
            break
        lower=probe
        jump*=2
    while lower+1<upper:
        mid=(lower+upper)//2
        v=int(ids[mid]); reads+=1
        if v==target:
            return True,(mid,v),reads
        if v<target:
            lower=mid
        else:
            upper,upper_value=mid,v
    return False,(upper,upper_value),reads


def shortlists(sources, minimum, reverse, forward):
    """Lengths are known via CSR offsets. Forward and reverse membership give the same bit."""
    cost=Counter()
    accepted=[]
    if len(sources)<minimum:
        cost["too_few_query_refs"]=1
        return accepted,cost
    lists=[]
    for key in sources:
        a,b=reverse.indptr[key:key+2]
        if b>a:
            lists.append((int(b-a),int(key)))
    if len(lists)<minimum:
        cost["too_few_nonempty"]=1
        return accepted,cost
    lists.sort()
    take=len(lists)-minimum+1
    short,long=lists[:take],lists[take:]
    # Probe less frequent withheld lists first, which can reject quickly if m witnesses are rare.
    cost["short_lists"]=len(short)
    cost["long_lists"]=len(long)
    touched=Counter()
    for length,key in short:
        hits=reverse.indices[reverse.indptr[key]:reverse.indptr[key+1]]
        for i in hits:
            touched[int(i)]+=1
        cost["short_sequential_ids"]+=length
    cost["distinct_generated"]=len(touched)
    cursor={key:(0,None) for _,key in long}
    for doc in sorted(touched):
        count=touched[doc]
        if count>=minimum:
            accepted.append(doc)
            cost["accepted_from_short_only"]+=1
            continue
        fp,fq=forward.indptr[doc:doc+2]
        if fq-fp<minimum:
            cost["degree_rejections"]+=1
            continue
        for ordinal,(length,key) in enumerate(long):
            reverse_ids=reverse.indices[reverse.indptr[key]:reverse.indptr[key+1]]
            yes,on_reverse=contains(reverse_ids,doc)
            # Price the same decision sequence on alternative, already indexed access paths.
            # Each alternative executes independently and checks the same membership.
            if fq-fp<length:
                yes_forward,smaller=contains(forward.indices[fp:fq],key)
                assert yes_forward==yes
            else:
                smaller=on_reverse
            from_cursor,cursor[key],shared_reads=cursor_membership(reverse_ids,doc,cursor[key])
            assert yes==from_cursor
            cost["cursor_gallop_ids"]+=shared_reads
            cost["long_membership_tests"]+=1
            cost["reverse_binary_ids"]+=on_reverse
            cost["smaller_binary_ids"]+=smaller
            count+=int(yes)
            remaining=len(long)-ordinal-1
            if count>=minimum:
                accepted.append(doc)
                cost["accepted_during_long_tests"]+=1
                if remaining:
                    cost["early_accept_with_unread_long_lists"]+=1
                break
            if count+remaining<minimum:
                cost["rejected_during_long_tests"]+=1
                if remaining:
                    cost["early_reject_with_unread_long_lists"]+=1
                break
    return sorted(accepted),cost


def metrics(rows):
    keys=["cursor_gallop_ids","short_plus_cursor_gallop_ids","full_sequential_ids","short_sequential_ids","long_membership_tests","reverse_binary_ids",
          "smaller_binary_ids","short_plus_reverse_binary_ids","short_plus_smaller_binary_ids",
          "distinct_generated","accepted_from_short_only","accepted_during_long_tests",
          "early_accept_with_unread_long_lists","early_reject_with_unread_long_lists",
          "degree_rejections","exact_vector_scores"]
    cost={}
    for key in keys:
        v=[r.get(key,0) for r in rows]
        cost[key]={"sum":sum(v),"median":float(np.median(v)),"mean":float(np.mean(v)),"p95":float(np.quantile(v,.95))}
    return {"queries":len(rows),"num_full_top10":sum(r["exact_vector_scores"]>=10 for r in rows),
            "no_legal_document":sum(r["exact_vector_scores"]==0 for r in rows),
            "too_few_query_refs":sum(r.get("too_few_query_refs",0) for r in rows),
            "too_few_nonempty_lists":sum(r.get("too_few_nonempty",0) for r in rows),
            "wins_ties_against_full_ids_cursor_gallop":[sum(r["short_plus_cursor_gallop_ids"]<r["full_sequential_ids"] for r in rows),
                                                        sum(r["short_plus_cursor_gallop_ids"]==r["full_sequential_ids"] for r in rows)],
            "wins_ties_against_full_ids_reverse_binary":[sum(r["short_plus_reverse_binary_ids"]<r["full_sequential_ids"] for r in rows),
                                                        sum(r["short_plus_reverse_binary_ids"]==r["full_sequential_ids"] for r in rows)],
            "wins_ties_against_full_ids_smaller_binary":[sum(r["short_plus_smaller_binary_ids"]<r["full_sequential_ids"] for r in rows),
                                                         sum(r["short_plus_smaller_binary_ids"]==r["full_sequential_ids"] for r in rows)],
            "ledger":cost}


def main():
    from scipy.sparse import csr_matrix
    from arxiv_citations import CUTOFFS, K, NQUERIES, SEED, SHA, load, ranking

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/"build/anns-relational-probes")
    p.add_argument("--reference",type=Path,default=HERE/"arxiv-citations.json")
    p.add_argument("--out",type=Path,default=HERE/"arxiv-shortlists.json")
    args=p.parse_args()
    edges,features,years,train,test=load(args.cache/"arxiv.zip")
    baseline=json.loads(args.reference.read_text())
    assert baseline["archive_sha256"]==SHA and np.all(years[train]<=2017) and np.all(years[test]>=2019)
    trials={ (r["query"],r["m"]):r for row in baseline["per_trial"]
             for r in [dict(zip(baseline["per_trial_columns"],row))] }
    queries=np.random.default_rng(SEED).choice(test,size=NQUERIES,replace=False)
    assert sorted(set(q for q,_ in trials))==sorted(queries)
    n=len(features)
    raw=csr_matrix((np.ones(len(edges),dtype=np.int32), (edges[:,0],edges[:,1])),shape=(n,n))
    raw.sum_duplicates()
    raw.data[:]=1
    raw.sort_indices()
    forward=raw[train]
    reverse=forward.T.tocsr()
    reverse.sort_indices()
    assert forward.nnz==baseline["train_unique_citations"]
    features/=np.linalg.norm(features,axis=1,keepdims=True)
    corpus=features[train]
    result={}
    hash_ids=sha256()
    checked=0
    for m in CUTOFFS:
        rows=[]
        for q in queries:
            q=int(q)
            refs=raw.indices[raw.indptr[q]:raw.indptr[q+1]]
            actual,counts=shortlists(refs,m,reverse,forward)
            # Full independent forward-row predicate, plus the other runner's reverse
            # enumeration, answer and scan depth. No sorted candidate vector oracle.
            gold=np.flatnonzero((forward @ raw[q].T).toarray()[:,0]>=m)
            assert np.array_equal(np.array(actual,dtype=np.int32),gold)
            local_ids=ranking(corpus,features[q],np.array(actual,dtype=np.int32),train)[:K]
            prior=trials[q,m]
            assert np.array_equal(train[local_ids],prior["top_ids"]) and len(actual)==prior["eligible_scored"]
            assert len(refs)==prior["references"]
            full=prior["posting_entries"]
            assert full==(0 if prior["short_skip"] else sum(reverse.indptr[r+1]-reverse.indptr[r] for r in refs))
            counter=dict(counts,full_sequential_ids=full,exact_vector_scores=len(actual),
                         short_plus_cursor_gallop_ids=counts["short_sequential_ids"]+counts["cursor_gallop_ids"],
                         short_plus_reverse_binary_ids=counts["short_sequential_ids"]+counts["reverse_binary_ids"],
                         short_plus_smaller_binary_ids=counts["short_sequential_ids"]+counts["smaller_binary_ids"])
            rows.append(counter)
            hash_ids.update(np.asarray([q,m,len(local_ids),*train[local_ids]],dtype="<i4").tobytes())
            checked+=1
        full=[r for r in rows if r["exact_vector_scores"]>=K]
        result[str(m)]={"all":metrics(rows),"full_top10_only":metrics(full) if full else None}
    report={"dataset":"ogbn-arxiv original directed graph, complete as-recorded reference sets",
            "official":"https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv",
            "archive_sha256":SHA,"full_enumeration_reference_sha256":sha256(args.reference.read_bytes()).hexdigest(),
            "queries":len(queries), "queries_in_order_sha256_le_i4":sha256(np.asarray(queries,dtype="<i4").tobytes()).hexdigest(),
            "cutoffs":CUTOFFS,"train_documents":len(train),"train_unique_citations":forward.nnz,
            "method":"Use exactly arxiv_citations.py's query sample, vectors, directed citations, time split, deduplication and tie-breaks. If there are fewer than m actual references or fewer than m nonempty inverted lists, answer empty via metadata. Put the longest m-1 nonempty lists aside (length then reference-ID ordering). Scan all remaining short lists into candidate hit counters. A valid document must occur in at least one scanned list. Accept immediately if the short count reaches m; otherwise reject any candidate with total distinct outgoing degree <m. Check held-out lists from shortest to longest until count reaches m or remaining lists cannot reach m. Exact cosine scoring happens once per accepted paper; nonqualifying papers get none.",
            "prior_algorithm":"This is the standard threshold-over-postings long/short partition (MergeOpt family), using counters on scanned entries. See Li, Lu and Lu, ICDE 2008, §2: https://www.ics.uci.edu/~chenli/pub/icde08-stringsearch.pdf",
            "ledger":"Short sequential IDs count instances, not distinct addresses. Each membership decision is checked by three alternatives: binary search in the long inverted list, binary search on the shorter of the inverted and candidate forward lists, or gallop from a retained cursor in each long list then binary-search its bracket. All process generated candidates in ascending ID order for identical decision sequences. A cached cursor value can answer later tests without another posting read. Other inspected integers are charged including repeated or cacheable reads; alternative ledgers do not add together. The cursor method requires candidate ordering (number sorted = distinct_generated) and one cursor per long list. A preindexed hash/bitset would instead price the recorded number of long membership calls and have a different memory footprint. Length/offset lookups, feature reads, counter updates, branch/sort overhead and cache behavior have no shared latency assigned. All compare to the full postings scan with the same directory fast-empty gate; integer touches are logical, not bytes transferred. No query-specific co-citation cache.",
            "validation":{"ordered_top10_or_short_answers_and_complete_legal_sets_checked":checked,
                          "answer_sha256_m_then_query_node_ids":hash_ids.hexdigest(),
                          "independent_forward_sparse_product_and_external_full_enumeration":True},
            "by_m":result}
    args.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
