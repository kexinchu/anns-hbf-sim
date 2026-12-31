"""Exact vector top-k under a MovieLens two-hop co-liker predicate."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from numba import njit
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/"anns-peer-information"))
from tongyi_routing import embeddings, MODEL, REVISION

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ZIP_SHA = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
REGIONS, NQUERIES = 32, 256


def load_data(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(URL, path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ZIP_SHA
    with ZipFile(path) as z:
        movies = [r.split("::") for r in z.read("ml-1m/movies.dat").decode("latin-1").splitlines()]
        ratings = np.array([list(map(int,r.split(b"::"))) for r in
                            z.read("ml-1m/ratings.dat").splitlines()], dtype=np.int64)
    movies = sorted(movies, key=lambda x:int(x[0]))
    texts = [f"{title}. Genres: {genres.replace('|', ', ')}." for _,title,genres in movies]
    return np.array([int(x[0]) for x in movies]), texts, ratings


def csr(indices):
    """Each row holds sorted int32 entity IDs."""
    return (np.r_[0, np.cumsum([len(row) for row in indices])].astype(np.int64),
            np.array([x for row in indices for x in sorted(row)], dtype=np.int32))


def graph_and_queries(movie_ids, ratings):
    user, movie, stars, timestamp = ratings[ratings[:,2] >= 4].T
    movies = np.searchsorted(movie_ids,movie)
    assert np.array_equal(movie_ids[movies],movie)
    users = np.unique(ratings[:,0])
    order = np.random.default_rng(6281).permutation(users)
    held = set(order[:len(users)//10])
    held_likes = defaultdict(list)
    graph_users = [[] for _ in range(int(users.max())+1)]
    graph_items = [[] for _ in movie_ids]
    for u,i,t in zip(user,movies,timestamp):
        if u in held:
            held_likes[int(u)].append((int(t),int(i)))
        else:
            graph_users[u].append(i)
            graph_items[i].append(u)
    prng = np.random.default_rng(33017)
    pairs = []
    for u in prng.permutation(sorted(held)):
        records = sorted(held_likes[u], reverse=True)
        if len(records)>=2:
            anchor, seed = records[0][1], records[1][1]
            assert anchor != seed
            pairs.append((int(u), seed, anchor))
        if len(pairs) == NQUERIES:
            break
    assert len(pairs) == NQUERIES
    return graph_users, graph_items, pairs


def vector_data(texts, cache):
    cache.mkdir(exist_ok=True, parents=True)
    vectors, sha = embeddings(texts, cache)
    labels = KMeans(n_clusters=REGIONS, random_state=731, n_init=3, max_iter=100).fit_predict(vectors)
    return vectors, labels.astype(np.int32), sha


def prepare(args):
    movie_ids,texts,ratings = load_data(args.cache/"ml-1m.zip")
    with threadpool_limits(limits=1):
        vectors,labels,sha = vector_data(texts, args.model_cache)
    return movie_ids, ratings, vectors, labels, sha


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/"build/anns-relational-probes")
    parser.add_argument("--model-cache", type=Path, default=ROOT/"build/anns-cross-feedback/native-search-traces")
    parser.add_argument("--out", type=Path, default=HERE/"movielens.json")
    parser.add_argument("--prepare", action="store_true")
    return parser.parse_args()


if __name__ == "__main__" and "--prepare" in sys.argv:
    prepare(options())
    print("Encoded all MovieLens catalog titles and genres")
    raise SystemExit

@njit
def materialize_all(seed, user_ptr, user_items, item_ptr, item_users):
    counts = np.zeros(len(item_ptr)-1,dtype=np.int32)
    entries = item_ptr[seed+1]-item_ptr[seed]
    for i in range(item_ptr[seed], item_ptr[seed+1]):
        u = item_users[i]
        for j in range(user_ptr[u], user_ptr[u+1]):
            counts[user_items[j]] += 1
            entries += 1
    return counts, entries


@njit
def point(seed, item, m, item_ptr, item_users, bitmap):
    a,b=seed,item
    if item_ptr[a+1]-item_ptr[a] > item_ptr[b+1]-item_ptr[b]:
        a,b=b,a
    stop=item_ptr[a+1]
    hits=0
    start=item_ptr[a]
    for j in range(start,stop):
        u=item_users[j]
        hits += int((bitmap[b,u//64] >> np.uint64(u%64)) & np.uint64(1))
        if hits>=m or hits+stop-j-1<m:
            return hits>=m,j-start+1
    return False,0


@njit
def bitcount(x):
    x -= (x >> np.uint64(1)) & np.uint64(0x5555555555555555)
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x+(x >> np.uint64(4))) & np.uint64(0x0f0f0f0f0f0f0f0f)
    return int((x*np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit
def bitmap_point(seed, item, m, bitmap, word_ptr, words):
    a,b=seed,item
    if word_ptr[a+1]-word_ptr[a] > word_ptr[b+1]-word_ptr[b]:
        a,b=b,a
    hits=0
    start=word_ptr[a]; stop=word_ptr[a+1]
    for j in range(start,stop):
        w=words[j]
        hits += bitcount(bitmap[a,w] & bitmap[b,w])
        if hits>=m or hits+64*(stop-j-1)<m:
            return hits>=m,j-start+1
    return False,0


@njit
def traverse(mode, seed, anchor, m, ranked, item_ptr,item_users,bitmap, word_ptr,words,
             labels,region_ptr,region_items,expected_region):
    """A = sparse point, C = switch to regional expansion, bitmap = strong point baseline."""
    matches=np.full(10,-1,dtype=np.int32)
    size=0
    visited=lookups=updates=directories=wallet=bitmap_words=regions=0
    if item_ptr[seed+1]-item_ptr[seed] < m:
        return matches, np.array([visited,lookups,updates,directories,wallet,bitmap_words,regions])
    by_region=np.zeros(REGIONS, dtype=np.int64)
    built=np.zeros(REGIONS,dtype=np.int64)
    local_count=np.zeros(len(item_ptr)-1,dtype=np.int32)
    for item in ranked:
        if item==seed or item==anchor or item_ptr[item+1]-item_ptr[item]<m:
            continue
        wallet+=1
        r=labels[item]
        if mode==2 and not built[r] and by_region[r]>=expected_region[r]:
            built[r]=1
            regions+=1
            for j in range(item_ptr[seed],item_ptr[seed+1]):
                visited+=1; directories+=1
                ur=item_users[j]*REGIONS+r
                for k in range(region_ptr[ur],region_ptr[ur+1]):
                    local_count[region_items[k]]+=1
                    updates+=1; visited+=1
        if mode==1:
            ok,n=bitmap_point(seed,item,m,bitmap,word_ptr,words)
            bitmap_words+=n
        elif mode==2 and built[r]:
            ok=local_count[item]>=m
        else:
            ok,n=point(seed,item,m,item_ptr,item_users,bitmap)
            visited+=n; lookups+=n
            by_region[r]+=n
        if ok:
            matches[size]=item; size+=1
            if size==10:
                break
    return matches, np.array([visited,lookups,updates,directories,wallet,bitmap_words,regions])


def summarize(trials):
    def aggregate(part):
        methods=["A","B","C","bitmap"]
        fields=["edge_visits","membership_tests","counter_increments","bucket_lookups",
                "candidates_verified","word_intersections","built_regions","vector_scores_possible"]
        ac=np.array([t["A"][0] for t in part])
        bc=np.array([t["B"][0] for t in part])
        cc=np.array([t["C"][0] for t in part])
        bm=np.array([t["bitmap"][5] for t in part])
        def stats(a):
            return {"min":int(a.min()),"p25":float(np.quantile(a,.25)),
                    "median":float(np.median(a)),"p75":float(np.quantile(a,.75)),
                    "max":int(a.max())}
        return {"templates":len(part),"full_top10":sum(t["n_out"]==10 for t in part),
                "A_B_edge_visit_wins_ties":[int((ac<bc).sum()),int((bc<ac).sum()),int((ac==bc).sum())],
                "C_fewer_edges_than_both":int((cc<np.minimum(ac,bc)).sum()),
                "point_bm_word_intersections":stats(bm),
                "sum_min_A_B_edge_visits":int(np.minimum(ac,bc).sum()),
                "sum_min_A_B_C_edge_visits":int(np.minimum(np.minimum(ac,bc),cc).sum()),
                "median_seed_degree":float(np.median([r["seed_degree"] for r in part])),
                "median_eligible_documents":float(np.median([r["eligible"] for r in part])),
                "edge_visit_distribution":{key:stats(np.array([r[key][0] for r in part])) for key in ["A","B","C"]},
                "totals":{key:dict(zip(fields, map(int, np.sum([r[key] for r in part], axis=0))))
                          for key in methods}}
    return {str(m):{"all":aggregate([r for r in trials if r["m"]==m]),
                    "full_top10_only":aggregate([r for r in trials if r["m"]==m and r["n_out"]==10])}
            for m in sorted({r["m"] for r in trials})}


def main():
    from scipy.sparse import csr_matrix
    args=options()
    movie_ids, ratings, v,labels,sha=prepare(args)
    g_users,g_movies,pairs=graph_and_queries(movie_ids,ratings)
    up,ui=csr(g_users)
    ip,iu=csr(g_movies)
    degree=np.diff(ip)
    pop=len(g_users)
    bitmap=np.zeros((len(movie_ids),(pop+63)//64),dtype=np.uint64)
    for i,users in enumerate(g_movies):
        user_ids=np.array(users,dtype=np.int64)
        np.bitwise_or.at(bitmap[i],user_ids//64,np.left_shift(np.uint64(1),(user_ids%64).astype(np.uint64)))
    wp,words=csr([np.flatnonzero(w) for w in bitmap])
    region_lists=[[] for _ in range(pop*REGIONS)]
    for u,items in enumerate(g_users):
        for x in items:
            region_lists[u*REGIONS+labels[x]].append(x)
    rp,ri=csr(region_lists)
    active=sum(bool(r) for r in g_users)
    mean_per_user=np.bincount(labels[ui],minlength=REGIONS)/active
    graph=csr_matrix((np.ones(len(iu),dtype=np.int32),iu,ip),shape=(len(movie_ids),pop))
    trials=[]
    with threadpool_limits(limits=1):
        sims=v[[p[2] for p in pairs]] @ v.T
        order=np.argsort(-sims,axis=1,kind="stable")
    # Independent SciPy matrix product as a complete structured oracle; no dense co-like table is an execution input.
    all_gold=(graph @ graph[[s for _,s,_ in pairs]].T).toarray().T
    checked=0
    out_hash=hashlib.sha256()
    for q,(actor,seed,anchor) in enumerate(pairs):
        ground=all_gold[q]
        counts,b_visits=materialize_all(seed,up,ui,ip,iu)
        assert np.array_equal(counts,ground)
        for m in [2,8,32,128]:
            valid=(ground>=m); valid[[seed,anchor]]=False
            gold=order[q][valid[order[q]]][:10]
            ranked=order[q]
            eligible=int(valid.sum())
            pool_geo=(degree>=m); pool_geo[[seed,anchor]]=False
            possible_scores=int(pool_geo.sum()) if degree[seed]>=m else 0
            entry={"q":q,"m":m,"seed_degree":int(degree[seed]),
                   "eligible":eligible,"n_out":len(gold)}
            for mode,name in [(0,"A"),(1,"bitmap"),(2,"C")]:
                matched,ledger=traverse(mode,seed,anchor,m,ranked,ip,iu,bitmap,wp,words,labels,rp,ri,
                                        degree[seed]*(1+mean_per_user))
                assert np.array_equal(matched[matched>=0],gold)
                entry[name]=list(map(int,ledger))+[possible_scores]
                checked+=1
            if degree[seed]<m:
                mv=updates=0
            else:
                mv=int(b_visits); updates=mv-int(degree[seed])
            # B ranks only eligible docs, a separate execution from filtering a precomputed global ordering.
            eligible_ids=np.flatnonzero((counts>=m) & (np.arange(len(v))!=seed) & (np.arange(len(v))!=anchor))
            b_rank=eligible_ids[np.argsort(-sims[q,eligible_ids],kind="stable")][:10]
            assert np.array_equal(b_rank,gold)
            entry["B"]=[mv,0,updates,0,0,0,0,eligible]
            checked+=1
            out_hash.update(np.array([q,m,len(gold),*gold],dtype="<i4").tobytes())
            trials.append(entry)
    args.cache.mkdir(exist_ok=True,parents=True)
    (args.cache/"trials.jsonl").write_text("".join(json.dumps(r)+"\n" for r in trials))
    by_query=defaultdict(dict)
    for trial in trials:
        by_query[trial["q"]][trial["m"]] = trial
    switches = []
    for q, runs in by_query.items():
        loose, strict = runs[2], runs[128]
        if (loose["n_out"] == strict["n_out"] == 10 and
                loose["A"][0] < loose["B"][0] and strict["B"][0] < strict["A"][0]):
            switches.append({"template_ordinal":q, "seed_degree":strict["seed_degree"],
                             "m2_A_B_edges":[loose["A"][0],loose["B"][0]],
                             "m128_A_B_edges":[strict["A"][0],strict["B"][0]],
                             "m128_eligible":strict["eligible"]})
    result={"source":URL,"credits":"F. Maxwell Harper and Joseph A. Konstan, The MovieLens Datasets: History and Context, 2015. https://doi.org/10.1145/2827872",
            "archive_sha256":ZIP_SHA,"raw_ratings":len(ratings),"raw_users":len(np.unique(ratings[:,0])),
            "catalog_movies":len(v),"relation_edges_rating_ge4":len(iu),"active_graph_users":active,
            "num_users_heldout":len(np.unique(ratings[:,0]))//10,
            "constructed_templates":len(pairs),"distinct_actor_seed_anchor":list(map(lambda i:len({p[i] for p in pairs}),[0,1,2])),
            "graph":"rating >=4. Users from a seed-6281 PCG64 permutation, first 10% excluded entirely from both posting directions. Query actors selected in a seed-33017 shuffle of held-out user IDs; use their two most recent distinct >=4 ratings; ties by descending movie ID. Older one seed, newer one cosine anchor, both excluded from output. This is a constructed task on real ratings, not recorded recommendation requests.",
            "vectors":{"model":MODEL,"revision":REVISION,"weights_sha256":sha,"input":"title (including year) plus genres, masked mean pool and L2 normalization; same 384D cosine for A, B, bitmap and C; ties by lower original movie ID"},
            "methods":{"A":"Exact vector ranking, degree bound, test co-likers by scanning the smaller posting and testing membership in the other's prebuilt bitmap; early accept or impossible remainder stop.",
                       "B":"Enumerate all seed likers then every liked-movie posting they own; increment per-movie overlap counts, rank only eligible movies. If degree(seed)<m, answer empty using metadata.",
                       "C":"A until a region's accumulated point visits reach degree(seed)*(1+global mean liked entries per active user in region), then enumerate that region's postings of all seed users and answer further predicates there from local counts. 32 regions via title+genre KMeans seed 731, n_init=3. No per-seed co-like table; no oracle plans. User-to-region offsets preindexed.",
                       "bitmap":"Strong prebuilt bitmap control. Per candidate, scan nonempty 64-bit word indices in the sparser movie, AND corresponding words plus popcount; early success/impossible stop. This is a different unit of work."},
            "ledger":"One edge visit = one logical high-rating adjacency entry enumerated, including seed-to-user reads whenever enumerated. A point step visits one entry and performs one bitmap membership test. B/C expansion visits one entry and increments one overlap counter. C bucket lookups, full bitmap word intersections, and vector dot products reported separately; no cache, byte, runtime or equal per-operation latency claim. All indexes prebuilt. Harness shares exact cosine scores/oracle for verification; vector_scores_possible is physical-plan demand: globally eligible by cheap degree for A/C/bitmap, two-hop eligible for B. B predicate setup uses dense count scratch; zeroing/allocations, ranking, and degree-array access not in edge counts.",
            "small_index_bytes":{"point_prebuilt_dense_bitmap":bitmap.nbytes,"bitmap_nonempty_word_ids":words.nbytes,
                                 "regionized_user_postings_ids":ri.nbytes,"regionized_user_offsets":rp.nbytes},
            "validation":{"queries_thresholds":len(trials),"four_ordered_top10_or_shorter_checks":checked,
                          "all_overlap_count_vectors_match_independent_scipy_sparse_product":True,
                          "result_hash_zero_based_catalog_rows":out_hash.hexdigest()},
            "matched_threshold_crossover":{
                "full_top10_both_m2_and_m128":sum(r[2]["n_out"]==r[128]["n_out"]==10 for r in by_query.values()),
                "A_fewer_m2_B_fewer_m128":len(switches), "first_in_sample_order":switches[0]},
            "by_threshold":summarize(trials)}
    args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
