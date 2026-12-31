"""Use paid centroid MaxSim seeds before bounded-memory exact 7/8-bit corpus scans."""
import hashlib
import json

import numpy as np

from gate import CACHE, K, OUT, ROOT, exact_scores, load_data


WIDTHS = (16, 32, 64)
TILE = 64
BOOT_SEED = 701934


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def make_directory(cell_ids, centers, lengths):
    owners = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    pairs = np.unique(owners * len(centers) + cell_ids)
    occupied = (pairs % len(centers)).astype(np.uint8)
    starts = np.r_[0, np.bincount(pairs // len(centers), minlength=len(lengths)).cumsum()].astype('<u4')
    assert centers.shape == (256, 96) and centers.dtype == np.float32
    assert np.all(np.diff(starts) > 0) and starts[-1] == len(occupied)
    return occupied, starts


def seed_order(q, centers, occupied, starts):
    # Same centroid-only MaxSim definition as shortlist() in split_page_probe.py.
    lookup = q @ centers.T
    components = np.maximum.reduceat(lookup[:, occupied], starts[:-1], axis=1)
    proxy = components.sum(axis=0, dtype=np.float64)
    return np.lexsort((np.arange(len(proxy)), -proxy))


def scan(lengths, upper7, upper8, score, seed, bits, generator):
    """Causal threshold; raw scores are exposed only when that document is charged."""
    seed = np.asarray(seed, dtype=int)
    already_seeded = np.zeros(len(lengths), dtype=bool)
    already_seeded[seed] = True
    top = []
    raw_docs = []
    n7to8 = 0
    base_tokens = 0
    max_buffer = 0

    def reveal(doc):
        doc = int(doc)
        raw_docs.append(doc)
        top.append((float(score[doc]), doc))
        top.sort(key=lambda pair: (-pair[0], pair[1]))
        del top[K:]

    def kth():
        return top[-1][0] if len(top) == K else -np.inf

    for doc in seed:
        reveal(doc)
    initial_kth = kth()
    thresholds = []
    for first in range(0, len(lengths), TILE):
        ids = np.arange(first, min(first + TILE, len(lengths)))
        ids = ids[~already_seeded[ids]]
        n = int(lengths[ids].sum())
        base_tokens += n
        cutoff = kth()
        if bits == 7:
            max_buffer = max(max_buffer, n * 84)
            ids = ids[upper7[ids] >= cutoff]
            n7to8 += int(lengths[ids].sum())
            bounds = np.minimum(upper7[ids], upper8[ids])
        else:
            bounds = upper8[ids]
        priority = np.lexsort((ids, -bounds))
        for j in priority:
            if bounds[j] < kth():
                break
            reveal(ids[j])
        if first // TILE in (0, 3, 15, 31, 63):
            thresholds.append(kth())
    assert len(raw_docs) == len(set(raw_docs))
    raw_tokens = int(lengths[raw_docs].sum())
    seed_tokens = int(lengths[seed].sum())
    assert base_tokens + seed_tokens == int(lengths.sum())
    base_bytes = 12 * bits + 4
    byte_total = base_tokens * base_bytes + n7to8 * 16 + raw_tokens * 192 + generator['bytes']
    return dict(
        top10=[d for _, d in top], initial_kth=None if not len(seed) else initial_kth,
        threshold_after_tiles_1_4_16_32_64=thresholds, final_kth=kth(), seed_docs=len(seed),
        seed_fp16_bytes=seed_tokens*192, seed_dots=32*seed_tokens,
        raw_docs=len(raw_docs), more_raw_docs=len(raw_docs)-len(seed),
        base_tokens=base_tokens, refined8_tokens=n7to8, raw_tokens=raw_tokens,
        generator_bytes=generator['bytes'], generator_dots=generator['dots'],
        all_slow_bytes=byte_total, all_bytes_if_seed_base_codes_cannot_be_skipped=byte_total+seed_tokens*base_bytes,
        pair_dots=32*(base_tokens+n7to8+raw_tokens)+generator['dots'],
        peak_7bit_high_code_buffer_bytes=max_buffer)


def sorted_global8(lengths, upper8, proxy8, exact, seed, generator):
    # Strong full-corpus control: scanning 8 bits in archive order need only retain one
    # upper and one proxy scalar per doc; no high bitplanes are reread by its raw verification.
    seed = list(map(int, seed))
    base = np.ones(len(exact), dtype=bool)
    base[seed] = False
    checked = seed.copy()
    if not checked:
        checked = np.lexsort((np.arange(len(exact)), -proxy8))[:K].tolist()
    reveal = np.ones(len(exact), dtype=bool)
    reveal[checked] = False

    def kth():
        return np.partition(exact[checked], -K)[-K]

    cutoff = kth()
    remaining = np.flatnonzero(reveal)
    for d in remaining[np.lexsort((remaining, -upper8[remaining]))]:
        if upper8[d] < cutoff:
            break
        if reveal[d]:
            checked.append(int(d))
            cutoff = kth()
    ids = np.asarray(checked)
    raw = int(lengths[ids].sum())
    n = int(lengths[base].sum())
    return dict(top10=ids[np.lexsort((ids, -exact[ids]))[:K]].tolist(),
                raw_docs=len(ids), all_slow_bytes=n*100+raw*192+generator['bytes'],
                all_bytes_if_seed_base_codes_cannot_be_skipped=int(lengths.sum())*100+raw*192+generator['bytes'],
                pair_dots=32*(n+raw)+generator['dots'])


def paired(rows, names, resamples):
    columns = {}
    for metric in ('all_slow_bytes', 'pair_dots', 'all_bytes_if_seed_base_codes_cannot_be_skipped'):
        a, b = [np.asarray([r['arms'][n][metric] for r in rows]) for n in names]
        smaller = b - a
        columns[metric] = dict(mean_A_minus_B=float(-smaller.mean()),
            relative_A_minus_B=float(a.sum()/b.sum()-1),
            mean_A_minus_B_CI95=np.quantile(-smaller[resamples].mean(axis=1), [.025,.975]).tolist(),
            queries_A_cost_lower_equal_higher=[int((smaller>0).sum()),int((smaller==0).sum()),int((smaller<0).sum())])
    columns['A'], columns['B'] = names
    return columns


def main():
    frozen = json.loads((OUT/'result.json').read_text())
    previous = json.loads((OUT/'stream.json').read_text())
    cache = ROOT/'build/anns-maxsim-discovery'
    data, official, file_hashes = load_data(cache)
    assert frozen['hashes'] == file_hashes
    ids = np.array([r['qid'] for r in frozen['rows']])
    with np.load(CACHE/'middle-tiers.npz') as middle, np.load(CACHE/'tables-24.npz') as base:
        assert np.array_equal(ids, middle['qids']) and np.array_equal(ids, base['qids'])
        upper7 = middle['table'][2,2]
        proxy8, _, upper8 = base['table'][1]
    ix = cache/'ivf-256-spherical-v1.npz'
    if not ix.exists():
        from ivf_bounds import make_index
        make_index(data['documents'], ix)
    index_hash = hashlib.sha256(ix.read_bytes()).hexdigest()
    assert index_hash == '615dc2a13f6a424283be28c4db4fa7bdd101b9f64cccd8ae7c120a96e77d2fe3'
    lengths = data['doclens']
    document_offsets = np.r_[0, lengths.cumsum()]
    with np.load(ix) as index:
        centers = index['centers']
        occupied, starts = make_directory(index['ids'], centers, lengths)
    directory = dict(bytes=int(centers.nbytes+occupied.nbytes+starts.nbytes), dots=32*len(centers))
    free = dict(bytes=0, dots=0)
    rows = []
    for i, qid in enumerate(ids):
        q = data['queries'][qid]
        exact = exact_scores(cache, data, qid)
        gold = np.array(frozen['rows'][i]['top10'])
        official_top = official[(official[:,0]==qid)&(official[:,2]<=10)]
        assert np.array_equal(gold,official_top[:,1].astype(int))
        rank = seed_order(q, centers, occupied, starts)
        for d in np.union1d(rank[:max(WIDTHS)],gold):
            x = data['documents'][document_offsets[d]:document_offsets[d+1]].astype(np.float32)
            raw = (q@x.T).max(axis=1).sum(dtype=np.float64)
            assert abs(raw-exact[d])<3e-5
        row = dict(qid=int(qid), centroid_top64=rank[:64].tolist(),
                   seed_true_top10_hits={str(j):int(np.isin(rank[:j],gold).sum()) for j in WIDTHS}, arms={})
        for method, seed, charge in (
            ('none',[],free), *((f'centroid{w}',rank[:w],directory) for w in WIDTHS),
            ('oracle10',gold,free)):
            for width in [7,8]:
                row['arms'][f'{method}/tile{width}'] = scan(lengths,upper7[i],upper8[i],exact,seed,width,charge)
            row['arms'][f'{method}/global8'] = sorted_global8(lengths,upper8[i],proxy8[i],exact,seed,charge)
        for result in row['arms'].values():
            assert result['top10']==gold.tolist()
        ordinary7 = row['arms']['none/tile7']
        assert ordinary7['all_slow_bytes']==previous['rows'][i]['policy']['archive/64']['slow_bytes']
        assert ordinary7['pair_dots']==previous['rows'][i]['policy']['archive/64']['pair_dots']
        ordinary8 = row['arms']['none/global8']
        assert ordinary8['all_slow_bytes']==frozen['rows'][i]['methods']['all_8_direct']['bytes']
        assert ordinary8['pair_dots']==frozen['rows'][i]['methods']['all_8_direct']['token_pair_dots']
        rows.append(row)
    means = {}
    for n, example in rows[0]['arms'].items():
        means[n] = {k:float(np.mean([r['arms'][n][k] for r in rows])) for k in example
                    if isinstance(example[k],(int,float))}
    seed_hits = {w:float(np.mean([r['seed_true_top10_hits'][str(w)] for r in rows])) for w in WIDTHS}
    rs = np.random.default_rng(BOOT_SEED).integers(len(rows), size=(10000,len(rows)))
    comparisons = []
    for w in WIDTHS:
        a = f'centroid{w}/tile7'
        for b in ['none/tile7','none/tile8','none/global8',f'centroid{w}/tile8',f'centroid{w}/global8']:
            comparisons.append(paired(rows,[a,b],rs))
    interactions = {}
    for w in WIDTHS:
        diff = np.array([(r['arms']['none/tile7']['all_slow_bytes']-r['arms'][f'centroid{w}/tile7']['all_slow_bytes'])
                         -(r['arms']['none/tile8']['all_slow_bytes']-r['arms'][f'centroid{w}/tile8']['all_slow_bytes'])
                         for r in rows])
        interactions[w] = dict(mean_extra_saving_from_seeds_7_vs_8_bytes=float(diff.mean()),
            paired_95=np.quantile(diff[rs].mean(axis=1),[.025,.975]).tolist())
    report = dict(queries=len(ids), source=frozen['source'],source_hashes=file_hashes,index_sha256=index_hash,
        centroid_query_cost=dict(centers_shape=list(centers.shape),centers_fp32_bytes=int(centers.nbytes),
            doc_cell_csr_offsets_uint32_bytes=int(starts.nbytes),occupied_cell_ids_uint8_bytes=int(occupied.nbytes),
            occupied_count=len(occupied),offsets_sha256=digest(starts),occupied_sha256=digest(occupied),
            per_query_unique_slow_bytes=directory['bytes'],lookup_bytes=32*len(centers)*4,
            centroid_96d_dots=directory['dots'],lookup_accesses=32*len(occupied),
            logical_lookup_value_bytes_at_4B=4*32*len(occupied),
            max_comparisons=32*(len(occupied)-len(lengths)), additions_to_sum_components=31*len(lengths),
            proxy_document_scores_to_rank=len(lengths)),
        excluded_common_query_cost=dict(query_fp32_bytes=int(data['queries'][0].nbytes),
            document_token_offset_directory_bytes=(len(lengths)+1)*4, scalar_quantizer_fp32_scale_bytes=96*4),
        accounting='All paid arms read the full compact occupied-cell CSR and all 256 centroids at cold logical size for every query. The 32KiB similarity table is query-local and reusable; all logical table accesses, maxima and sums are separately shown. Top-64 sorting uses one key per document. Index build cost, CPU lookup/selection, raw device pages, random seed fetch startup, cache-internal traffic and wall time excluded. Seed raw token payload/32 dots per row paid once. Primary cost skips code reads for already exactly verified seed docs; a second ledger charges full sequential reads of their base codes. Dataset layout for the latter does not require seeks to avoid the seeds. Corpus tiles always retain original 64-ID boundaries. 7bit upper then min(7bit,8bit) upper; 8bit uses only its own upper. For seeded global8 the upper-sorted pass first handles charged raw centroid seeds, skips them on the base pass and adjudicates remaining docs just from stored upper scores; no uncharged precision is needed. Oracle knows seed IDs free, paying for every raw seed row. Exact scores act as per-document reveal lookup only after a policy charges that raw doc.',
        average_seed_hits=seed_hits, mean=means, comparisons=comparisons, interactions=interactions,
        note='Same 24 exploratory queries, fixed predetermined seed widths 16/32/64. Paired bootstrap quantifies sample variation only. A full-grid winner selected on these 24 has no independent holdout.', rows=rows)
    (OUT/'seeded-stream.json').write_text(json.dumps(report,indent=2)+'\n')
    print('generator',directory,'hits',seed_hits)
    for n,v in means.items():
        print(n,round(v['all_slow_bytes']/1e6,4),round(v['pair_dots']/1e6,4),round(v['raw_docs'],2))
    print('interactions',interactions)

if __name__=='__main__':
    main()
