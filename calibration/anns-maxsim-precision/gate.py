"""Corpus-wide SciFact MaxSim certification with adaptive or static whole-document precision."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CACHE = ROOT/'build/anns-maxsim-precision-gate'
sys.path.insert(0, str(ROOT/'calibration/anns-maxsim-discovery'))
from scifact_oracle import REVISION, REPO, SEED, load_data

K = 10
EPS = 5e-5


def tables(data, qids, bitwidths=(4,8)):
    x = data['documents']
    lengths = data['doclens']
    offsets = np.r_[0, lengths.cumsum()]
    m = np.zeros(x.shape[1],np.float32)
    for rows in np.array_split(x,64):
        m = np.maximum(m,np.abs(rows).max(axis=0).astype(np.float32))
    assert np.all(m>0)
    query = np.stack([data['queries'][i] for i in qids])
    assert np.all(data['query_lens'][qids] == 32)
    nq = np.linalg.norm(query.astype(np.float64),axis=2)
    assert nq.max()<1.001
    table = np.empty((len(bitwidths),3,len(qids),len(lengths)),dtype=np.float64)
    for group in np.array_split(np.arange(len(lengths)),60):
        rows = x[offsets[group[0]]:offsets[group[-1]+1]].astype(np.float32)
        assert np.linalg.norm(rows.astype(np.float64),axis=1).max()<1.01
        # Maximum endpoint clips to 255.  The high four bits of the byte form the coarse code.
        code = np.clip(np.floor((rows.astype(np.float64)/m+1)*128),0,255).astype(np.uint8)
        starts = offsets[group]-offsets[group[0]]
        for lev,bits in enumerate(bitwidths):
            c = code >> (8-bits)
            reconstructed = (((c.astype(np.float32)+.5)*np.float32(2**(1-bits)))-1)*m
            assert np.linalg.norm(reconstructed.astype(np.float64),axis=1).max()<1.5
            residual = np.nextafter(np.linalg.norm(rows.astype(np.float64)-reconstructed,axis=1)
                                    .astype(np.float32), np.float32(np.inf))
            # Tables emulate the tier reveals. Only one tier is visible until its action is charged.
            for j in range(0,len(qids),4):
                q = query[j:j+4]
                dot = (q.reshape(-1,96) @ reconstructed.T).reshape(len(q),32,-1)
                error = nq[j:j+4,:,None] * residual + EPS
                for i,arr in enumerate((dot,dot-error,dot+error)):
                    table[lev,i,j:j+len(q),group[0]:group[-1]+1] = np.maximum.reduceat(arr,starts,axis=2).sum(axis=1,dtype=np.float64)
    return table,hashlib.sha256(m.astype('<f4').tobytes()).hexdigest()


def test(t, exact, lens, first_bits=4):
    base_bytes=12*first_bits+4
    increment_bytes=12*(8-first_bits)+4
    pred, lo, hi = t[0]
    pred8, lo8, hi8 = t[1]
    lo8 = np.maximum(lo,lo8)
    hi8 = np.minimum(hi,hi8)
    assert np.all(lo <= exact) and np.all(exact <= hi)
    assert np.all(lo8 <= exact) and np.all(exact <= hi8)
    ids = np.arange(len(lens))
    def order(x):
        return np.lexsort((ids,-x))
    rank = order(exact)
    gold = rank[:K]
    tau = exact[gold[-1]]
    assert exact[rank[K]]<tau
    def measure(extra8, raw, base=base_bytes):
        n8 = int(lens[extra8].sum())
        nr = int(lens[raw].sum())
        return dict(exact_docs=len(raw),extra8_docs=len(extra8),extra8_tokens=n8,raw_tokens=nr,
                    bytes=int(lens.sum())*base + n8*increment_bytes + nr*192,
                    bytes_if_reread_base_codes=int(lens.sum())*base + n8*(increment_bytes+12*first_bits) + nr*192,
                    token_pair_dots=32*int(lens.sum()+n8+nr))
    def final(raw):
        raw=np.asarray(raw,dtype=int)
        got = raw[np.lexsort((raw,-exact[raw]))[:K]]
        assert np.array_equal(got,gold)
    def finish(upper,selected,eligible):
        selected = set(map(int,selected))
        checked = list(selected)
        current = float('-inf') if len(checked)<K else np.partition(exact[checked],-K)[-K]
        for d in order(upper):
            if upper[d]<current:
                break
            if eligible[d] and d not in selected:
                checked.append(int(d))
                current = np.partition(exact[checked],-K)[-K] if len(checked)>=K else -np.inf
        final(checked)
        return np.array(checked,dtype=int)
    all_docs = np.ones(len(lens),dtype=bool)
    empty = np.array([],dtype=int)
    methods = {}
    for bits,base,p,u in ((first_bits,base_bytes,pred,hi),(8,100,pred8,t[1,2])):
        seed = order(p)[:K]
        raw = finish(u,seed,all_docs)
        methods[f'all_{bits}_direct'] = measure(empty,raw,base)
    methods['all_raw'] = dict(exact_docs=len(lens),extra8_docs=0,extra8_tokens=0,
        raw_tokens=int(lens.sum()),bytes=192*int(lens.sum()),bytes_if_reread_base_codes=192*int(lens.sum()),token_pair_dots=32*int(lens.sum()))
    for size in (10,16,32,64):
        # Give every static plan a trial-specific true threshold after its initial fixed-size pilot.
        seed = order(pred)[:size]
        cutoff = max(np.partition(exact[seed],-K)[-K],np.partition(lo,-K)[-K])
        eligible = hi>=cutoff
        need8 = eligible.copy()
        need8[seed] = False
        new = np.flatnonzero(need8)
        revealed_upper = np.full(len(lens),-np.inf)
        revealed_upper[new] = hi8[new]
        raw = finish(revealed_upper,seed,eligible)
        methods[f'fixed_pilot{size}_{first_bits}_8_raw'] = measure(new,raw)
    def interleave(use_est):
        seed = order(pred)[:K].tolist()
        tier = np.zeros(len(lens),np.int8)
        tier[seed] = 2
        u = hi.copy()
        u[seed] = -np.inf
        selected = list(seed)
        refined = []
        cutoff = np.partition(exact[seed],-K)[-K]
        while True:
            d = np.argmax(u)
            if u[d]<cutoff:
                break
            if tier[d]==1 or (use_est and pred[d]>=cutoff):
                selected.append(d)
                tier[d]=2
                u[d]=-np.inf
                cutoff = np.partition(exact[selected],-K)[-K]
            else:
                refined.append(d)
                tier[d]=1
                u[d]=hi8[d]
        final(selected)
        return measure(np.asarray(refined,dtype=int),np.asarray(selected,dtype=int))
    methods['online_must_8'] = interleave(False)
    methods['online_8_or_raw'] = interleave(True)
    # Necessary actions in this particular certificate model. An unseen 4-bit upper bound above
    # the real kth cannot be discarded. If its 8-bit bound also passes, full precision is needed.
    # Returning every winning score exactly is required. Threshold and gold only enter this diagnostic.
    ambiguous4 = (hi>=tau)
    ambiguous8 = ambiguous4 & (hi8>=tau)
    must_raw = ambiguous8.copy()
    must_raw[gold]=True
    oracle = measure(np.flatnonzero(ambiguous4 & ~must_raw),np.flatnonzero(must_raw))
    assert all(v['bytes']>=oracle['bytes'] for k,v in methods.items() if k.startswith(('online','fixed')) or k==f'all_{first_bits}_direct')
    return dict(observed_candidate_ceiling_4=int(ambiguous4.sum()),observed_candidate_ceiling_8=int(ambiguous8.sum()),
                top10=gold.tolist(),best_possible_whole_doc_tier_bytes=oracle, methods=methods)


def exact_scores(cache, data, qid):
    prior = cache/f'query-{qid:03d}.npz'
    if prior.exists():
        with np.load(prior) as z:
            return z['docmax'].sum(axis=0,dtype=np.float64)
    lens = data['doclens']
    offsets = np.r_[0,lens.cumsum()]
    q = data['queries'][qid]
    scores = np.empty(len(lens))
    for docs in np.array_split(np.arange(len(lens)),64):
        first = offsets[docs[0]]
        rows = data['documents'][first:offsets[docs[-1]+1]].astype(np.float32)
        maxima = np.maximum.reduceat(q @ rows.T, offsets[docs]-first, axis=1)
        scores[docs] = maxima.sum(axis=0,dtype=np.float64)
    return scores


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--n',type=int,default=24)
    a=ap.parse_args()
    src=ROOT/'build/anns-maxsim-discovery'
    data,gt,hashes=load_data(src)
    qids=np.random.default_rng(SEED).choice(300,size=32,replace=False)[:a.n]
    assert 1 <= a.n <= 32
    CACHE.mkdir(parents=True,exist_ok=True)
    table_path=CACHE/f'tables-{a.n}.npz'
    if not table_path.exists():
        tab,scale_sha=tables(data,qids)
        np.savez_compressed(table_path,table=tab,qids=qids,scale_sha=scale_sha)
    with np.load(table_path) as z:
        assert np.array_equal(qids,z['qids'])
        tab=z['table']
        scale_sha=str(z['scale_sha'].item())
    results=[]
    lens=data['doclens']
    offsets=np.r_[0,lens.cumsum()]
    for i,qid in enumerate(qids):
        exact = exact_scores(src,data,qid)
        t=test(tab[:,:,i],exact,lens)
        ref=gt[(gt[:,0]==qid) & (gt[:,2]<=10)]
        assert t['top10']==ref[:,1].astype(int).tolist()
        q=data['queries'][qid]
        for d,score in zip(t['top10'],ref[:,3]):
            raw = (q@data['documents'][offsets[d]:offsets[d+1]].astype(np.float32).T).max(axis=1).sum(dtype=np.float64)
            assert abs(raw-exact[d])<3e-5 and abs(raw-score)<3e-5
        results.append(dict(qid=int(qid),**t))
    means={name:{k:float(np.mean([r['methods'][name][k] for r in results])) for k in next(iter(results[0]['methods'].values()))} for name in results[0]['methods']}
    bounds={k:float(np.mean([r['best_possible_whole_doc_tier_bytes'][k] for r in results])) for k in next(iter(results[0]['methods'].values()))}
    out=dict(source=f'{REPO}/tree/{REVISION}',hashes=hashes,seed=SEED,queries=len(results),corpus_docs=len(lens),
        corpus_tokens=int(lens.sum()),dimensions=96,query_tokens=32,input_precision='stored FP16, q and reference dots FP32',
        quantizer='Per-dimension maximum abs on reported database, saturating floor 8bit; high 4 bits coarse; midpoint reconstruction. fp32 residual norm rounded outward per token per tier. Bound for each token is dot plus or minus qnorm times residual plus 5e-5 guard, doc-wise sum of component extrema.',
        assumptions='Full-corpus 4-bit+norm scan charged each query. Extra bitplane and norm read per selected doc, raw fp16 separately. Primary unique slow-store bytes require retaining/reusing previous coarse codes (or partial scores) until refinement; bytes_if_reread_base_codes includes rereading high bitplanes to reconstruct after discard. Fast-tier loads and writes are unpriced. Table-of-reveals precomputed; online never sees tiers not purchased. Full-scan 8-bit direct baseline does not pay for the 4-bit norm. One whole document per action; exact scores required for every returned document. Logical payload and dot counts only; metadata, CPU decode, pages, device time and batch execution not measured.',
        unpriced_corpus_scale_bytes=96*4,scale_sha256=scale_sha,table_sha256=hashlib.sha256(table_path.read_bytes()).hexdigest(),
        corpus_4bit_ambiguous_docs_mean=float(np.mean([r['observed_candidate_ceiling_4'] for r in results])),
        corpus_8bit_ambiguous_docs_mean=float(np.mean([r['observed_candidate_ceiling_8'] for r in results])),
        lower_bound_whole_doc_model=bounds,mean=means,rows=results)
    (OUT/'result.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k in ('corpus_4bit_ambiguous_docs_mean','corpus_8bit_ambiguous_docs_mean','lower_bound_whole_doc_model','mean')},indent=2))

if __name__=='__main__':
    main()
