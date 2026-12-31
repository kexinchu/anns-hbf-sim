"""Whole-corpus precision vs candidate-cover cost from five through seven bits."""
import json
import numpy as np
from gate import CACHE, OUT, ROOT, exact_scores, load_data, tables, test

base = json.loads((OUT/'result.json').read_text())
ids = np.array([r['qid'] for r in base['rows']])
cache = ROOT/'build/anns-maxsim-discovery'
data,reference,hashes = load_data(cache)
assert hashes==base['hashes']
path = CACHE/'middle-tiers.npz'
if not path.exists():
    table,scale = tables(data,ids,(5,6,7))
    np.savez_compressed(path,table=table,qids=ids,scale=scale)
with np.load(path) as z:
    assert np.array_equal(z['qids'],ids) and z['scale'].item()==base['scale_sha256']
    middle=z['table']
with np.load(CACHE/'tables-24.npz') as z:
    eight=z['table'][1]
tiers={}
for width in (5,6,7):
    rows = []
    for i,qid in enumerate(ids):
        true=exact_scores(cache,data,qid)
        ans=test(np.stack([middle[width-5,:,i],eight[:,i]]),true,data['doclens'],width)
        assert ans['top10']==base['rows'][i]['top10']
        assert ans['methods']['all_8_direct']==base['rows'][i]['methods']['all_8_direct']
        rows.append(dict(qid=int(qid),**ans))
    costs = {k:float(np.mean([r['methods'][k]['bytes'] for r in rows])) for k in rows[0]['methods']}
    optimum = float(np.mean([r['best_possible_whole_doc_tier_bytes']['bytes'] for r in rows]))
    survivor = float(np.mean([r['observed_candidate_ceiling_4'] for r in rows]))
    by_query=[min(r['methods'][k]['bytes'] for k in costs if k.startswith('fixed_')) for r in rows]
    against8=costs[f'fixed_pilot10_{width}_8_raw']-costs['all_8_direct']
    print(width, 'survivors',survivor,'MBs',{k:round(v/1e6,3) for k,v in costs.items()},
          'oracle',round(optimum/1e6,3),'per-query fixed oracle',round(float(np.mean(by_query))/1e6,3),flush=True)
    tiers[width]=dict(coarse_width_bits=width,mean_ambiguous_after_base_at_true_kth=survivor,
                      mean_logical_bytes=costs,minimum_mean_whole_doc_tier_bytes=optimum,rows=rows)
(OUT/'sweep.json').write_text(json.dumps(dict(note='Keys observed_candidate_ceiling_4 in each sweep raw row denote the initial width listed for the containing experiment. Width is chosen per run before seeing the query. Include 4 and 8 in result.json. Same corpus, certificate, online policies, training-free actions, and paid top10 FP16 requirement as gate.py.',tiers=tiers,hashes=hashes),indent=2)+'\n')
variants = {}
for bits,rows in [(4,base['rows'])] + [(b,tiers[b]['rows']) for b in tiers]:
    names=([f'all_{bits}_direct',f'fixed_pilot10_{bits}_8_raw',f'fixed_pilot16_{bits}_8_raw',
            f'fixed_pilot32_{bits}_8_raw',f'fixed_pilot64_{bits}_8_raw','online_must_8','online_8_or_raw'])
    for name in names:
        variants[str(bits)+'/'+name] = np.asarray([r['methods'][name]['bytes'] for r in rows])
variants['8/direct'] = np.asarray([r['methods']['all_8_direct']['bytes'] for r in base['rows']])
names = list(variants)
mat = np.array(list(variants.values()))
best = mat.mean(axis=1).argmin()
byquery = mat.argmin(axis=0)
bootstrap = np.random.default_rng(16395).integers(len(ids),size=(10000,len(ids)))
gap=(mat[best]-mat[byquery,np.arange(len(ids))])
summary = dict(fixed=names[best],mean_best_fixed_bytes=float(mat[best].mean()),
        mean_clairvoyant_per_query_bytes=float(np.min(mat,axis=0).mean()),
        mean_gap_bytes=float(gap.mean()),gap_query_bootstrap_95_bytes=np.quantile(gap[bootstrap].mean(axis=1),[.025,.975]).tolist(),
        best_counts_with_static_first_tie_break={name:int((byquery==j).sum()) for j,name in enumerate(names) if (byquery==j).any()},
        note='Query hindsight only. No feasible scheduler or latency estimate. Family chosen after observing 4-bit; reused 24 exploratory queries.')
print(summary,flush=True)
(OUT/'cross-width.json').write_text(json.dumps(summary,indent=2)+'\n')


def simulate(ascending, tile, ub, ub8, exact):
    lens=data['doclens']
    top=[]
    rows8=0
    rowsfull=0
    max_cache=0
    top_reads=0
    for start in range(0,len(lens),tile):
        chunk=ascending[start:start+tile]
        max_cache=max(max_cache,int(lens[chunk].sum())*84)
        tau=min((exact[d] for d in top), default=-np.inf) if len(top)==10 else -np.inf
        eligible=chunk[ub[chunk]>=tau]
        # Only currently resident 7-bit codes are consumed by these one-bit refinements.
        rows8+=int(lens[eligible].sum())
        priority=eligible[np.lexsort((eligible,-ub8[eligible]))]
        for d in priority:
            if ub8[d]<tau: break
            rowsfull+=int(lens[d]);top_reads+=1
            top.append(int(d))
            top.sort(key=lambda j:(-exact[j],j))
            del top[10:]
            if len(top)==10: tau=exact[top[-1]]
    assert top==np.lexsort((np.arange(len(exact)),-exact))[:10].tolist()
    return dict(top10=top,peak_highbit_tile_bytes=max_cache,refined8_tokens=rows8,
        raw_tokens=rowsfull,raw_docs=top_reads,slow_bytes=int(lens.sum())*88+rows8*16+rowsfull*192,
        pair_dots=32*(int(lens.sum())+rows8+rowsfull))

# A streaming control may discard each fixed tile after immediate refinement.
lens=data['doclens']
coarse=middle[2]
finer=eight
orders={'archive':np.arange(len(lens)),'shuffle48824':np.random.default_rng(48824).permutation(len(lens))}
rows=[]
for i,q in enumerate(ids):
    exact=exact_scores(cache,data,q)
    policy={}
    for name,order in orders.items():
        for tile in [1,16,64,256]:
            policy[f'{name}/{tile}']=simulate(order,tile,coarse[2,i],
                   np.minimum(coarse[2,i],finer[2,i]),exact)
            assert policy[f'{name}/{tile}']['top10']==tiers[7]['rows'][i]['top10']
    rows.append(dict(qid=int(q),policy=policy))
means={k:{j:float(np.mean([r['policy'][k][j] for r in rows])) for j in rows[0]['policy'][k] if j!='top10'} for k in rows[0]['policy']}
out=dict(design='Single physically sequential sweep per corpus order. Start without a true score or a shortlist. Cache only current tile coarse codes. At tile start use previous exact kth, refine passing 7-bit doc certificates to 8 bits immediately. Evaluate remaining by descending upper bound, stop as soon as the current tile is certified. Update exact kth and discard all tile high bits. 4-byte bounds and logical 96-D dots priced as in gate.py; excludes metadata, scheduling and media timing; checksum/true per-doc values used only for oracle of revealed rows and checks. Shuffle is sensitivity to the frozen corpus order; bytes/runs on physical media not measured.',means=means,rows=rows)
(OUT/'stream.json').write_text(json.dumps(out,indent=2)+'\n')
for k,v in means.items():
    print(k,round(v['slow_bytes']/1e6,3),round(v['pair_dots']/1e6,3),round(v['peak_highbit_tile_bytes']/2**20,3),round(v['raw_docs'],3))
