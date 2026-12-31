"""Summarize native streaming fixtures, short-cutoff nondeterminism, and a matched subcohort."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

WORK=Path('build/stream30')
P=WORK/'prefix'
REF=Path('build/laion-ivf/strict256')
Q=Path('build/laion-ivf/graph-v1/query.npy')

def hash_bytes(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def main():
    q=np.load(Q)[:1024]
    short=np.load(REF/'30m.p480.k512.short.npy')[256:]
    with np.load(REF/'30m.p480.k512.final.npz') as f:final=f['ids'][256:];dist=f['scores'][256:]
    top10=np.load(REF/'30m.strict.answers.npy')
    exact_truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:]
    x,y=471,952
    assert np.array_equal(q[x],q[y])
    repeat=dict(query_rows_zero_based=[x,y],sha256_by_query=[hash_bytes(q[i]) for i in (x,y)],dtype=str(q.dtype),
                distinct_refined_final_scores=[len(np.unique(dist[i])) for i in (x,y)],
                unique_scores=[list(map(float,np.unique(dist[i]))) for i in (x,y)],
                archive_top512_intersection=len(np.intersect1d(short[x],short[y])),
                archive_top256_intersection=len(np.intersect1d(final[x],final[y])),
                archive_top10_intersection=len(np.intersect1d(top10[x],top10[y])),
                archive_final256_ids_sha256=[hash_bytes(final[i]) for i in (x,y)],
                archive_top10=top10[[x,y]].tolist())
    stats=[]
    common=np.ones(1024,bool)
    compare=lambda a,b:(np.sort(a,axis=1)==np.sort(b,axis=1)).all(axis=1)
    for b in (1,2,4,8):
        route=None
        for c in (480,240,120,60):
            with np.load(P/f'resident/b{b}.c{c}.npz') as f:
                ids=f['prefix_ids'][:,-1].reshape(-1,512)
                same=compare(ids,short)
                routes=f['routes'].reshape(-1,480)
                if route is None:route=routes.copy()
                assert np.array_equal(np.sort(route,axis=1),np.sort(routes,axis=1))
                assert np.all(np.diff(np.sort(routes,axis=1),axis=1)>0)
                assert (f['gpu_ms']>0).all() and f['peak_gib']<=7.
                record=dict(batch=b,lists_per_block=c,revelations=480//c,queries=1024,
                    mean_scan_stage_ms=f['gpu_ms'].mean(0).tolist(),mean_scan_ms=float(f['gpu_ms'].sum(1).mean()),
                    peak_gib=float(f['peak_gib']),frozen_short_set_reproduced=int(same.sum()),
                    observed_short_set_mismatch=np.flatnonzero(~same).tolist(),routes_sha256=hash_bytes(routes),
                    route_sets_equal_monolithic=True, route_orders_differing_from_monolithic=int((route!=routes).any(axis=1).sum()))
            if b==4:
                computed=np.load(WORK/f'workload/b{b}.c{c}.computed.final.npy')
                same_final=compare(computed,final)
                common&=same&same_final
                record['frozen_final256_set_reproduced']=int(same_final.sum())
                record['observed_final256_set_mismatch']=np.flatnonzero(~same_final).tolist()
            stats.append(record)
    # Preserve complete recorded microbatches and their GPU timing.
    batch_ids=np.flatnonzero(common.reshape(-1,4).all(axis=1))
    np.save(P/'verified_b4_batches.npy',batch_ids)
    scope=(batch_ids[:,None]*4+np.arange(4)).ravel()
    with (P/'ties.b4.json').open() as fd:tie=json.load(fd)
    assert all(row['same'] for row in tie['audit'])
    changed_batches={row['q']//4*4 for row in tie['audit']}
    attempts=sum(sum(v!=512 for v in r['overlaps']) for r in tie['native'])
    evidence=dict(data_source='Measured resident-index splits; exact native exhaustive-score tie audit uses compact fixture.', 
              identical_query=repeat,per_trace=stats,all_bidirectional_set_differences_at_b4_cutoff=True,
              native_unchunked_calls_on_affected_batches=len(tie['native']),native_repeated_trials_per_batch=5,
              native_rechecks_without_exact_shortset=attempts,affected_b4_batches=sorted(changed_batches),
              checked_cohort=dict(requirement='Same Top-512 set and same independently refined Top-256 set as archive across all four B4 chunk sizes.',
                individual_matching_queries=int(common.sum()),complete_microbatches=len(batch_ids),queries_in_complete_batches=len(scope),
                archive_recall_on_subset=float((top10[scope,:,None]==exact_truth[scope,None,:]).any(1).mean()),ids_sha256=hash_bytes(batch_ids),
                excluded_batch_ids=np.flatnonzero(~common.reshape(-1,4).all(axis=1)).tolist()))
    stable=WORK/'workload/stable_b4.json'
    if stable.exists():
        evidence['stricter_ordered_top10_cohort']=json.loads(stable.read_text())
    (P/'evidence.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps(repeat,ensure_ascii=False),evidence['checked_cohort'])

if __name__=='__main__':main()
