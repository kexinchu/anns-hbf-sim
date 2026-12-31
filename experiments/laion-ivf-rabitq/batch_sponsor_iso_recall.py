"""Frozen exploratory operating-curve comparison for the ready-B32 benchmark."""
import hashlib
import numpy as np

from batch_shared_probes import BATCH, BOOTSTRAP_SEED

MULTIPLIERS = (0.92, 1.0, 1.10, 1.20)
TARGET = 0.943
POLICIES = ('independent','single_sponsor')
ORDER_SEED = 948220


def at_target(recalls, times):
    for i in range(len(recalls)-1):
        lo, hi = recalls[i:i+2]
        if lo <= TARGET <= hi:
            weight = 0 if hi == lo else (TARGET-lo)/(hi-lo)
            return dict(bracket_multipliers=MULTIPLIERS[i:i+2], upper_weight=float(weight),
                        interpolated_multiplier=float((1-weight)*MULTIPLIERS[i]+weight*MULTIPLIERS[i+1]),
                        ms=float((1-weight)*times[i]+weight*times[i+1]))
    return None


def run_curve(search, queries, truth, train, repeats):
    names = [(policy, multiplier) for policy in POLICIES for multiplier in MULTIPLIERS]
    for policy, multiplier in names:
        search(np.ascontiguousarray(train[:BATCH]), policy, multiplier=multiplier)
    rng = np.random.default_rng(ORDER_SEED)
    records = []
    for b in range(len(queries)//BATCH):
        rows = slice(b*BATCH,(b+1)*BATCH)
        batch = [dict(policy=p,multiplier=m,ms=[]) for p,m in names]
        ids = {}
        for rep in range(repeats):
            for i in rng.permutation(len(names)):
                policy, multiplier = names[i]
                got, times = search(queries[rows], policy, multiplier=multiplier)
                batch[i]['ms'].append(times['total'])
                if rep == 0:
                    ids[i] = got
                    batch[i]['hits'] = int((got[:,:,None]==truth[rows,None,:]).any(2).sum())
                    batch[i]['id_sha256'] = hashlib.sha256(got.tobytes()).hexdigest()
                else:
                    np.testing.assert_array_equal(ids[i],got)
        records.append(batch)
    # Full independent lexsort over the actual device scores for every point
    # and batch; budget and mask checks also occur after all timed repeats.
    for b,batch in enumerate(records):
        rows = slice(b*BATCH,(b+1)*BATCH)
        for r in batch:
            audit = {}
            got,_ = search(queries[rows],r['policy'],multiplier=r['multiplier'],validate=True,audit=audit)
            assert hashlib.sha256(got.tobytes()).hexdigest()==r['id_sha256']
            r['audit']=audit
    # Tensor axes are policy, multiplier, batch. Resampling a batch selects
    # the same query labels and timings at all eight operating points.
    recall=np.array([[r['hits']/(BATCH*10) for r in row] for row in records]).T.reshape(2,4,-1)
    times=np.array([[np.median(r['ms']) for r in row] for row in records]).T.reshape(2,4,-1)
    def curves(quality, latency):
        return {p:at_target(quality[i],latency[i]) for i,p in enumerate(POLICIES)}
    quality, latency = recall.mean(2), times.mean(2)
    assert np.all(np.diff(quality,axis=1)>=0)
    estimates = curves(quality,latency)
    summary = dict(target=TARGET, multipliers=MULTIPLIERS, points={
        p:[dict(multiplier=m, recall=float(quality[i,j]), ms=float(latency[i,j])) for j,m in enumerate(MULTIPLIERS)]
        for i,p in enumerate(POLICIES)}, at_target=estimates)
    if all(estimates.values()):
        pair = [estimates[p]['ms'] for p in POLICIES]
        samples=np.random.default_rng(BOOTSTRAP_SEED).integers(len(records),size=(4000,len(records)))
        deltas, ratios = [], []
        for draw in samples:
            fitted=curves(recall[:,:,draw].mean(2),times[:,:,draw].mean(2))
            if all(fitted.values()):
                a,b = [fitted[p]['ms'] for p in POLICIES]
                deltas.append(b-a)
                ratios.append(b/a)
        summary.update(delta_ms=pair[1]-pair[0], ratio=pair[1]/pair[0],
                       bootstrap_draws=len(samples), bracketed_paired_draws=len(deltas),
                       paired_delta_ms_95_conditional=np.quantile(deltas,(.025,.975)).tolist() if deltas else None,
                       paired_ratio_95_conditional=np.quantile(ratios,(.025,.975)).tolist() if ratios else None)
    return dict(experiment='host-ready B32 to returned host top10; matched mean-recall curve interpolation',
                target_frozen_before_sweep=TARGET, repeats=repeats, batches=len(records), batch_size=BATCH,
                order_seed=ORDER_SEED, bootstrap_seed=BOOTSTRAP_SEED, curve=summary, records=records,
                notes=['All eight query plans, from centroid routing onward, are recomputed online inside the host wall clock. '
                       'Policies and budget levels are interleaved in random order on each repeat within each B32.',
                       'The index and calibrated gains are preloaded. All actual sorted host IDs match a full CPU lexsort '
                       'of CUDA scores for each batch/policy/multiplier. All plans meet their per-batch budget and match '
                       'the original bisection masks. Budget is the fixed ten-list plan bill times the multiplier.',
                       'Local linear interpolation connects neighboring empirical points on these same exploratory queries. '
                       'This is an aggregate equal-mean-recall estimate; individual queries have no recall guarantee. '
                       'No arrival process, queueing, batch formation or service latency percentiles measured.',
                       'The paired block bootstrap recomputes both interpolations on each resample, retains only samples '
                       'where both curves bracket the target, and reports the qualifying count.'])
