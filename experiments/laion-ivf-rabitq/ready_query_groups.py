"""Separate the effects of query grouping and optional cross-query list scoring."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from batch_joint_probes import CEILING, FIXED, PREFIX, choose, costs, fit_gains, predict_gains, route
from batch_shared_probes import BATCH, read_geometry


def groups(top, gains, sizes, rule):
    """Use only ready queries, their routed lists, and gains fitted on other queries."""
    n = len(top)
    if rule == 'fifo':
        return np.arange(n).reshape(-1, BATCH)
    active = np.ones(n, dtype=bool)
    short = top[:, :FIXED if rule == 'common' else PREFIX]
    fringe = np.zeros((n, len(sizes)))
    fringe[np.arange(n)[:, None], top[:, PREFIX:]] = gains[:, PREFIX:]
    batches = []
    while active.any():
        ids = []
        opened = np.zeros(len(sizes), dtype=bool)
        waiting_gain = np.zeros(len(sizes))
        while len(ids) < BATCH:
            if not ids:
                q = np.flatnonzero(active)[0]
            else:
                if rule == 'common':
                    # Increment in repeated top-10-probe rows avoided.
                    benefit = (sizes[short] * opened[short]).sum(axis=1)
                else:
                    # A new member benefits from already opened lists and introduces
                    # its own primary lists to the current members, counted once.
                    benefit = fringe[:, opened].sum(axis=1)
                    benefit += (waiting_gain[short] * ~opened[short]).sum(axis=1)
                q = np.argmax(np.where(active, benefit, -np.inf))
            active[q] = False
            ids.append(int(q))
            opened[short[q]] = True
            waiting_gain += fringe[q]
        batches.append(ids)
    assert np.array_equal(np.sort(np.ravel(batches)), np.arange(n))
    return np.array(batches)


def paired(values, other, draws):
    delta = np.asarray(values) - np.asarray(other)
    return dict(mean=float(delta.mean()), ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist())


def evaluate(truth, labels, top, gains, sizes, window, price):
    # Every arrangement and policy in a window receives the same per-batch cap.
    # Use the average charge of FIFO fixed-10 in that window as the reference.
    records = {}
    masks_fixed = np.broadcast_to(np.arange(CEILING) < FIXED, (BATCH, CEILING))
    sums = {}
    individual_changes = {}
    for first in range(0, len(top), window):
        lists = top[first:first+window]
        value = gains[first:first+window]
        fixed_costs = [costs(masks_fixed, lists[j:j+BATCH], sizes, price)[2]
                       for j in range(0, window, BATCH)]
        cap = np.mean(fixed_costs)
        # Freeze all decisions for this window before using any of its truth.
        plans = {}
        for rule in ('fifo', 'common', 'fringe'):
            assignment = groups(lists, value, sizes, rule)
            for policy in ('independent', 'single_sponsor'):
                selected = []
                for ids in assignment:
                    plan, _, _ = choose(policy, lists[ids], value[ids], sizes, cap, price)
                    selected.append(plan)
                plans[rule + '/' + policy] = (assignment, selected)
        hits = (lists[:, :, None] == labels[truth[first:first+window]][:, None, :]).sum(axis=2)
        query_hits = {}
        for name, (assignment, selected) in plans.items():
            query_hits[name] = np.empty(window, dtype=int)
            hit_count = full = reads = scores = 0
            for ids, plan in zip(assignment, selected):
                per_query = (hits[ids] * plan).sum(axis=1)
                query_hits[name][ids] = per_query
                hit_count += int(per_query.sum())
                full += int(np.count_nonzero(per_query == 10))
                loaded, scored, bill = costs(plan, lists[ids], sizes, price)
                assert bill <= cap
                reads += loaded
                scores += scored
            records.setdefault(name, []).append(hit_count * 100 / (window * 10))
            total = sums.setdefault(name, np.zeros(4))
            total += [hit_count, full, reads, scores]
        for rule in ('fifo', 'common', 'fringe'):
            diff = query_hits[rule+'/single_sponsor'] - query_hits[rule+'/independent']
            change = individual_changes.setdefault(rule, dict(improved=0, worse=0, equal=0,
                                                              net_items_gained_by_winners=0, net_items_lost_by_losers=0))
            change['improved'] += int(np.count_nonzero(diff > 0))
            change['worse'] += int(np.count_nonzero(diff < 0))
            change['equal'] += int(np.count_nonzero(diff == 0))
            change['net_items_gained_by_winners'] += int(np.maximum(diff, 0).sum())
            change['net_items_lost_by_losers'] += int(-np.minimum(diff, 0).sum())
    n = len(top)
    for name, total in sums.items():
        h, f, r, s = total
        sums[name] = dict(hits=int(h), coverage_pct=h*10/n, all_ten_pct=f*100/n,
                          loaded_rows_per_query=r/n, scores_per_query=s/n, charge_per_query=(r+price*s)/n)
    w = n // window
    draws = np.random.default_rng(9217).integers(w, size=(4000, w))
    effects = {rule: np.subtract(records[rule+'/single_sponsor'], records[rule+'/independent'])
               for rule in ('fifo','common','fringe')}
    delta = {rule+'_sharing_pp': paired(effect, np.zeros(w), draws) for rule, effect in effects.items()}
    delta['fringe_vs_common_interaction_pp'] = paired(effects['fringe'], effects['common'], draws)
    delta['fringe_vs_common_with_sharing_pp'] = paired(records['fringe/single_sponsor'],
                                                       records['common/single_sponsor'], draws)
    return dict(metrics=sums, coverage_pct_by_window=records, contrasts=delta,
                single_sponsor_minus_independent_by_query=individual_changes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    sizes, rotation, centers, labels = read_geometry(args.archive)
    train = args.archive / 'graph-v1'
    test = args.archive / 'data'
    tq, q = (np.load(path/'query.npy') for path in (train, test))
    assert (len(tq), len(q)) == (4096, 1024)
    signatures = lambda mat: {hashlib.sha256(v.tobytes()).digest() for v in mat}
    assert signatures(tq).isdisjoint(signatures(q))
    tr, tg = route(tq, rotation, centers)
    target = (tr[:, :, None] == labels[np.load(train/'truth.npy')][:, None, :]).sum(axis=2)
    top, gaps = route(q, rotation, centers)
    gains = predict_gains(fit_gains(tg, target), gaps)
    truth = np.load(test/'truth.npy')
    results = {str(w): {str(p): evaluate(truth, labels, top, gains, sizes, w, p)
                        for p in (0.0625, 0.25, 1.0, 4.0)} for w in (64,128)}
    report = dict(training_queries=len(tq), evaluation_queries=len(q), batch_size=BATCH,
                  mandatory_prefix=PREFIX, maximum_rank=CEILING, fixed_reference=FIXED,
                  notes=['LAION exact-list top-10 coverage; no latency measurements or arrival timestamps.',
                         'The 1024 evaluation queries were used in earlier independent experiments.',
                         'Same read+price*score cap within each ready window. Every plan reuses duplicate reads.',
                         'Intervals resample intact ready windows; 16 at width 64 or 8 at width 128.'],
                  results=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
