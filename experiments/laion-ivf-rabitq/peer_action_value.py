"""Value of seeing which IVF lists peers will open before making one optional probe."""
import argparse
import json
from pathlib import Path

import numpy as np

from batch_joint_probes import BATCH, CEILING, FIXED, PREFIX, SCORE_PRICE
from batch_joint_probes import costs, fit_gains, predict_gains, route
from batch_probe_price_events import choose_events
from peer_prefix_information import inputs


def reference_price(cells, gains, sizes):
    prices = []
    for start in range(0, len(cells), BATCH):
        batch = cells[start:start + BATCH]
        fixed = np.broadcast_to(np.arange(CEILING) < FIXED, batch.shape)
        budget = costs(fixed, batch, sizes)[2]
        diagnostics = {}
        choose_events("single_sponsor", batch, gains[start:start + BATCH], sizes,
                      budget, diagnostics=diagnostics)
        prices.append(diagnostics["rejected_threshold"])
    return float(np.median(prices))


def evaluate(corpus, root, worlds):
    sizes, rotation, centers, labels, train, queries, train_truth, load_truth = inputs(corpus, root)
    assert not (set(map(bytes, train)) & set(map(bytes, queries)))
    reference_cells, gaps = route(train, rotation, centers)
    reference_hits = (reference_cells[:, :, None] == labels[train_truth][:, None, :]).sum(2)
    model = fit_gains(gaps, reference_hits)
    price = reference_price(reference_cells, predict_gains(model, gaps), sizes)
    cells, query_gaps = route(queries, rotation, centers)
    gains = predict_gains(model, query_gaps)[:, PREFIX:]
    optional = cells[:, PREFIX:]
    decisions = {}
    counts = (1, 2, 3, 4, 5, 8, 16, 32)
    rng = np.random.default_rng(123121)
    # Sample 31 distinct peers per world. Smaller cohorts use a nested prefix.
    peers = np.stack([rng.choice(len(train), 31, replace=False) for _ in range(worlds)])
    for count in counts:
        warm = np.zeros((worlds, len(sizes)), dtype=bool)
        commitments = reference_cells[peers[:, :count-1], :PREFIX].reshape(worlds, -1)
        warm[np.arange(worlds)[:, None], commitments] = True
        actions = []
        for first in range(0, len(queries), 32):
            c = optional[first:first + 32]
            # Shape: simulated world, focal query, possible list (then stopping).
            reads = sizes[c] * (~warm[:, c])
            bills = reads + SCORE_PRICE * sizes[c]
            utilities = gains[first:first + len(c)] - price * bills
            utilities = np.pad(utilities, ((0, 0), (0, 0), (0, 1)))
            best = utilities.argmax(2)
            # Give the fixed policy the exact marginal frequencies of these same worlds.
            fixed = utilities.mean(0).argmax(1)
            if count == 1:
                assert np.all(best == fixed)
            actions.append((best.astype(np.uint8), fixed.astype(np.uint8)))
        decisions[count] = (warm, actions)

    # No evaluation labels participate in the policies, the action price or the peer draws.
    hits = (optional[:, :, None] == labels[load_truth()][:, None, :]).sum(2)
    output = {}
    for count, (warm, actions) in decisions.items():
        stats = []
        changes = {name: np.zeros(4) for name in ("replace_list", "start_probe", "stop_probe")}
        for bi, (best, fixed) in enumerate(actions):
            sl = slice(32 * bi, 32 * bi + len(fixed))
            c = optional[sl]
            q = np.arange(len(c))
            w = np.arange(worlds)[:, None]
            score_rows = np.pad(sizes[c], ((0, 0), (0, 1)))
            reads = np.pad(sizes[c] * (~warm[:, c]), ((0, 0), (0, 0), (0, 1)))
            expected = np.pad(gains[sl], ((0, 0), (0, 1)))
            actual = np.pad(hits[sl], ((0, 0), (0, 1)))
            dr = reads[w, q, best] - reads[w, q, fixed]
            ds = score_rows[q, best] - score_rows[q, fixed]
            bill = dr + SCORE_PRICE * ds
            dh = actual[q, best] - actual[q, fixed]
            stop = c.shape[1]
            fixed_stop, adaptive_stop = fixed == stop, best == stop
            for name, mask in (
                ("replace_list", (best != fixed) & ~fixed_stop & ~adaptive_stop),
                ("start_probe", fixed_stop & ~adaptive_stop),
                ("stop_probe", ~fixed_stop & adaptive_stop),
            ):
                changes[name] += (mask.sum(), dh[mask].sum(), dr[mask].sum(), ds[mask].sum())
            evpi = (expected[q, best] - expected[q, fixed] - price * bill).mean(0)
            assert evpi.min() > -1e-10
            stats.append(np.column_stack((evpi, (dh - price * bill).mean(0), dh.mean(0),
                                          dr.mean(0), ds.mean(0), (best != fixed).mean(0))))
        metrics = np.concatenate(stats)
        fields = ("model_information_value", "true_hit_minus_price_delta", "true_hits_delta",
                  "additional_read_rows", "additional_score_rows", "action_switch_fraction")
        overall = dict(zip(fields, metrics.mean(0).tolist()))
        change_fields = ("fraction", "true_hits_delta", "additional_read_rows", "additional_score_rows")
        overall["switch_contributions_per_focal_query"] = {
            name: dict(zip(change_fields, (totals / (worlds * len(queries))).tolist()))
            for name, totals in changes.items()
        }
        assert np.allclose(sum(changes.values()) / (worlds * len(queries)),
                           metrics[:, [5, 2, 3, 4]].mean(0))
        output[count] = overall
    return dict(corpus=corpus, evaluation_queries=len(queries), train_queries=len(train),
                seed=123121, peer_worlds=worlds, price_hits_per_cost_unit=price,
                score_to_read_price=SCORE_PRICE, prefix=PREFIX, optional_rank_limit=CEILING,
                tie_rule="first rank, then stop", one_focal_query_results=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=("laion", "sift"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worlds", type=int, default=256)
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("worlds must be positive")
    result = evaluate(args.corpus, args.root, args.worlds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
