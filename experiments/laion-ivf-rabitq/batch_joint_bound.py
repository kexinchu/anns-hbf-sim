"""Bound joint list planning at the fixed per-batch cost used by batch_joint_probes.py."""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from batch_joint_probes import BATCH, CEILING, FIXED, PREFIX, SCORE_PRICE
from batch_joint_probes import choose, costs, fit_gains, predict_gains, read_geometry, route


def solve(cells, gains, sizes, budget, protect_plan=None):
    prefix = np.broadcast_to(np.arange(CEILING) < PREFIX, cells.shape)
    always_open = np.zeros(len(sizes), dtype=bool)
    always_open[cells[prefix]] = True
    prefix_cost = costs(prefix, cells, sizes)[2]
    prefix_value = float(gains[prefix].sum())
    optional_cells = cells[~prefix]
    values = gains[~prefix]
    rows = sizes[optional_cells]
    new_cells = np.unique(optional_cells[~always_open[optional_cells]])
    # Optional x for each (query, cell), and y only for lists the mandatory
    # prefix has not already paid to open.
    needs_open = np.flatnonzero(~always_open[optional_cells])
    lookup = np.searchsorted(new_cells, optional_cells[needs_open])
    n = len(values)
    m = len(needs_open)
    constraint = sparse.coo_matrix(
        (np.r_[np.ones(m), -np.ones(m)],
         (np.tile(np.arange(m), 2), np.r_[needs_open, n + lookup])),
        shape=(m, n + len(new_cells))).tocsr()
    price = np.r_[SCORE_PRICE * rows, sizes[new_cells]]
    matrix = sparse.vstack([price[None, :], constraint]).tocsr()
    upper = np.r_[budget - prefix_cost, np.zeros(m)]
    objective = -np.r_[values, np.zeros(len(new_cells))]
    if protect_plan is not None:
        # Each query must earn at least its independent plan's expected gains.
        # Scaling is unnecessary: gains are expressed in top-10 hits.
        floors = (gains * protect_plan * ~prefix).sum(axis=1)
        receiver = np.nonzero(~prefix)[0]
        protected = sparse.coo_matrix((-values, (receiver, np.arange(n))),
                                      shape=(len(cells), len(price))).tocsr()
        matrix = sparse.vstack([matrix, protected]).tocsr()
        upper = np.r_[upper, -floors]
        protected_lp = linprog(objective, A_ub=matrix, b_ub=upper,
                               bounds=(0., 1.), method="highs")
        assert protected_lp.success
        mip = milp(objective, integrality=np.ones(len(price)), bounds=Bounds(0., 1.),
                   constraints=LinearConstraint(matrix, -np.inf, upper),
                   options={"node_limit": 64, "mip_rel_gap": 1e-4})
        plan = protect_plan.copy()
        if mip.x is not None:
            candidate = prefix.copy()
            candidate[~prefix] = mip.x[:n] > 0.5
            if (costs(candidate, cells, sizes)[2] <= budget and
                    np.all((gains * candidate).sum(1) >=
                           (gains * protect_plan).sum(1) - 1e-7) and
                    gains[candidate].sum() >= gains[plan].sum()):
                plan = candidate
        return plan, prefix_value - protected_lp.fun, int(mip.status)
    result = linprog(objective, A_ub=matrix, b_ub=upper, bounds=(0., 1.), method="highs")
    assert result.success, result.message
    # An independent certificate at the dual resource price. For a free prefix
    # list, take each positive surplus. For a new list, compare opening it
    # for ALL positive buyers to leaving it closed.
    weight = max(0., -float(result.ineqlin.marginals[0]))
    surplus = np.maximum(0., values - weight * SCORE_PRICE * rows)
    list_surplus = np.bincount(optional_cells, weights=surplus, minlength=len(sizes))
    bound = (prefix_value + weight * (budget - prefix_cost) + list_surplus[always_open].sum()
             + np.maximum(0., list_surplus[new_cells] - weight * sizes[new_cells]).sum())
    primal = prefix_value - result.fun
    assert abs(primal - bound) < 1e-6
    # Rounding down every fractional assignment yields a feasible integer
    # plan. Restrict zero-gain optional assignments to save real work.
    rounded = prefix.copy()
    rounded[~prefix] = (result.x[:n] >= 1.0 - 1e-8) & (values > 0)
    assert costs(rounded, cells, sizes)[2] <= budget
    return rounded, float(bound), weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    sizes, rotation, centers, labels = read_geometry(args.archive)
    train = args.archive / "graph-v1"
    sample = args.archive / "data"
    train_q = np.load(train / "query.npy")
    test_q = np.load(sample / "query.npy")
    assert len(train_q) == 4096 and len(test_q) == 1024
    assert not (set(map(bytes, train_q)) & set(map(bytes, test_q)))
    train_cells, train_gaps = route(train_q, rotation, centers)
    train_truth = labels[np.load(train / "truth.npy")]
    target = (train_cells[:, :, None] == train_truth[:, None, :]).sum(axis=2)
    model = fit_gains(train_gaps, target)
    cells, test_gaps = route(test_q, rotation, centers)
    pred = predict_gains(model, test_gaps)

    predictions = []
    for b in range(0, len(test_q), BATCH):
        selection = slice(b, b + BATCH)
        c, v = cells[selection], pred[selection]
        fixed = np.broadcast_to(np.arange(CEILING) < FIXED, c.shape)
        budget = costs(fixed, c, sizes)[2]
        sponsor, _, _ = choose("single_sponsor", c, v, sizes, budget)
        joint, _, _ = choose("joint", c, v, sizes, budget)
        rounded, bound, weight = solve(c, v, sizes, budget)
        assert max(v[sponsor].sum(), v[joint].sum(), v[rounded].sum()) <= bound + 1e-6
        independent, _, _ = choose("independent", c, v, sizes, budget)
        floor_plan, floor_lp, floor_status = solve(c, v, sizes, budget, protect_plan=independent)
        predictions.append((budget, sponsor, joint, rounded, bound, weight, independent,
                            floor_plan, floor_lp, floor_status))

    # Open the held-out truth only after freezing all learned plans.
    test_truth = labels[np.load(sample / "truth.npy")]
    hits = (cells[:, :, None] == test_truth[:, None, :]).sum(axis=2)
    results = []
    for batch, (budget, sponsor, joint, rounded, bound, weight, independent,
                floor_plan, floor_lp, floor_status) in enumerate(predictions):
        r = slice(batch * BATCH, (batch + 1) * BATCH)
        c, v, h = cells[r], pred[r], hits[r]
        oracle, oracle_bound, oracle_weight = solve(c, h, sizes, budget)
        assert h[oracle].sum() <= oracle_bound + 1e-6 <= h.sum() + 1e-5
        delta = (h * floor_plan).sum(1) - (h * independent).sum(1)
        expected_delta = (v * floor_plan).sum(1) - (v * independent).sum(1)
        assert expected_delta.min() >= -1e-7 and v[floor_plan].sum() <= floor_lp + 1e-6
        results.append(dict(budget=budget, prediction_price=weight, oracle_price=oracle_weight,
                            floor_mip_status=floor_status, floor_worse=int((delta < 0).sum()),
                            floor_same=int((delta == 0).sum()), floor_better=int((delta > 0).sum()),
                            floor_observed_losses=int(-np.minimum(delta,0).sum()),
                            floor_observed_gains=int(np.maximum(delta,0).sum()),
                            predicted_floor_lp=float(floor_lp), predicted_floor_plan=float(v[floor_plan].sum()),
                            predicted_independent=float(v[independent].sum()),
                            actual_floor_plan=int(h[floor_plan].sum()), actual_independent=int(h[independent].sum()),
                            predicted_sponsor=float(v[sponsor].sum()), predicted_joint=float(v[joint].sum()),
                            predicted_rounded=float(v[rounded].sum()), predicted_lp=bound,
                            actual_sponsor=int(h[sponsor].sum()), actual_joint=int(h[joint].sum()),
                            actual_predicted_rounded=int(h[rounded].sum()), actual_oracle_rounded=int(h[oracle].sum()),
                            actual_oracle_lp=oracle_bound, actual_all40=int(h.sum())))
    counts = {key: sum(row[key] for row in results) for key in results[0]
              if key.startswith(("actual_", "predicted_"))}
    denom = 10 * len(test_q)
    fractions = {key: value / denom for key, value in counts.items()}
    gap_pp = 100 * (fractions["predicted_lp"] - fractions["predicted_sponsor"])
    report = dict(n_train=len(train_q), n_test=len(test_q), batch=BATCH,
                  prefix=PREFIX, ceiling=CEILING, comparison_fixed_probes=FIXED, score_price=SCORE_PRICE,
                  order="Original held-out LAION archive; solve each of the 32 batches separately",
                  objective="Maximize sum g(q,c)*x(q,c); list-open y(c) and x relaxed to [0,1], x<=y; compulsory first six. Cost = sum |c|*y(c) + .25*sum |c|*x(q,c), up to cost of deduplicated fixed-ten routing per batch.",
                  estimates="Learned scores fitted on the separate 4096 training queries; their sum estimates hit count, not measured coverage or time. All predicted plans frozen before opening held-out truth.",
                  oracle="Truth as objective is an offline upper bound for ANY plan within these candidates and proxy budgets. Oracle rounded plan uses future labels. Fractional plans are not executable.",
                  verification="SciPy HiGHS LP and independent Lagrangian dual value agree within 1e-6 hits per batch. Rounded plans include only selected x near 1 and positive value and have verified integer plan cost within each budget.",
                  floor_experiment="Per-query floors protect each independent plan's predicted coverage. An integer plan uses HiGHS with a deterministic cap of 64 branch nodes and a 0.0001 relative gap, or the independent baseline if no improved feasible plan is returned. Floors are verified per query (1e-7 numerical tolerance). True held-out hits may decline.",
                  floor_vs_independent={k:sum(b["floor_"+k] for b in results)
                                        for k in ("worse","same","better","observed_losses","observed_gains")},
                  scipy=scipy.__version__, denominator=denom, counts=counts, fractions=fractions,
                  predicted_lp_minus_sponsor_pp=gap_pp, batches=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(counts=counts, fractions=fractions, predicted_lp_minus_sponsor_pp=gap_pp), indent=2))


if __name__ == "__main__":
    main()
