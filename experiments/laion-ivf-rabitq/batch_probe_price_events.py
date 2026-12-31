"""Select the maximal affordable global price tier using one sort of break-even prices."""
import numpy as np

from batch_joint_probes import PREFIX, SCORE_PRICE


def choose_events(policy, cells, value, sizes, budget, score_price=SCORE_PRICE, diagnostics=None):
    if policy not in ('independent', 'single_sponsor') or score_price <= 0:
        raise ValueError('expected a positive score price and an independent or single_sponsor policy')
    mandatory, candidates = cells[:, :PREFIX], cells[:, PREFIX:]
    opened = np.zeros(len(sizes), dtype=bool)
    opened[mandatory] = True
    mandatory_loads = sizes[opened].sum()
    mandatory_scores = sizes[mandatory].sum()
    base = mandatory_loads + score_price*mandatory_scores
    if base > budget:
        raise ValueError('budget cannot fund the mandatory prefix')
    normalized = value[:, PREFIX:] / sizes[candidates]
    thresholds = normalized / (1 + score_price)
    max_open = np.zeros(len(sizes))
    np.maximum.at(max_open, candidates, thresholds)
    if policy == 'single_sponsor':
        # Open mandatory cells cost only a score. A new cell needs at least
        # one query willing to pay both its opening and its own score cost.
        limit = np.where(opened, np.inf, max_open)
        thresholds = np.minimum(normalized / score_price, limit[candidates])
    # For both policies, the first willing query opens a previously unopened
    # cell at max_open[cell]. The opener is included at the very same tier.
    new = (~opened) & (max_open > 0)
    prices = np.concatenate((thresholds.ravel(), max_open[new]))
    positive = prices > 0
    rows = np.concatenate((sizes[candidates].ravel(), sizes[new]))[positive]
    opens = np.r_[np.zeros(thresholds.size, dtype=bool), np.ones(new.sum(), dtype=bool)][positive]
    prices = prices[positive]
    cutoff = 0.0
    if prices.size:
        order = np.argsort(-prices, kind='stable')
        ordered = prices[order]
        groups = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        # Match the reference bill's single multiplication even for decimal
        # weights and budgets exactly on a tier. Sum both row counts as integers.
        ordered_rows = rows[order]
        opening_rows = np.where(opens[order], ordered_rows, 0)
        loads = mandatory_loads + np.add.reduceat(opening_rows, groups).cumsum()
        scores = mandatory_scores + np.add.reduceat(ordered_rows-opening_rows, groups).cumsum()
        bills = loads + score_price*scores
        blocked = np.searchsorted(bills, budget, side='right')
        if blocked < len(groups):
            cutoff = ordered[groups[blocked]]
    optional = thresholds > cutoff
    mask = np.empty(cells.shape, dtype=bool)
    mask[:, :PREFIX] = True
    mask[:, PREFIX:] = optional
    if diagnostics is not None:
        diagnostics.update(rejected_threshold=float(cutoff), threshold_ties=int(np.count_nonzero(thresholds == cutoff)),
                           candidate_pairs=int(optional.size), positive_price_events=int(prices.size))
    return mask, int(np.count_nonzero(new & (max_open > cutoff))), 0
