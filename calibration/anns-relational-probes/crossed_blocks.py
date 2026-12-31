"""Enumerate exact top-1 policies on crossing geometric and relationship blocks."""
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import permutations
import json
from math import inf
from pathlib import Path


HERE = Path(__file__).resolve().parent
NAMES = ("G0", "G1", "R0", "R1")
# Bits 0..3 encode near(i); bits 4..7 encode valid(i).
MASKS = (0b00000101, 0b00001010, 0b00110000, 0b11000000)
FAMILIES = ("geometry", "geometry", "relation", "relation")
WORLDS = range(256)
OUTCOMES = [tuple(w for w in WORLDS if w & ~mask == 0) for mask in MASKS]


def answer(world):
    distances = [i + 1 if world & (1 << i) else 10 + i for i in range(4)]
    eligible = [(distances[i], i) for i in range(4) if world & (1 << (4 + i))]
    return min([(5, 4), *eligible])[1]


TRUTH = tuple(map(answer, WORLDS))


@cache
def final_id(mask, observed):
    possible = {TRUTH[w] for w in WORLDS if w & mask == observed}
    return next(iter(possible)) if len(possible) == 1 else None


def policy(*, order=None, max_switches=None, pilot=0):
    """An action may jump over a static order's earlier blocks irrevocably."""
    @cache
    def solve(mask, observed, previous, switches):
        if final_id(mask, observed) is not None:
            return Fraction(0), None
        best, chosen = inf, None
        for a, block in enumerate(MASKS):
            if mask & block:
                continue
            if order is not None and previous >= 0 and order.index(a) <= order.index(previous):
                continue
            after_pilot = mask.bit_count() // 2 > pilot
            switch = previous >= 0 and FAMILIES[previous] != FAMILIES[a] and after_pilot
            count = switches + int(switch)
            if max_switches is not None and count > max_switches:
                continue
            children = [solve(mask | block, observed | outcome, a, count)[0] for outcome in OUTCOMES[a]]
            # Unread bits are independent fair coins under the common prior.
            cost = 1 + sum(children) / 4
            if cost < best:
                best, chosen = cost, a
        return best, chosen
    return solve


def check_by_replay(solve, max_switches=None, pilot=0, order=None):
    cost_sum = 0
    histogram = Counter()
    first = Counter()
    traces = Counter()
    for world in WORLDS:
        mask = observed = count = 0
        previous = -1
        path = []
        while final_id(mask, observed) is None:
            _, action = solve(mask, observed, previous, count)
            assert action is not None and not mask & MASKS[action]
            if previous >= 0 and len(path) > pilot:
                count += FAMILIES[previous] != FAMILIES[action]
            if max_switches is not None:
                assert count <= max_switches
            if order is not None and previous >= 0:
                assert order.index(previous) < order.index(action)
            mask |= MASKS[action]
            observed |= world & MASKS[action]
            previous = action
            path.append(action)
        assert final_id(mask, observed) == TRUTH[world]
        cost_sum += len(path)
        histogram[len(path)] += 1
        first[NAMES[path[0]]] += 1
        traces[tuple(path)] += 1
    expected = Fraction(cost_sum, len(WORLDS))
    assert expected == solve(0, 0, -1, 0)[0]
    switch_count = lambda path: sum(FAMILIES[a] != FAMILIES[b] for a,b in zip(path,path[1:]))
    witness = max(sorted(traces),key=switch_count)
    return dict(expected_cost_exact=str(expected), expected_cost=float(expected), worlds_verified=len(WORLDS),
                reads_per_world_histogram=dict(sorted(histogram.items())), first_read_worlds=dict(first),
                most_switches_path=[NAMES[a] for a in witness], worlds_following_path=traces[witness])


def best_fixed_by_take_or_skip(order):
    """Independent bottom-up-style recurrence along all positions of a fixed order.

    Skip is a free, evidence-dependent permanent decision, including at its first
    position. The path replay above instead chooses the next unskipped read directly.
    """
    @cache
    def solve(i, possible_worlds):
        if len({TRUTH[w] for w in possible_worlds}) == 1:
            return Fraction(0)
        if i == len(order):
            return inf
        skip = solve(i + 1, possible_worlds)
        a = order[i]
        take = Fraction(1)
        for outcome in OUTCOMES[a]:
            group = tuple(w for w in possible_worlds if w & MASKS[a] == outcome)
            if group:
                take += Fraction(len(group),len(possible_worlds))*solve(i+1,group)
        return min(take, skip)
    return solve(0, tuple(WORLDS))


def main():
    fixed = {}
    for order in permutations(range(len(NAMES))):
        solve = policy(order=order)
        value = best_fixed_by_take_or_skip(order)
        assert value == solve(0, 0, -1, 0)[0]
        check_by_replay(solve, order=order)
        fixed[order] = value
    order = min(fixed,key=fixed.get)
    estimates = {
        "unrestricted_feedback": check_by_replay(policy()),
        "at_most_one_switch": check_by_replay(policy(max_switches=1),max_switches=1),
        "one_paid_pilot_then_at_most_one_switch": check_by_replay(policy(max_switches=1,pilot=1),max_switches=1,pilot=1),
        "best_fixed_block_order_with_adaptive_skipping": check_by_replay(policy(order=order),order=order),
    }
    assert [v["expected_cost_exact"] for v in estimates.values()] == ["11/4","203/64","181/64","203/64"]
    report = dict(
        model=dict(objects=4,fallback_id=4,fallback_distance=5,unseen_bits="Near(i) and valid(i) independent fair bits for each i.",
                   worlds=256,objective="Return exact nearest eligible object or the known eligible fallback in every world; minimize expected reads.",
                   document_distance="i+1 when near; 10+i otherwise, so the result is unambiguous.",
                   block_contents=dict(G0=["near(0)","near(2)"],G1=["near(1)","near(3)"],
                                       R0=["valid(0)","valid(1)"],R1=["valid(2)","valid(3)"]),
                   common_prior="Every policy knows the same bit distribution, geometry/relationship block memberships, costs and possible distances; it observes only bits from its own reads.",
                   action_space="Four distinct whole-block reads, each unit cost; repeated reads yield no additional information. No separately priced point probe.",
                   stopping="Free after any read as soon as all worlds compatible with observations have the same answer.",
                   switch_rule="Count changes between consecutive reads of different block families. With a paid pilot, charge the first read normally and count switches only within the rest of the sequence.",
                   static_rule="Fix an order of the four distinct blocks before observing the world; at runtime may skip any number of blocks conditionally and permanently, or stop whenever exact."),
        policies=estimates,
        fixed_orders={" ".join(NAMES[a] for a in o):str(v) for o,v in fixed.items()},
        checks="All 256 worlds verified for each optimum and each of 24 static orders. Exact values from two independent fixed-order recurrences agree (jump to next read vs take/skip in sequence).",
        scope="Existence example with unit block costs, crossing partitions and exact top-1. No measured production gain or claim over arbitrary data-dependent static programs.")
    target = HERE/"crossed-blocks.json"
    target.write_text(json.dumps(report,indent=2)+"\n")
    print({name:entry["expected_cost_exact"] for name,entry in estimates.items()})


if __name__ == "__main__":
    main()
