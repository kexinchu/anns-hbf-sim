"""Independent clipped-residence accounting; descriptive, never physical calibration."""
from fractions import Fraction


def windows(requests, count=3072, rounds=8, qd=128):
    assert requests and type(count) is int and count > 0
    assert type(rounds) is int and rounds > 0
    assert type(qd) is int and qd > 0
    ids = set()
    for r in requests:
        assert type(r['id']) is int and r['id'] not in ids
        ids.add(r['id'])
        assert type(r['submit_ps']) is int and type(r['complete_ps']) is int
        assert 0 <= r['submit_ps'] < r['complete_ps']
    ordered = sorted(requests, key=lambda r: (r['complete_ps'], r['id']))
    assert len(ordered) >= count * rounds
    cuts = [0] + [ordered[i * count - 1]['complete_ps'] for i in range(1, rounds + 1)]
    result = []
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        assert b > a
        area = sum(max(0, min(b, r['complete_ps']) - max(a, r['submit_ps'])) for r in requests)
        # Cohort residence includes work before a; unfinished requests contribute work
        # inside the window but are absent from the completion cohort.
        cohort = [r for r in requests if a < r['complete_ps'] <= b]
        residence = sum(r['complete_ps'] - r['submit_ps'] for r in cohort)
        age = lambda t: sum(t-r['submit_ps'] for r in requests if r['submit_ps'] < t < r['complete_ps'])
        assert area == residence + age(b) - age(a), 'boundary conservation'
        assert 0 < area <= qd * (b-a), 'QD area bound'
        result.append({'duration_ps': b-a, 'area_ps': area,
                       'cohort_residence_ps': residence, 'time_interval_completions': len(cohort),
                       'frozen_rank_completions': count,
                       'unfinished_age_start_ps': age(a), 'unfinished_age_end_ps': age(b),
                       'mean_outstanding': str(Fraction(area,b-a)),
                       'residence_cost_per_completion_ps': str(Fraction(area,count))})
    for before, after in zip(result, result[1:]):
        bw = Fraction(before['duration_ps'], after['duration_ps'])
        occupancy = Fraction(after['mean_outstanding']) / Fraction(before['mean_outstanding'])
        cost = Fraction(before['area_ps'], after['area_ps'])
        assert bw == occupancy * cost
        after['previous_bandwidth_ratio'] = str(bw)
        after['occupancy_factor'] = str(occupancy)
        after['inverse_residence_cost_factor'] = str(cost)
    return result
