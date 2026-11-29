"""Exact descriptive decomposition of the retained same-input guard intervention.
This is window work accounting, not a causal attribution to individual mechanisms.
"""
import gzip, json, pathlib, sys
from fractions import Fraction
ROOT = pathlib.Path(__file__).resolve().parents[1]


def last_window(path):
    rows = [json.loads(l) for l in gzip.open(path, 'rt')]
    req = [r for r in rows if r['kind'] == 'request']
    a, b = req[3*3072-1]['complete_ps'], req[4*3072-1]['complete_ps']
    # Event-delta integration independent of the window audit's clipping helper.
    changes = {}
    for r in req:
        for t, delta in ((r['submit_ps'], 1), (r['complete_ps'], -1)):
            changes[t] = changes.get(t, 0) + delta
    changes.setdefault(a, 0); changes.setdefault(b, 0)
    count = area = last = 0
    for t, delta in sorted(changes.items()):
        if a <= last and t <= b: area += count * (t-last)
        count += delta; last = t
    assert count == 0 and area > 0 and b > a
    return Fraction(area, b-a), Fraction(area, 3072), b-a


def factors():
    result = []
    base = ROOT / 'calibration/turnover-v3/20261124/results'
    guard = ROOT / 'calibration/random-window-v1/guard'
    for mode in ('service-v2', 'payload-v3'):
        for size in (256,4096):
            qa, ca, ta = last_window(base/f'{mode}-{size}-3072-random.jsonl.gz')
            qb, cb, tb = last_window(guard/f'{mode}-{size}.jsonl.gz')
            bw = Fraction(ta,tb); occupancy = qb/qa; cost = ca/cb
            assert bw == occupancy * cost
            result.append({'mode':mode,'bytes':size,
                           'bandwidth_ratio':str(bw),'occupancy_ratio':str(occupancy),
                           'inverse_window_residence_cost_ratio':str(cost),
                           'bandwidth_gain_pct':float((bw-1)*100),
                           'occupancy_gain_pct':float((occupancy-1)*100),
                           'cost_factor':float(cost)})
    return {'cases':result, 'identity':'B_guard/B_base = Qbar_guard/Qbar_base * (residence_area_base/N)/(residence_area_guard/N)',
            'scope':'Last 3072-completion window; residence area includes boundary-crossing requests, not cohort mean latency',
            'causal_components_identified':False,'fit_performed':False,'performance_ready':False}

if __name__ == '__main__':
    pathlib.Path(sys.argv[1]).write_text(json.dumps(factors(),indent=2)+'\n')
