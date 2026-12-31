"""Independent offers to two simulators. Both receive identical physical coordinates."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "pilot.json").read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def samples():
    p = PLAN
    n, c, b = p['pages'], p['channels'], p['banks']
    assert (n, c, b, p['dies']) == (512, 16, 16, 1)
    for seed in p['seeds']:
        for pattern, ns in p['conditions_ns'].items():
            rng = random.Random(seed)
            # Same balanced permutation at two rates. Hotspot retains channel balance.
            stripe = list(range(c*b)) * 2
            if pattern == 'hotspot':
                stripe = list(range(c*b)) + list(range(c)) * b
            rng.shuffle(stripe)
            rows, used = [], Counter()
            for i, lane in enumerate(stripe):
                bank, channel = divmod(lane, c)
                row = used[lane]
                used[lane] += 1
                assert row < p['rows']
                local = lane + row*c*b
                other = ((channel*b + bank)*p['blocks']*p['rows'] + row)*p['page_bytes']
                rows.append((local, other, i*ns))
            assert len(set(x[0] for x in rows)) == len(set(x[1] for x in rows)) == n
            yield f'{pattern}-{seed}', rows


def frozen():
    return {label: digest(json.dumps(rows).encode()) for label,rows in samples()}


if __name__ == "__main__":
    print(json.dumps(frozen(), indent=2))
