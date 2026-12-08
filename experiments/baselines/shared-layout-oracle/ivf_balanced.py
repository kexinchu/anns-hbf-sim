"""Find one single-copy layout with <=1024 pages in each of eight cold windows."""
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from ivf_matching import DATA

rows = np.load(DATA / "candidates-rabitq7-p1024-test.npz")["ids"][:, :16].reshape(8, -1)
signatures = defaultdict(int)
for window, row in enumerate(rows):
    for v in set(map(int, row)):
        signatures[v] |= 1 << window

groups = defaultdict(list)
for v, mask in signatures.items():
    groups[mask].append(v)
pairs = [pair for group in groups.values() for pair in zip(group[::2], group[1::2])]
leftovers = [group[-1] for group in groups.values() if len(group) % 2]
edges = list(itertools.combinations(leftovers, 2))

# A binary edge packs two remaining IDs on one page. Its cost reduction for
# window w is one iff both IDs' masks contain w. Each ID has at most one edge.
constraints = [[int(v in edge) for edge in edges] for v in leftovers]
upper = [1] * len(leftovers)
for window, row in enumerate(rows):
    mask = 1 << window
    already_saved = sum(bool(signatures[u] & signatures[v] & mask) for u, v in pairs)
    need = len(set(row)) - already_saved - 1024
    constraints.append([-int(bool(signatures[u] & signatures[v] & mask)) for u, v in edges])
    upper.append(-need)
n = len(edges)
sol = milp(np.zeros(n), integrality=np.ones(n), bounds=Bounds(0, 1),
           constraints=LinearConstraint(constraints, -np.inf, upper))
assert sol.success, sol.message
pairs.extend(pair for pair, value in zip(edges, sol.x) if value > .5)
layout = {v: v for v in signatures}
for u, v in pairs:
    layout[u] = layout[v] = min(u, v)
counts = [len({layout[v] for v in row}) for row in rows]
assert counts == [1024] * 8
vectors = np.unique(rows)
np.savez_compressed(Path(__file__).with_name("ivf_batch128_balanced.npz"),
                    vectors=vectors, page=[layout[v] for v in vectors])
print(counts)
