"""Relax shared layout using physical pairing, frontier causality and channel output floors."""
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

root = Path(__file__).resolve().parent
trace = json.loads((root / "hns_trace.json").read_text())
waves = [set(row) for query in trace for row in query if row]
occurrences = defaultdict(list)
prior = []
rows = []
limits = []
wi = 0
for query in trace:
    seen = set()
    prefix = {}
    for row in filter(None,query):
        members = set(row)
        assert len(row)==len(members) and not members & seen
        prior.append(seen.copy())
        for v in row:
            occurrences[v].append(wi)
        prefix[wi] = 2 * len(row)
        seen.update(members)
        # For a free wave every vector needs a distinct prior nonfree partner.
        rows.append(prefix.copy())
        limits.append(len(seen))
        wi += 1

# If no single earlier donor works for a shared vector across a subset of waves,
# those waves cannot all be free under any one physical pairing.
cuts=set()
for times in occurrences.values():
    for size in range(2,len(times)+1):
        for subset in combinations(times,size):
            if not set.intersection(*(prior[i] for i in subset)):
                cuts.add(subset)
for subset in sorted(cuts):
    rows.append({i:1 for i in subset})
    limits.append(len(subset)-1)
mat=lil_matrix((len(rows),len(waves)))
for i,row in enumerate(rows):
    for j,k in row.items(): mat[i,j]=k

# Paid waves must return at least one page after the triggering sense and the
# channel serialization applies to the whole wave. Hits may overlap that sense.
t_r,tau=12.,4096/24000
paid=[max(t_r+tau,math.ceil(math.ceil(len(w)/2)/16)*tau) for w in waves]
free=[math.ceil(len(w)/16)*tau for w in waves]
res=milp(np.subtract(free,paid),integrality=np.ones(len(waves)),bounds=Bounds(0,1),
         constraints=LinearConstraint(mat.tocsr(),-np.inf,limits),
         options={'time_limit':30,'mip_rel_gap':0.00001})
assert np.isfinite(res.mip_dual_bound)
print(json.dumps(dict(queries=len(trace),waves=len(waves),shared_incompatibility_cuts=len(cuts),
                      mean_service_lower_us=(sum(paid)+res.mip_dual_bound)/len(trace),
                      relaxed_solver_gap=res.mip_gap),indent=2))
