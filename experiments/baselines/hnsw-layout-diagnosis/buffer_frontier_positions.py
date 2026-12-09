"""First-touch blockers by search progress, independent of eviction policy."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'hnsw-layout-generalization'
trace=json.loads((SRC/'test_io_trace.json').read_text())
out={}
for name in ['gorder4096_strict','frontier_io4096_strict','oracle']:
    if name=='oracle':pages=np.load(SRC/'frontier_oracle_resident.npy')
    else:
        values=np.load(SRC/'layouts'/f'{name}.npy')
        pages=values//8 if values.max()>=125001 else values
    rows=[[] for _ in range(4)]
    for query in trace:
        seen=set()
        nonempty=[w for w in query if w]
        for i,wave in enumerate(nonempty):
            need={int(pages[v]) for v in wave}
            cold=need-seen;seen.update(need)
            rows[min(3,4*i//len(nonempty))].append(len(cold))
    out[name]=[{'frontiers':len(v),'mean_cold_pages':float(np.mean(v)),
                 'median_cold_pages':float(np.median(v)),
                 'zero_cold_fraction':float(np.mean(np.array(v)==0)),
                 'one_cold_fraction':float(np.mean(np.array(v)==1))}
                for v in rows]
(ROOT/'buffer_frontier_positions.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
