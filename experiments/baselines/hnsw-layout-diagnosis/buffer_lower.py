"""Fixed-layout per-frontier lower bound after relaxing all eviction and credits.

For each bank, the kth new page cannot finish sensing before k*tR.
Consequently, in a channel, sum_b max(n_b-k+1,0) cold outputs remain
at or after k*tR and require serial channel transfers. Warm outputs
add an independent total-output bandwidth bound. Sum expansion bounds
because HNSW enforces barriers.
"""
from collections import Counter
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'hnsw-layout-generalization'
trace=json.loads((SRC/'test_io_trace.json').read_text())
tau=4096/24000
tr=2.72
out={}
for name in ['original','gorder4096_strict','porder4096_strict','frontier_io4096_strict','oracle']:
    if name=='original':
        pages=np.arange(1_000_000)//8;banks=np.arange(125000)%256
    elif name=='oracle':
        pages=np.load(SRC/'frontier_oracle_resident.npy');banks=np.load(SRC/'frontier_oracle_resident_banks.npy')
    else:
        pp=np.load(SRC/'layouts'/f'{name}.npy')
        pages=pp//8 if pp.max()>=125001 else pp
        banks=np.load(SRC/'layouts'/f'{name}_banks.npy')
    bounds=[]
    for query in trace:
        seen=set();total=0
        for wave in query:
            need={int(pages[v]) for v in wave}
            if not need:continue
            cold=need-seen;seen.update(need)
            choutputs=Counter(int(banks[p])%16 for p in need)
            new=Counter(int(banks[p]) for p in cold)
            bound=max(choutputs.values())*tau
            for channel in range(16):
                counts=[value for bank,value in new.items() if bank%16==channel]
                if counts:
                    bound=max(bound,max(k*tr+sum(max(n-k+1,0) for n in counts)*tau for k in range(1,max(counts)+1)))
            total+=bound
        bounds.append(total)
    out[name]={'mean_us':float(np.mean(bounds)),'per_query':bounds}
    print(name,np.mean(bounds),flush=True)
(ROOT/'buffer_lower_results.json').write_text(json.dumps(out,indent=2))
