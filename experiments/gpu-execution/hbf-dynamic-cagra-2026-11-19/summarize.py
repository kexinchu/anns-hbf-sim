import csv,json,glob
from pathlib import Path
import numpy as np
summary={}
for path in sorted(glob.glob('b*_r0.csv')):
    label=path[:-7]
    runs=[]
    for p in sorted(glob.glob(label+'_r*.csv')):
        rows=list(csv.DictReader(open(p)))
        v=lambda k: np.array([float(r[k]) for r in rows])
        runs.append(dict(elapsed_ms=v('elapsed_us')[0]/1000,qps=len(rows)*1e6/v('elapsed_us')[0],p50_us=float(np.median(v('latency_us'))),p99_us=float(np.percentile(v('latency_us'),99)),service50_us=float(np.median(v('service_us'))),recall=v('recall')[0],good=v('good')[0]))
    summary[label]=dict(runs=runs,median={k:float(np.median([r[k] for r in runs])) for k in runs[0]})
Path('summary.json').write_text(json.dumps(summary,indent=2))
for k,v in summary.items():
    m=v['median'];print(k, 'QPS %.0f p50 %.1f p99 %.1f service50 %.1f recall %.5f'%(m['qps'],m['p50_us'],m['p99_us'],m['service50_us'],m['recall']))
# Compare native/Graph answer sets, relative to native's own nondeterminism.
out=[]
for b,c in [(1,1),(1,8),(32,1),(32,2)]:
    for gap in [0,100,500]:
        prefix=f'b{b}_c{c}'
        files=[f'{prefix}_g0_a{gap}_r0.u32',f'{prefix}_g0_a{gap}_r1.u32',f'{prefix}_g1_a{gap}_r0.u32']
        if not all(Path(p).exists() for p in files):continue
        arrays=[np.sort(np.fromfile(p,dtype=np.uint32).reshape(-1,10),axis=1) for p in files]
        out.append(dict(B=b,inflight=c,gap_us=gap,native_repeat_same_set_fraction=float(np.mean(np.all(arrays[0]==arrays[1],axis=1))),native_graph_same_set_fraction=float(np.mean(np.all(arrays[0]==arrays[2],axis=1)))))
Path('answer_comparison.json').write_text(json.dumps(out,indent=2))
print('answer comparison',json.dumps(out))
