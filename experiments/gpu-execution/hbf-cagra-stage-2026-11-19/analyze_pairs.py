import csv,glob,re,json
from pathlib import Path
import numpy as np
groups={};quality=[]
for path in glob.glob('pair_b*.csv'):
 rows=list(csv.DictReader(open(path)));v=lambda k:np.array([float(x[k]) for x in rows]);key=path.rsplit('_r',1)[0];rep=int(re.search(r'_r(\d+)\.csv',path)[1])
 item=dict(rep=rep,elapsed_ms=v('elapsed_us')[0]/1000,qps=2048e6/v('elapsed_us')[0],p50_us=float(np.median(v('latency_us'))),p99_us=float(np.percentile(v('latency_us'),99)),service50_us=float(np.median(v('service_us'))),recall=v('recall')[0],good=v('good')[0]);groups.setdefault(key,[]).append(item);quality.append(item)
out={k:dict(runs=sorted(v,key=lambda x:x['rep']),median={m:float(np.median([r[m] for r in v])) for m in v[0] if m!='rep'}) for k,v in groups.items()};paired={}
for B in [1,32,2048]:
 for gap in [0,100]:
  prefix=f'pair_b{B}_a{gap}';base=out[prefix+'_native']['runs'];cache=out[prefix+'_cache']['runs'];paired[prefix]={m:[100*(a[m]-b[m])/a[m] for a,b in zip(base,cache)] for m in ['elapsed_ms','p50_us','p99_us']}
result=dict(groups=out,paired_cache_reduction_pct=paired,recall_range=[min(r['recall'] for r in quality),max(r['recall'] for r in quality)],min_good=min(r['good'] for r in quality),runs=len(quality));Path('pair_summary.json').write_text(json.dumps(result,indent=2))
for k,v in sorted(out.items()):print(k,v['median'])
print('paired reduction',json.dumps(paired))
