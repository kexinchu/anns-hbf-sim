import pathlib,json,socket,argparse
assert socket.gethostname().split('.')[0]=='cloudsys01'
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--run',type=pathlib.Path,required=True);a=p.parse_args();reports=[];scatter=[]
for f in sorted(a.run.glob('candidates-rep0-q*.npz')):
 z=np.load(f);ap=z['approx'].astype('f8');ex=z['exact'].astype('f8');assert np.isfinite(ap).all() and np.isfinite(ex).all();pc=[];unique=[]
 for x,y in zip(ap,ex):pc.append(float(np.corrcoef(x,y)[0,1]));unique.append(len(np.unique(x)))
 diff=ap-ex;reports.append({'file':str(f),'approx_range':[float(ap.min()),float(ap.max())],'exact_range':[float(ex.min()),float(ex.max())],'approx_minus_exact_quantiles':np.quantile(diff,[0,.01,.5,.99,1]).tolist(),'pearson_within_query_quantiles':np.quantile(pc,[0,.1,.5,.9,1]).tolist(),'unique_approx_per_query_range':[min(unique),max(unique)],'approx_std_over_exact_std_median':float(np.median(ap.std(axis=1)/ex.std(axis=1))),'note':'Selection-conditioned top2048 candidates only; correlation is not all-index PQ fidelity'})
 scatter.extend(np.column_stack((ex.ravel()[::128],ap.ravel()[::128])).tolist())
out={'reports':reports,'scope':'calibration selected-candidate scores only; no GT/PQ reconstruction claim'};(a.run/'independent_score_audit.json').write_text(json.dumps(out,indent=2));np.savetxt(a.run/'independent_score_scatter.csv',np.asarray(scatter),delimiter=',',header='exact_squared_l2,approx_squared_l2',comments='');print(json.dumps(out))
# Standalone SVG written without plotting dependencies; actual remote data only.
x=np.asarray(scatter);lo=float(x.min());hi=float(x.max());sx=60+(x[:,0]-lo)/(hi-lo)*600;sy=650-(x[:,1]-lo)/(hi-lo)*600
parts=['<svg xmlns="http://www.w3.org/2000/svg" width="750" height="720"><rect width="100%" height="100%" fill="white"/><text x="60" y="25">IVF selected candidates: approximate vs exact L2</text><path d="M60 50 V650 H660" fill="none" stroke="black"/><path d="M60 650 L660 50" stroke="gray" stroke-dasharray="4 4"/>']
parts += [f'<circle cx="{u:.2f}" cy="{v:.2f}" r="1" fill="#2563eb" opacity=".2"/>' for u,v in zip(sx,sy)]
parts += [f'<text x="60" y="675">{lo:.3f}</text><text x="620" y="675">{hi:.3f}</text><text x="290" y="700">Exact squared L2</text><text x="5" y="45">Approx.</text></svg>'];(a.run/'independent_score_scatter.svg').write_text(''.join(parts))
