"""T061 absolute same-device contrasts and dependence-aware timing diagnostics.

Quantiles are over matched batch medians, not independent replicate intervals.
"""
from reference import *
from collections import defaultdict
from statistics import median
def timing(run):
    label=run
    run,_,later=run.partition(':')
    folder=E/'results'/run/'raw'
    fronts=rows(guard(folder/'front.csv'));scores=rows(guard(folder/'score.csv'))
    fronts=[x for x in fronts if (int(x['trial'])>=7)==bool(later)]
    scores=[x for x in scores if (int(x['trial'])>=7)==bool(later)]
    modes=sorted({r['mode'] for r in scores})
    values=defaultdict(list)
    for r in fronts:
        for k in ('graph_ms','wall_ms'):
            values[int(r['i']),r['mode'],0,k[:-3]+'_'+r['path']].append(float(r[k]))
    for r in scores:
        for k in ['prep','prep_wall','cold','hot','list','merge','release','tiles']:
            j=int(r['j'])
            if k.startswith('prep') and j==1: continue
            values[int(r['i']),r['mode'],j,k].append(float(r[k if k=='tiles' else k+'_ms']))
    assert all(len(x)==7 for x in values.values())
    def metric(mode,key):
        ns=2 if key in ('cold','hot','list','merge','release','tiles') else 1
        return np.array([sum(median(values[i,mode,j,key]) for j in range(ns)) for i in ix])
    for mode in modes:
        if mode=='base':continue
        for k in ('graph_full','graph_span','wall_full','wall_span','prep','prep_wall','hot','cold','list','merge','release','tiles'):
            x=metric('base',k);y=metric(mode,k)
            t=1000 if k!='tiles' else 1
            d=(y-x)*t
            yield dict(run=label,variant=mode,metric=k,base_us_or_tiles=t*x.mean(),new_us_or_tiles=t*y.mean(),
                       change_pct=100*(y.sum()/x.sum()-1),mean_delta=d.mean(),p10_delta=np.percentile(d,10),
                       median_delta=np.median(d),p90_delta=np.percentile(d,90),faster_batches=int((y<x).sum()),
                       first_pass_delta=d[:16].mean(),second_pass_delta=d[16:].mean())
if __name__=='__main__':
    data=[r for run in sys.argv[1:] for r in timing(run)]
    out=csv.DictWriter(sys.stdout,fieldnames=data[0],lineterminator='\n')
    out.writeheader();out.writerows(data)
