"""Paired score and command charges. Local times are not H200 results."""
from collections import defaultdict
from statistics import median, fmean
from summarize import E,rows,save
from calibrate import readings
from replay import frozen

def main():
    totals=defaultdict(int)
    for r in rows(frozen(E/'results/gpu-cut-001','timings.csv')):
        if int(r['trial'])<0:continue
        key=tuple(int(r[k]) for k in ('cut','rep','batch','trial'))
        totals[key]+=sum(int(r[k]) for k in ['front_ns','publish_ns','drain_ns','slot_ns'])
    scores=readings()
    pairs=[];means=[]
    for cut in (524288,458752,393216,327680):
        sample=[]
        for r in (0,1):
            for b in range(16):
                def ms(c,busy):
                    return sum(scores[c,r,b,j,busy] for j in (0,1))
                cost=[(totals[cut,r,b,t]-totals[524288,r,b,t])*14.56128/67/1000 for t in range(8)]
                sample.append(dict(cut=cut,rep=r,batch=b,control_delta_us=median(cost),
                    free_ms=ms(cut,0),busy_ms=ms(cut,1),free_ratio=ms(cut,0)/ms(524288,0),
                    busy_ratio=ms(cut,1)/ms(524288,1)))
        pairs.extend(sample)
        def take(k):return [x[k] for x in sample]
        means.append(dict(cut=cut,mean_delta_us=fmean(take('control_delta_us')),
             worst_delta_us=max(take('control_delta_us')),free_ms=fmean(take('free_ms')),
             busy_ms=fmean(take('busy_ms')),free_ratio_min=min(take('free_ratio')),
             free_ratio_median=median(take('free_ratio')),free_ratio_max=max(take('free_ratio')),
             one_sided_multiplier=fmean(max(1,x) for x in take('free_ratio'))))
    save(E/'analysis/gpu-pairs.csv',pairs)
    save(E/'analysis/gpu-cost.csv',means)
    print(*means,sep='\n')
if __name__=='__main__':main()
