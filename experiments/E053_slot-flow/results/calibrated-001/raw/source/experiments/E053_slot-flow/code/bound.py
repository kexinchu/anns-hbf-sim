"""Optimistic roof for the existing single-GPU stream, two pending batches, fixed cuts."""
from fractions import Fraction
from pathlib import Path
from summarize import E, USE, T, rows, save

def roof(path,rep,tail):
    f=[{k:int(v) for k,v in r.items()} for r in rows(path/'fees.csv') if int(r['rep'])==rep]
    g=[{k:int(v) for k,v in r.items()} for r in rows(path/f'r{rep}/groups.csv')]
    assert len(f)==len(g)==32
    # Units are ticks (one third ps). At 3 TB/s each byte takes one tick.
    receive=sum(x['pages'] for x in f)*4096
    nominal=sum(x['front_ticks']+x['pre_ticks']+x['post_ticks'] for x in f)
    base=sum(x['free_ticks'] for x in f)
    # No write is possible during the first front. The optional tighter bound
    # also excludes final pre/post, but only for the in-order drain used here.
    dry=f[0]['front_ticks']
    if tail:
        assert g[-1]['start']>=max(x['ready'] for x in g)
        dry+=f[-1]['pre_ticks']+f[-1]['post_ticks']
    wait0=max(0,f[0]['pages']*4096-f[2]['front_ticks'])
    assert g[0]['wait']>=wait0
    need=max(0,receive-nominal+dry-wait0)
    costs=[]
    for price,a in zip(f,g):
        busy,free=price['busy_ticks'],price['free_ticks']
        assert 0<free<=busy and 0<=a['overlap']<=busy+1
        loss=Fraction(busy-free,busy)
        assert abs(Fraction(a['done']-a['core']-free)-loss*a['overlap'])<=1
        costs.append((loss,busy+1))
    actual_gap=sum(x['wait'] for x in g)
    assert sum(x['overlap'] for x in g)>=max(0,receive-nominal+dry-actual_gap)
    # This fractional relaxation may assign writes to a group before they could
    # physically arrive. That can only reduce the modelled loss. No lambda >= 1,
    # so additional idle time can save strictly less than its own cost.
    left=need; charge=Fraction(0)
    for loss,cap in sorted(costs):
        amount=min(left,cap)
        charge+=loss*amount
        left-=amount
    assert not left
    # One tick per group allows the C++ rounded stretch (and binary rounding).
    wall=int(nominal+base+wait0+charge)-len(costs)
    assert wall<=g[-1]['end']
    return dict(name=path.name,tail=tail,rep=rep,nominal=nominal,base=base,receive=receive,
                dry=dry,wait_floor=wait0,required_overlap=need,cost_floor=int(charge)-len(costs),
                ticks_floor=wall,cycle_us_floor=wall/16/T,useful_GBs_ceiling=USE*3000/wall,
                qps_ceiling=1024*3e12/wall)

def main():
    details=[]; totals=[]
    for row in rows(E/'analysis/main.csv'):
        path=E/'results'/row['run']/'raw'/row['name']
        for tail in (0,1):
            sample=[roof(path,rep,tail) for rep in (0,1)]
            details.extend(sample)
            ticks=sum(q['ticks_floor'] for q in sample)
            totals.append(dict(name=path.name,tail=tail,cycle_us_floor=ticks/32/T,
                               useful_GBs_ceiling=USE*2*3000/ticks,qps_ceiling=2048*3e12/ticks))
    save(E/'analysis/bound.csv',totals)
    save(E/'analysis/bound-passes.csv',details)
    for t in totals:
        if t['name']=='early384':print(t)
if __name__=='__main__':main()
