"""T195. Derive the timing tables and obtain the bandwidth bound via the LP dual."""
import csv
import math
import sys
from collections import Counter, defaultdict
from statistics import median, mean
from fractions import Fraction
from inputs import TPS, N, USE, E, ints, load
from audit import group_clock


def rows(key):
    with (E/f'analysis/{key}.csv').open() as f:
        return list(csv.DictReader(f))


def same(record,expected):
    for k,v in expected.items():
        if isinstance(v,(float,int)) and not isinstance(v,bool):
            assert math.isclose(float(record[k]),v,rel_tol=1e-11,abs_tol=1e-8),(record,k,v)
        else:
            assert record[k]==str(v),(record,k,v)


def dual(f,g,tail):
    # min(L + sum_i lambda_i x_i) with L >= W0, 0 <= x_i <= B_i+1 and
    # L + sum_i x_i >= a. Maximize an exact rational lower bound over the
    # breakpoints of the dual multiplier, without a greedy allocation.
    n=sum(v[k] for k in ['front_ticks','pre_ticks','post_ticks'] for v in f)
    free=sum(v['free_ticks'] for v in f)
    dry=f[0]['front_ticks']
    assert g[0]['first']>=dry and g[-1]['start']>=max(v['ready'] for v in g)
    if tail:
        dry+=f[-1]['pre_ticks']+f[-1]['post_ticks']
    w0=max(0,4096*f[0]['pages']-f[2]['front_ticks'])
    assert g[0]['wait']>=w0
    a=N*4096-n+dry
    penalties=[(1-Fraction(v['free_ticks'],v['busy_ticks']),v['busy_ticks']+1) for v in f]
    assert all(0<=k<1 and 0<=x['overlap']<=b for (k,b),x in zip(penalties,g))
    actual_wait=sum(v['wait'] for v in g)
    assert actual_wait+sum(v['overlap'] for v in g)>=a
    def dual_cost(p):
        return p*a+(1-p)*w0-sum((p-k)*b for k,b in penalties if p>k)
    best=max(dual_cost(p) for p in {Fraction(0),Fraction(1),*(k for k,_ in penalties)})
    wall=n+free+math.floor(best)-len(f)
    assert wall<=g[-1]['end']
    return dict(ticks_floor=wall,nominal=n,base=free,dry=dry,wait_floor=w0,receive=N*4096,
                required_overlap=max(0,a-w0),cost_floor=wall-free-n-w0,**ceiling(wall,1))


def ceiling(ticks,reps):
    return dict(cycle_us_floor=ticks/3e6/(16*reps),useful_GBs_ceiling=USE*3000*reps/ticks,
                qps_ceiling=1024*TPS*reps/ticks)


def compare_case(group,m,lat,base):
    w=m['wall']
    passes=m['batches']//16
    n=m['batches']
    through=1024*TPS*passes/w
    d=dict(qps=through,mean_ms=1000*sum(lat)/n/TPS,p99_ms=max(lat)*1000/TPS,
        useful_GBs=USE*3000*passes/w,wire_GBs=N*4096*3000*passes/w,
        any_pct=100*m['wire']/w,channel_pct=100*m['channels']/16/w,
        delayed_front=m['delays']/passes,cycle_us=w/3e6/n)
    d.update({k+'_us':m[v]/3e6/n for k,v in zip(
        ['slot','front_gap','issue','startup','drain','within','route','base','control','wait','contention'],
        ['slot','front_gap','issue','startup','drain','within','front','free','control','wait','contention'])})
    if passes==2:
        d.update({f'vs_{name}_pct':100*(through/q-1) for name,q in base.items()})
    same(group,d)


def gpu_tables():
    # Check the de-duplicated paired accounting against raw wall markers and
    # scoring samples. Relate to the coordinator's command-only projection.
    ctl=Counter()
    for a in ints(E/'results/gpu-cut-001/raw/timings.csv'):
        if a['trial']<0: continue
        k=tuple(a[n] for n in ['cut','rep','batch','trial'])
        ctl[k]+=sum(a[n] for n in ('front_ns','publish_ns','drain_ns','slot_ns'))
    cuda=defaultdict(list)
    with (E/'results/score-003/raw/scores.csv').open() as fp:
        for a in csv.DictReader(fp):
            k=tuple(int(a[n]) for n in ['cut','rep','batch','busy','group'])
            cuda[k].append(float(a['cuda_ms']))
    assert len(ctl)==4*32*8 and len(cuda)==4*32*2*2
    point={(int(x['cut']),int(x['rep']),int(x['batch'])):x for x in rows('gpu-pairs')}
    summ={int(x['cut']):x for x in rows('gpu-cost')}
    assert len(point)==128 and len(summ)==4
    for c,a in summ.items():
        pairs=[]
        for k in range(32):
            r,b=divmod(k,16)
            def score(c,m):
                return sum(median(cuda[c,r,b,m,j]) for j in (0,1))
            fee=median([ctl[c,r,b,t]-ctl[524288,r,b,t] for t in range(8)])*14.56128/67000
            d=dict(control_delta_us=fee,free_ms=score(c,0),busy_ms=score(c,1),
                   free_ratio=score(c,0)/score(524288,0),busy_ratio=score(c,1)/score(524288,1))
            same(point[c,r,b],d)
            pairs.append(d)
        unscaled=[d['free_ratio'] for d in pairs]
        same(a,dict(mean_delta_us=mean(x['control_delta_us'] for x in pairs),
             worst_delta_us=max(x['control_delta_us'] for x in pairs),
             free_ms=mean(x['free_ms'] for x in pairs),busy_ms=mean(x['busy_ms'] for x in pairs),
             free_ratio_min=min(unscaled),free_ratio_median=median(unscaled),
             free_ratio_max=max(unscaled),one_sided_multiplier=mean(max(x,1) for x in unscaled)))
    print("PASS 128 paired GPU rows, 4 aggregate rows")


def manifest():
    provenance={x['run']:x for x in rows('runs')}
    runs={p.parent.name:p for p in (E/'results').glob('*/run.json')}
    assert set(provenance)==set(runs)
    found=set()
    for name,path in runs.items():
        rec=load(path)
        assert rec['status'] in ('completed','failed')
        same(provenance[name],dict(command=rec['command'],status=rec['status'],exit_code=rec['exit_code']))
        if rec['status']=='completed':
            found.update((name,x.parent.name) for x in (path.parent/'raw').glob('*/config.json'))
        else:
            assert rec['exit_code'] and (path.parent/'raw/console.log').read_text().strip()
    assert found=={(x['run'],x['name']) for x in rows('main')}
    print("PASS",len(runs),"archived run records, including excluded failures")


def audit_tables():
    index=rows('main')
    allcases={x['name']:x for x in index}
    assert len(index)==len(allcases)
    base={k:float(allcases[k]['qps']) for k in ('fp32','gemm')}
    by_pass={(x['name'],int(x['rep'])):x for x in rows('passes')}
    detail={(x['case'],int(x['rep']),int(x['batch']),int(x['group'])):x for x in rows('gaps')}
    ceilings={(x['name'],int(x['tail'])):x for x in rows('bound')}
    bounds={(x['name'],int(x['tail']),int(x['rep'])):x for x in rows('bound-passes')}
    assert len(by_pass)==len(ceilings)==len(index)*2 and len(bounds)==len(index)*4
    assert len(detail)==len(index)*64
    for name,x in allcases.items():
        path=E/'results'/x['run']/'raw'/name
        cfg=load(path/'config.json')
        same(x,{k:cfg[k] for k in ('name','route','cut','tax_us')})
        total=Counter()
        responses=[]
        floors=Counter()
        for r in (0,1):
            f=ints(path/'fees.csv')[r*32:r*32+32]
            g=ints(path/f'r{r}/groups.csv')
            st=load(path/f'r{r}/stats.json')
            m,lat=group_clock(g,f,st)
            m.update(startup=g[0]['first'],drain=m['wall']-max(v['ready'] for v in g),
                     channels=3*st['link_busy_ps'],control=m['pre']+m['post'],within=m['windows']-m['wire'])
            for i,v in enumerate(g):
                right=max([past['ready'] for past in g[:i]],default=v['first'])
                pre=max(0,v['publish']-right)
                delay=v['front']-v['admit'] if i>=4 and i%2==0 else 0
                no_slot=max(0,g[i-2]['end']-max(v['publish'],right)) if i>=2 else 0
                issue=max(0,v['first']-right)-pre-no_slot
                assert issue>=0
                m.update(front_gap=pre,issue=issue,delays=int(delay>0))
                same(detail[name,r,i//2,i%2],dict(slot_us=no_slot/3e6,front_gap_us=pre/3e6,
                     prep_delay_us=delay/3e6,issue_gap_us=issue/3e6,wait_us=v['wait']/3e6,
                     contention_us=(v['done']-v['core']-f[i]['free_ticks'])/3e6,delayed_front=delay>0))
            assert sum(m[k] for k in ('slot','issue','front_gap','windows','startup','drain'))==m['wall']
            for t in (0,1):
                metrics=dual(f,g,t)
                same(bounds[name,t,r],metrics)
                floors[t]+=metrics['ticks_floor']
            compare_case(by_pass[name,r],m,lat,base)
            responses.extend(lat)
            total.update(m)
        compare_case(x,total,responses,base)
        for t in (0,1):
            same(ceilings[name,t],ceiling(floors[t],2))
        print(name,'dual GB/s upper bounds',*[round(2*USE*3000/floors[t],6) for t in (0,1)])
    print('PASS',len(index),'main rows,',len(by_pass),'passes,',len(detail),'group rows,',len(bounds),'per-pass bounds and',len(ceilings),'pooled bounds')


if __name__=='__main__':
    assert __debug__
    gpu_tables()
    audit_tables()
    if sys.argv[1:]==["--final"]:
        manifest()
