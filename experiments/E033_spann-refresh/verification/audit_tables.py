"""Reconstruct display tables from the completed batches and timer events."""
from audit import E, D, csv, np, rows, HZ, check
from audit_runs import RUNS, SENSE, get_tick, key
from collections import defaultdict

A=E/'analysis'


def table(name):
    with (A/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def coverage():
    ids=np.memmap(D/'old.pages.i32','<i4','r')
    cuts=np.load(D/'trace.npz')['cuts']
    rows=table('coverage')
    assert len(rows)==64
    bounds=[]
    for i,r in enumerate(rows):
        b,j=divmod(i,2)
        lo=cuts[b]+j*524288
        u=ids[lo:min(lo+524288,cuts[b+1])]%20000
        dist=np.bincount(u,minlength=20000)
        by_domain=np.pad(dist,(0,32)).reshape(-1,64).sum(axis=0)
        assert dist.min()>0
        check(r,batch=b,slab=j,pages=len(u),units=20000,domains=64,
              min_reads_per_domain=min(by_domain),max_reads_per_domain=max(by_domain))
        bounds.append((dist.min(),dist.max(),by_domain.min(),by_domain.max()))
    print('PASS 64 scoring slabs, min and max page counts per unit/domain',np.min(bounds,0),np.max(bounds,0))


def reconstruct(selected, batches, events, domains):
    sizes,wait,hold,lat,q,first,last,qs,ends,evcounts,tagged,dies,multi=[],[],[],[],[],[],[],[],[],[],[],[],[]
    for k in selected:
        b=batches[k]
        e=events[k]
        finished=np.array([get_tick(t['finish_ms']) for t in b])
        enqueue=np.array([get_tick(t['arrival_ms']) for t in b])
        start=np.array([get_tick(t['admit_ms']) for t in b])
        a=finished-enqueue
        lat.extend(a)
        queue=start-enqueue
        q.extend(queue)
        first.extend(queue[:len(queue)//4])
        last.extend(queue[3*len(queue)//4:])
        wait.extend(float(t['wait_us']) for t in b)
        hold.extend(float(t['hbm_us']) for t in b)
        sizes.append(len(b)*64)
        ends.append(finished[-1])
        qs.append(64000*len(b)*HZ/finished[-1])
        evcounts.append(len(e))
        tagged.append(len({int(t['batch']) for t in e}))
        for t in e:
            d=int(t['start_tick'])
            dies.append(max(0,min(finished[-1],int(t['end_tick']))-d))
            multi.append(d-int(t['threshold_tick'])>SENSE)
    n=sum(sizes)
    # One latency per batch with weight 64. Use sorted ranks without expanding samples.
    def rank(v):
        i,j=divmod((n-1)*v,100)
        ordered=sorted(lat)
        return ((100-j)*int(ordered[i//64])+j*int(ordered[(i+1)//64]))/(100*HZ)
    return dict(seeds=len(selected),queries=n,triggers=sum(evcounts),trigger_per_batch=sum(evcounts)/len(lat),
                trigger_batch_pct=100*sum(tagged)/len(lat),die_write_pct=100*sum(dies)/(domains*sum(ends)),
                qps=1000*n*HZ/sum(ends),qps_low=min(qs),qps_high=max(qs),mean_ms=np.mean(lat)/HZ,p50_ms=rank(50),
                p99_ms=rank(99),max_ms=max(lat)/HZ,gt10_pct=100*np.mean(np.array(lat)>10*HZ),
                queue_ms=np.mean(q)/HZ,service_ms=np.mean(np.subtract(lat,q))/HZ,first_queue_ms=np.mean(first)/HZ,
                last_queue_ms=np.mean(last)/HZ,exposed_us=np.mean(wait),hbm_us=np.mean(hold),
                cycle_us=sum(ends)/(HZ/1000)/len(lat),multi_due=sum(multi))


def verify(names):
    batches=defaultdict(list)
    events=defaultdict(list)
    for run in RUNS:
        if run=='open-001' and 'open' not in names:continue
        for d,name in [(batches,'batches'),(events,'events')]:
            for r in rows(E/'results'/run/'raw'/(name+'.csv')):
                if run=='check-001' and r['case']!='off':continue
                d[key(r)].append(r)
    for name in names:
        data=table(name)
        assert len(data)=={'open':12,'closed':13,'scope':6,'threshold':6}[name]
        found=set()
        for r in data:
            tag=tuple(int(r[f]) for f in ('X','us','rate','domains'))
            assert tag not in found
            found.add(tag)
            x,us,rate,nd=tag
            match=[k for k in batches if k[2:]==tag and (name not in ('scope','threshold') or k[1]<=3304)]
            assert name=='open' or not rate
            assert name!='open' or rate
            assert len(match)==(1 if not x else (2 if rate else (8 if name=='closed' else 4)))
            ref=('open' if rate else 'off',0,0,0,rate,64)
            base=reconstruct([ref],batches,events,64)
            stats=reconstruct(match,batches,events,nd)
            stats['qps_change_pct']=100*(stats['qps']-base['qps'])/base['qps']
            for f in ('mean_ms','p99_ms','cycle_us'):
                stats['delta_'+f]=stats[f]-base[f]
            check(r,**stats)
            assert len(stats)+4==len(r)
        print('PASS',name,len(data),'rows, all fields')


if __name__=='__main__':
    import sys
    coverage()
    verify(sys.argv[1:] or ('closed','scope','threshold','open'))
