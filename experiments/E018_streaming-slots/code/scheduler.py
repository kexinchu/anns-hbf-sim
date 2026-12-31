"""Credit-controlled FIFO slabs, one stream of GPU work and a separate HBF pipe."""
from collections import deque
import numpy as np

columns='row segment admit front_start front_done lease_time media_start media_done score_start core_start core_end release idle credit_stall contention reserved_pages pages records lease_pages free_ms busy_ms prep_ms list_ms top_ms release_ms extra_core_ms'.split()

def complete(start,free,busy,pending):
    # Each pending descriptor knows precisely when its bytes write to HBM.
    # Integrate work at 1/free in gaps and 1/busy during the writes.
    if busy<=free:return start+free
    end=start+free
    loss=1-free/busy
    for k,j,u,v,lease,used,stall,s in pending:
        if v<=start:continue
        if u>=end:break
        prefix=s.io.occupied(start-u)
        bound=end+loss*(s.io.occupied(v-u+1e-9)-prefix)
        if bound>=v:end=bound
        else:
            left,right=end,bound
            for _ in range(25):
                mid=(left+right)*.5
                if mid>=end+loss*(s.io.occupied(mid-u)-prefix):right=mid
                else:left=mid
            end=(left+right)*.5
            break
    return end

def simulate(batches,w,capacity,partitioned=False):
    n=len(batches)
    holding=[0]*n
    limit=capacity//w if partitioned else capacity
    adm=[0.]*n;fs=[0.]*n;fe=[0.]*n
    issued=finished=used=0
    tail=now=0.
    pending=deque()
    queued=deque()
    out=[]
    control=.010 if w>1 else 0.
    while finished<n:
        # Allocate on issue, return strictly after the corresponding merge and fence.
        while (queued and used+queued[0][2].lease<=capacity and
               holding[queued[0][0]]+queued[0][2].lease<=limit):
            k,j,s=queued.popleft()
            used+=s.lease
            holding[k]+=s.lease
            u=max(now,tail)
            stall=u-max(tail,fe[k])
            assert stall>=-1e-9
            tail=u+s.io.ms
            pending.append((k,j,u,tail,now,used,max(0.,stall),s))
        # Same ready-first rule as E017, now applied at slab boundaries.
        if issued<min(n,finished+w) and (not pending or pending[0][3]>now):
            k=issued;issued+=1
            assert adm[k]<=now
            fs[k]=now
            now+=batches[k].front+control
            fe[k]=now
            queued.extend((k,j,s) for j,s in enumerate(batches[k].pieces))
            continue
        assert pending,('deadlock',capacity,used,finished,issued)
        k,j,u,v,lease,high,stall,s=pending.popleft()
        assert k==finished
        start=max(now,v);idle=start-now
        c=start+s.cq
        d=complete(c,s.free,s.busy,pending)
        assert c+s.free-1e-8<=d<=c+s.busy+1e-8
        now=d+s.tail
        used-=s.lease
        holding[k]-=s.lease
        out.append((batches[k].row,j,adm[k],fs[k],fe[k],lease,u,v,start,c,d,now,
                    idle,stall,max(0.,d-c-s.free),high,s.io.n,s.records,s.lease,s.free,s.busy,
                    batches[k].prep if j==0 else 0.,s.extra_list,s.extra_top,s.release,s.extra_core))
        if j+1==len(batches[k].pieces):
            if k+w<n:adm[k+w]=now
            finished+=1
    assert used==0 and not any(holding) and not pending and not queued
    return np.asarray(out)

def reduce(a,cost,ids,d,w,cap):
    first=a[:,1]==0
    last=np.r_[first[1:],True]
    x=a[first]
    assert np.array_equal(x[:,0],ids)
    assert (a[:,15]<=cap).all() and np.all(a[:,5]>=a[:,4])
    assert np.all(a[1:,6]>=a[:-1,7]-1e-9)
    assert np.array_equal(x[:,2],np.r_[np.zeros(min(len(x),w)),a[last,11][:-w]])
    assert int(a[:,16].sum())==d[ids,13].sum() and int(a[:,17].sum())==d[ids,15].sum()
    lat=np.repeat(a[last,11]-x[:,2],d[ids,2].astype(int))
    assert len(lat)==1024
    ms=a[-1,11]
    front=(x[:,4]-x[:,3]).sum()
    post=(a[:,11]-a[:,8]).sum()
    assert abs(front+post+a[:,12].sum()-ms)<1.e-6
    assert abs(ms-cost[ids,:4].sum()-len(ids)*.010*(w>1)-a[:,21:].sum()-a[:,12].sum()-a[:,14].sum())<1.e-6
    return lat,ms

def evaluate(groups,ids,d,p,w,cap,partitioned=False):
    tt=tuple(simulate(a,w,cap,partitioned) for a in groups)
    cc=[reduce(a,p,i,d,w,cap) for a,i in zip(tt,ids)]
    lat=np.concatenate([x[0] for x in cc])
    t0,t1=[x[1] for x in cc]
    dt=t0+t1
    a=np.concatenate(tt)
    first=a[:,1]==0
    n=ids.size
    peak=int(a[:,15].max())
    service=(a[:,7]-a[:,6]).sum()
    assert service+a[:,13].sum()<=dt+1e-6
    metrics=dict(qps=2048000/dt,mean_ms=lat.mean(),p99_ms=np.percentile(lat,99),
        useful_gbs=d[ids,21].sum()*1024/dt/1e6,wire_gbs=d[ids,13].sum()*4096/dt/1e6,
        qps0=1024000/t0,qps1=1024000/t1,mean0=cc[0][0].mean(),mean1=cc[1][0].mean(),
        peak_used_mib=peak/256,slabs_per_batch=len(a)/n,media_ms=service/n,
        stall_ms=a[:,13].sum()/n,idle_ms=a[:,12].sum()/n,contention_ms=a[:,14].sum()/n,
        front_ms=(a[first,4]-a[first,3]).sum()/n,post_ms=(a[:,11]-a[:,8]).sum()/n,
        overhead_ms=a[:,21:].sum()/n,prep_ms=a[:,21].sum()/n,list_ms=a[:,22].sum()/n,
        top_ms=a[:,23].sum()/n,release_ms=a[:,24].sum()/n,extra_core_ms=a[:,25].sum()/n,
        base_ms=p[ids,:4].sum()/n+.010*(w>1),service_pct=service*100/dt,
        idle_pct=100*a[:,12].sum()/dt,contention_pct=100*a[:,14].sum()/dt,
        total_ms=dt,queries=2048,batches=n)
    return metrics,a
