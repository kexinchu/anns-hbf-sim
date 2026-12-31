"""T119. Independent 1-us timeline of the fixed work and legal handoff boundaries."""
from functools import lru_cache
from audit_inputs import X, NT, ND, US, HZ, np, WHOLE

@lru_cache(None)
def plan(policy, work, grain):
    """Return (net work before the next gap, requires suspension) including the tail.

    Mark illegal split points on an integer-us ruler instead of mutating a
    page/program/erase state machine. Position x means x us of work is done.
    """
    if policy=='off':
        assert work==grain==0
        return ()
    p,e = {20920:(50,3000),31720:(100,1000)}[work]
    width=20+p
    assert 256*width+e==work
    if policy=='whole':return ((work,False),)
    if policy=='page':
        pos=list(range(0,256,grain))
        return tuple((min(grain,256-i)*width,False) for i in pos)+((e,False),)
    assert policy in ('program','suspend') and grain>=20
    erasing=256*width
    end=erasing if policy=='program' else work
    out=[]
    lo=0
    while lo<end:
        hi=min(end,lo+grain)
        pageoffset=hi%width
        if hi<erasing and 0<pageoffset<20:
            hi-=pageoffset
        assert hi>lo
        mid_program=hi<erasing and hi%width>20
        mid_erase=erasing<hi<work
        out.append((hi-lo,mid_program or mid_erase))
        lo=hi
    if policy=='program':out.append((e,False))
    assert sum(t for t,_ in out)==work and not out[-1][1]
    return tuple(out)


@lru_cache(None)
def ceiling(policy,work,grain,gap,fee):
    steps=plan(policy,work,grain)
    n=max(0,len(steps)-1)
    nsave=sum(blocked for _,blocked in steps)
    return n,nsave,work+n*gap+2*fee*nsave


def virtual_load(hist, qps, duration_us):
    total=hist.sum(0).reshape(-1,NT).sum(0)
    hot=max(int(total[d::ND].sum()) for d in range(ND))
    return float(duration_us*hot/X*qps/2048/1e6)


def audit_work(key, events, trigger_map, starts, ends):
    policy,work,grain,gap,fee,seed,nb=key
    max_w,max_p,max_us=ceiling(*key[:5])
    assert len(events)==len(trigger_map)
    left=trigger_map.copy()
    free=[0]*ND
    stamp=-1
    for r in events:
        batch,idx,page,blk,die,t,a,z,w,p = (
            int(r[f]) for f in ('batch','idx','page','block','die','trigger_tick',
                                'start_tick','finish_tick','windows','pauses'))
        assert left.pop((batch,idx))==(page,blk,die)
        assert stamp<=t and starts[batch]+20*US<=t<ends[batch]
        stamp=t
        assert 0<=p<=min(max_p,w) and w<=max_w
        assert w-p<=max_w-max_p
        assert z-a==(work+w*gap+2*p*fee)*US
        assert z-a<=max_us*US
        assert max(t,free[die])<=a<=max(t+20*US,free[die])
        free[die]=z
    assert not left
    return free


def debt(events,tick):
    """Count jobs actually released by tick and still owed at it."""
    active=queued=done=total=0
    for r in events:
        t,a,z=map(int,(r['trigger_tick'],r['start_tick'],r['finish_tick']))
        if t>tick:break
        total+=1
        if z<=tick:done+=1
        elif a>tick:queued+=1
        else:active+=1
    assert 0<=active<=ND
    assert total-done==active+queued
    return (total,done,active,queued)
