"""T231. Check permissions, clocks and slot reuse from archived grouped records."""
from price62 import charge,roof
from base62 import *
from bisect import bisect_left,bisect_right
from lifetime56 import clock,summary

def windows(g,f,sched):
    batches=[x for x in g if not x["group"]]
    def front(i):
        x=batches[i]
        return ("front",i,0,x["front"],x["publish"])
    yield front(0)
    yield front(1)
    for i,(x,v) in enumerate(zip(g,f,strict=True)):
        b,j=x["batch"],x["group"]
        assert x["core"]==x["start"]+v["pre_ticks"]+sched
        a=x["start"]
        yield "wait",b,j,a-x["wait"],a
        yield "pre",b,j,a,a+v["pre_ticks"]
        yield "fee",b,j,x["core"]-sched,x["core"]
        yield "score",b,j,x["core"],x["done"]
        yield "post",b,j,x["done"],x["end"]
        if i+1<len(g) and g[i+1]["batch"]!=b and b+2<16:yield front(b+2)

def parse(c):
    return [{key:(x if key in ("phase","ack_sha256") else int(x)) for key,x in row.items()} for row in read(c)]

def states(here,g,f,stats,lead,mode,low,high,sched):
    ng=len(g)
    groups=parse(here/"grants.csv")
    caps=ints(here/"caps.csv")
    phases=parse(here/"phase.csv")
    assert len(groups)==ng and len(caps)==len(phases)==16+ng*5
    starts=[x["offset"] for x in g]
    ends=[x["offset"]+x["pages"] for x in g]
    pub=[x["publish"] for x in g if not x["group"]]
    batch_start=[i for i,x in enumerate(g) if not x["group"]]+[ng]
    # No endpoint needs the not-yet-published batch size to compute its cap.
    # A grant is a depth permission. Its time cannot release a group before routing.
    issued=acked=now=rx=cap=consumed=published=0
    grants=[None]*ng
    max_frontier=0
    result=Counter()
    current=0
    observed=[]
    def update(cap,t,opened):
        nonlocal current
        upto=min(ng,consumed+cap)
        for i in range(max(opened,min(current,upto)),max(current,upto)):
            grants[i]=t if i<upto else None
        current=upto
    # Bound the CQ prefix by all completed and untouched groups at each boundary.
    bounded=[]
    for i,(x,d) in enumerate(zip(g,groups,strict=True)):
        assert d["epoch"]==i+1 and d["last_ack"]==x["ready"]
        assert x["first"]+6_000_000+4096<=d["first_ack"]<=x["ready"]-(x["pages"]-1)*4096
        assert x["last"]+6_000_000+4096<=x["ready"] and x["first"]>=x["visible"]
        assert len(d["ack_sha256"])==64
        bounded.extend(((d["first_ack"],1,x["pages"]-1),(d["last_ack"],x["pages"]-1,1)))
    bounded.sort()
    idx=amin=amax=0
    for seq,(interval,w,c) in enumerate(zip(windows(g,f,sched),phases,caps,strict=True),1):
        kind,b,j,t,end=interval
        assert t==now<=end and w["seq"]==seq and c["seq"]==seq
        assert (w["phase"],w["batch"],w["group"],w["begin"],w["end"])==interval
        assert (w["issued0"],w["acked0"])==(issued,acked)
        opened=bisect_left(starts,issued)
        active=opened-consumed
        ready=0
        if kind=="pre":
            k=consumed+1
            while k<batch_start[published] and g[k]["ready"]<=now:
                ready+=1
                k+=1
        if mode=="fixed" or kind=="front":cap=lead
        elif kind=="wait" and g[consumed]["ready"]>now:cap=min(8,lead)
        elif kind=="pre":
            protected=mode=="water" and not ready
            if mode.startswith("load"):
                p=g[consumed-1] if consumed else None
                heavy=p is not None and p["end"]<=now and 100*p["overlap"]>=int(mode[4:])*(p["done"]-p["core"])
                protected=not (heavy and ready)
            cap=high if protected else low
        update(cap,now,opened)
        assert 0<cap<=lead and 0<=active<=lead
        d=dict(seq=seq,tick=now,consumed=consumed,published=published,active=active,ready=ready,cap=cap,
               frontier=current,issue=bisect_right(ends,issued),live=issued-acked)
        assert c==d,(seq,kind,c,d)
        sent=w["issued1"]-issued
        got=w["acked1"]-acked
        assert 0<=w["rx"]<=end-now and sent>=0 and got>=0
        assert max(0,got-sent)<=w["late_acks"]<=min(got,issued-acked)
        assert w["live0"]==issued-acked and w["live1"]==w["issued1"]-w["acked1"]
        assert 0<=w["live0"]<=stats["peak_qd"] and 0<=w["live1"]<=stats["peak_qd"]
        if sent:assert (sent-1)*3000<=end-now
        if got:assert (got-1)*4096<=end-now
        if active>cap:result["overcap_windows"]+=1
        rx+=w["rx"]
        issued=w["issued1"]
        acked=w["acked1"]
        assert 0<=rx-acked*4096<4096
        while idx<len(bounded) and bounded[idx][0]<=end:
            amin+=bounded[idx][1]
            amax+=bounded[idx][2]
            idx+=1
        assert amin<=acked<=amax
        after=bisect_left(starts,issued)
        assert issued<=(starts[batch_start[published]] if published<16 else N)
        for i in range(opened,after):
            x=g[i];p=groups[i]
            assert now<=x["first"]<=end and x["batch"]<published and i<current
            assert 1<=i+1-consumed<=cap
            assert p["seq"]==seq and p["active"]==i+1-consumed and p["cap"]==cap
            assert p["grant"]==grants[i] and grants[i]<=x["first"]
            prev=g[i-1]["visible"] if i else 0
            assert x["visible"]==max(prev,x["publish"],grants[i])+f[i]["publish_ticks"]
            if mode=="fixed":assert p["grant"]==(g[i-lead]["end"] if i>=lead else 0)
            observed.append(p["active"])
        if kind=="score":assert w["rx"]==g[consumed]["overlap"]
        if kind=="post":
            assert g[consumed]["live"]==issued-acked and g[consumed]["slots"]==after-consumed
            consumed+=1
            update(cap,end,after)
        if kind=="front":
            assert b==published and pub[b]==end
            published+=1
            max_frontier=max(max_frontier,batch_start[published]-consumed)
        result["time_"+kind]+=end-now
        result["rx_"+kind]+=w["rx"]
        result["late_"+kind]+=w["late_acks"]
        result["issued_"+kind]+=sent
        now=end
    assert (issued,acked,consumed,published,idx)==(N,N,ng,16,2*ng)
    assert len(observed)==ng and max(observed)==stats["peak_slots"]<=lead
    assert rx==N*4096 and now==stats["wall_ticks"]
    proof=read(here/"proof.csv")
    assert len(proof)==1 and int(proof[0]["peak_unscored"])==max_frontier
    for s in ("ack","send_dt","ack_dt","sq"):assert len(proof[0][s])==64
    result.update(stages=len(phases),decisions=len(caps),peak_unscored=max_frontier,groups=ng)
    return result

def bells(path,g):
    # All initial doorbells are checked. Intervening pages are covered by
    # the launch/credit/ACK assertions and the digest in the recorded driver.
    n=prev=0
    with path.open() as src:
        rows=csv.reader(src)
        assert next(rows)==["epoch","first_ordinal","count","visible_ticks","consume_ticks"]
        for i,x in enumerate(g):
            for pos in range(0,x["pages"],256):
                epoch,a,count,visible,when=map(int,next(rows))
                assert (epoch,a,count)==(i+1,x["offset"]+pos,min(256,x["pages"]-pos))
                assert visible==x["visible"]<=when and (pos or when==x["first"])
                assert when>=prev+3000
                prev=when+(count-1)*3000
                n+=1
            assert prev<=x["last"]
            prev=x["last"]
        assert next(rows,None) is None
    return n
