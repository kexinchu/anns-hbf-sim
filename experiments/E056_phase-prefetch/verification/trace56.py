"""Recover E056 per-command rate, ACK service, and reservation limits from event stamps."""
import numpy as np
from base56 import E, D, N, TPS, ROOT, RUNS, GIT, load, source, sha, group_map, ints
import csv
from pathlib import Path
from collections import Counter
from functools import lru_cache


@lru_cache(maxsize=None)
def digest(f):
    return sha(f)


def audit_build(run):
    raw=run/"raw"
    metadata=load(source(raw/"build.json"))
    for path,h in metadata["hashes"].items():
        assert digest(path)==h, path
    assert metadata["cmd"][-2:]==["-o",str(raw/"replay")]
    old=D/"results/build-002/raw"
    before=source(old/"driver.cpp").read_text()
    control=source(old/"source/experiments/E054_subslots/code/driver.hpp").read_text()
    current=source(raw/"source/experiments/E056_phase-prefetch/code/driver.hpp").read_text()
    assert before.endswith(control)
    assert source(raw/"driver.cpp").read_text()==before[:-len(control)]+current
    print("PASS",len(metadata["hashes"]),"build hashes, frozen E054 media")


def manifest(run):
    m=load(run/"run.json")
    assert m["experiment_id"]=="E056" and m["run_id"]==run.name
    assert m["working_directory"]==str(ROOT)
    assert m["source_versions"]["git"]==GIT
    assert m["status"] in ("failed","completed")
    assert (m["status"]=="completed")==(m["exit_code"]==0)
    assert m["created_at"]<=m["started_at"]<=m["finished_at"]
    if m["environment"]["resource"]=="gpu":
        assert m["environment"]["processes"]==""
        assert m["environment"]["lock"]==str(ROOT/"build/laion-ivf/scale/data/30m.gpu.lock")
    if m["environment"]["resource"]=="cpu":
        assert m["environment"]["lock"]=="/tmp/anns-hbf-e031-cpu.lock"
    for rel,h in m["raw_sha256"].items():
        assert digest(str(ROOT/rel))==h,rel
    for rel,h in m["source_versions"]["sha256"].items():
        assert digest(str(run/"raw/source"/rel))==h,rel
    print(run.name,m["status"],len(m["raw_sha256"]),"raw hashes,",len(m["source_versions"]["sha256"]),"archived source hashes")
    if run.name.startswith("build-") and (run/"raw/build.json").exists() and m["status"]=="completed":audit_build(run)
    return m


def service(t,acks):
    # ACK sequence is strictly serial. Account for the partially received page at t.
    idx=int(np.searchsorted(acks,t,"right"))
    pending=max(0,t-int(acks[idx])+4096) if idx<len(acks) else 0
    return 4096*idx+pending


def packets(send,acks,ordinal,groups,fees,bells,delay):
    assert len(send)==len(acks)==len(ordinal)==N and len(groups)==len(fees)==48
    assert ordinal.min()==0 and ordinal.max()<N and np.all(np.bincount(ordinal)==1)
    assert np.min(np.diff(send))>=3000 and np.min(np.diff(acks))>=4096
    assert all(g["ready"]<=g["start"] for g in groups)
    assert np.all(acks>=send[ordinal]+6_000_000+4096)
    # Reconstruct the first feasible send for every command. No assumptions
    # about which of the port, rolling QD, or the next doorbell is critical.
    required=np.empty_like(send)
    required[0]=0
    np.add(send[:-1],3000,out=required[1:])
    np.maximum(required[20_000:],acks[:-20_000],out=required[20_000:])
    starts=np.asarray([b["first_ordinal"] for b in bells],dtype=np.int64)
    assert starts[0]==0 and np.array_equal(np.diff(np.r_[starts,N]),[v["count"] for v in bells])
    assert np.array_equal(send[starts],[v["consume_ticks"] for v in bells])
    ready=np.asarray([v["visible_ticks"] for v in bells],dtype=np.int64)
    required[starts]=np.maximum(required[starts],ready)
    gate=send[starts[:-1]]+delay[:-1]*np.diff(starts)
    held=np.maximum(0,gate-required[starts[1:]])
    required[starts[1:]]+=held
    if not np.array_equal(send,required):
        i=int(np.argmax(send!=required))
        raise AssertionError(("earliest legal issue",i,int(required[i]),int(send[i])))
    del required
    ordered=np.empty(N,dtype=np.uint32)
    ordered[ordinal]=np.arange(N,dtype=np.uint32)
    cursor=0
    for g,f in zip(groups,fees):
        n=f["pages"]
        assert cursor==g["offset"] and n==g["pages"]
        assert send[cursor]==g["first"] and send[cursor+n-1]==g["last"]
        assert acks[ordered[cursor:cursor+n].max()]==g["ready"]
        assert service(g["done"],acks)-service(g["core"],acks)==g["overlap"]
        active=np.searchsorted(send,g["end"],"right")-np.searchsorted(acks,g["end"],"right")
        assert active==g["live"],(active,g["live"],g)
        cursor+=n
    assert cursor==N and service(groups[-1]["end"],acks)==4096*N
    return int(held.sum()),int(np.count_nonzero(held))


def verify_phases(phases,g,fees,fee,send,ack,ordinal):
    expected=[]
    def phase(tag,b,j,begin,end):
        expected.append((tag,b,j,begin,end))
    for b in range(16):
        v=g[3*b]
        phase("front",b,0,v["front"],v["publish"])
    for j,(v,f) in enumerate(zip(g,fees)):
        b,m=divmod(j,3)
        phase("wait",b,m,v["start"]-v["wait"],v["start"])
        phase("pre",b,m,v["start"],v["start"]+f["pre_ticks"])
        phase("fee",b,m,v["core"]-fee[j],v["core"])
        phase("score",b,m,v["core"],v["done"])
        phase("post",b,m,v["done"],v["end"])
    # Route batches 0 and 1 first. After the third group in each batch,
    # immediately run the next front admitted under the W2 rule.
    seq=expected[:2]
    for b in range(16):
        seq.extend(expected[16+15*b:31+15*b])
        if b+2<16:seq.append(expected[b+2])
    assert len(seq)==len(phases)==256
    total=Counter()
    now=0
    for i,((kind,b,j,a,z),p) in enumerate(zip(seq,phases)):
        assert kind==p["phase"] and a==now and z>=a
        now=z
        si,sj=np.searchsorted(send,[a,z],side="right")
        ai,aj=np.searchsorted(ack,[a,z],side="right")
        slow=int(np.count_nonzero(ordinal[ai:aj]<si))
        rx=service(z,ack)-service(a,ack)
        computed=dict(seq=i+1,batch=b,group=j,begin=a,end=z,rx=rx,issued0=si,issued1=sj,
                      acked0=ai,acked1=aj,late_acks=slow,live0=si-ai,live1=sj-aj)
        for key,value in computed.items():
            assert int(p[key])==value,(i,kind,key,p[key],value)
        assert 0<=rx<=z-a
        total["rx_"+kind]+=rx
        total["issued_"+kind]+=int(sj-si)
        total["acked_"+kind]+=int(aj-ai)
        total["late_"+kind]+=slow
        total["time_"+kind]+=z-a
    for prefix,goal in (("issued_",N),("acked_",N),("rx_",N*4096),("time_",now)):
        assert sum(v for k,v in total.items() if k.startswith(prefix))==goal
    return total


def decisions(path,dec,phases,g,bells,send,ack,ordinal,mode,period,watermark):
    a=np.loadtxt(path/"decisions.csv",skiprows=1,dtype=np.int64,delimiter=",")
    assert a.shape==(len(bells),11)
    seq,at,n,t,price,nxt,consumed,published,complete,need,live=a.T
    assert np.array_equal(at,[v["first_ordinal"] for v in bells])
    assert np.array_equal(n,[v["count"] for v in bells])
    assert np.array_equal(t,send[at])
    assert np.array_equal(nxt,t+price*n)
    ends=np.array([int(p["end"]) for p in phases])
    phaseidx=np.searchsorted(ends,t,side="left")
    assert np.array_equal(phaseidx+1,seq)
    scoring=np.array([p["phase"]=="score" for p in phases])[phaseidx]
    curr=np.searchsorted([v["end"] for v in g],t,side="left")
    pub=np.searchsorted([v["publish"] for v in g[::3]],t,side="left")
    issue=np.searchsorted([v["offset"] for v in g],at,side="right")-1
    assert np.array_equal(curr,consumed) and np.array_equal(pub,published)
    assert np.all(issue>=curr) and np.all(issue-curr<3) and np.all(issue//3<pub)
    assert np.array_equal(live,at-np.searchsorted(ack,t,side="right"))
    assert live.min()>=0 and live.max()<20_000
    # Look up the *actually* completed pages in the subsequent group at each
    # decision. No predicted completion or final-group labels participate.
    received=np.empty_like(ack)
    received[ordinal]=ack
    target=np.zeros_like(need)
    got=np.zeros_like(need)
    for i,ng in enumerate(g[1:]):
        cansee=scoring & (curr==i) & (pub>(i+1)//3)
        if not cansee.any():continue
        target[cansee]=ng["pages"]
        off=ng["offset"]
        times=np.sort(received[off:off+ng["pages"]],kind="stable")
        got[cansee]=np.searchsorted(times,t[cansee],side="right")
    assert np.array_equal(complete,got) and np.array_equal(need,target)
    if mode=="static":slow=np.ones_like(scoring)
    elif mode=="phase":slow=scoring
    elif mode=="guard":slow=scoring & (target>0) & (100*got>=target*watermark)
    elif mode=="ahead":slow=scoring & (issue>=curr+2)
    elif mode=="cross":slow=scoring & (issue//3!=curr//3)
    elif mode=="base":slow=np.zeros_like(scoring)
    else:raise ValueError(mode)
    expected=np.where(slow,period,3000)
    assert np.array_equal(expected,price)
    reservation=int(np.dot(expected,n))
    slow_pages=int(n[price>3000].sum())
    assert reservation==dec["reservation_ticks"] and slow_pages==dec["slow_pages"]
    assert abs(dec["nominal_ns"]-reservation/N/3000)<1e-10
    return expected,Counter(reserved=reservation,slow_pages=slow_pages,
            slow_decisions=int(np.count_nonzero(price>3000)),
            slow_same_batch=int(n[(price>3000)&(issue//3==curr//3)].sum()),
            scored_bells=int(np.count_nonzero(scoring)))
