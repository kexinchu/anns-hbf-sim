"""Independently reconstruct per-block erase epochs, original-DLU writes, and service totals."""
import argparse
from bisect import bisect_left
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import os
import numpy as np
from image import HERE,WORK,BUILD,sha

OLD=HERE.parent/"sift-hbf-service-distribution"
PAIRS=(("ivf",336),("graph",336),("ivf",80))
REFERENCE=BUILD/"sift-service-distribution-audit/expected.json"
PACKED_REFERENCE=HERE/"reference.json.gz"
REFERENCE_SHA="13a99239c6236b228e37cd9c9c8392a1e6e24c96275717aed08b61fce0de7cfb"
IMPORTANT={b"OCP-REPLAY-GEOMETRY",b"FG-ISSUE",b"FG-COMPLETE",b"START",b"COMMIT",b"OCP-REPLAY-WRITE",
           b"OCP-PROGRAM",b"RESERVE",b"READ-FAULT",b"CECC-HOST",b"RET-DUE",b"WL-DUE",b"PROGRAM-FAIL"}
MEDIA={b"sense-issue",b"erase-issue",b"erase-finish",b"program-issue",b"program-finish"}


def pack(raw,path):
    with raw.open("rb") as src, path.with_suffix(".part").open("wb") as target:
        with gzip.GzipFile(filename="",fileobj=target,mode="wb",mtime=0,compresslevel=5) as gz:
            for line in src:
                parts=line.split(None,2)
                if parts[0] in IMPORTANT or (parts[0]==b"NAND" and parts[1] in MEDIA):
                    gz.write(line)
    path.with_suffix(".part").replace(path)


def physical(block):
    # No hidden bad-block replacement in this experiment. Decode the original
    # channel-local exported DLU into the selected channel/die/bank/row.
    local,channel=divmod(block,16)
    group,bank=divmod(local,16)
    row,offset=divmod(group,256)
    assert offset==0
    return channel,0,bank,row


def evidence(trace,x):
    metrics=Counter()
    epochs=Counter()
    migrations={}
    generations=Counter()
    foreground={}
    elapsed=[]
    active={}
    with gzip.open(trace,"rt") as f:
        for line in f:
            s=line.split()
            tag=s[0]
            if tag=="OCP-REPLAY-GEOMETRY":
                assert list(map(int,s[1:]))==[1,16,256,64,16]
                metrics["geometry"]+=1
            elif tag=="FG-ISSUE":
                request,addr,n,t=map(int,s[1:])
                assert request not in foreground and addr%4096==0 and n==4096 and addr//4096%16 not in active
                foreground[request]=(addr,t)
            elif tag=="FG-COMPLETE":
                request,addr,n,t=map(int,s[1:])
                old,start=foreground.pop(request)
                assert old==addr and t>start and n==4096
                metrics["foreground_pages"]+=1
            elif tag=="START":
                block,generation,t=map(int,s[1:])
                p=physical(block)
                assert epochs[p]==x and generation==generations[block] and block not in migrations
                ch=p[0]
                assert ch not in active
                active[ch]=block
                migrations[block]=dict(start=t,write=0,callback=0,erase_issue=0,erase_finish=0,issue=0,finish=0)
            elif tag=="OCP-REPLAY-WRITE":
                block,ch,dlu,size,t=map(int,s[1:])
                m=migrations[block]
                assert ch==block%16 and size==4096 and dlu==block//16+16*m["write"]
                assert m["write"]==m["finish"] and 0<=m["write"]<256 and t>=m["start"]
                m["write"]+=1
            elif tag=="OCP-PROGRAM":
                block,ch,dlu,pos,t=map(int,s[1:])
                m=migrations[block]
                assert ch==block%16 and dlu==block//16+pos*16
                assert pos==m["callback"]<m["write"] and t>=m["start"]
                m["callback"]+=1
            elif tag=="NAND":
                action=s[1]
                t,identity,ch,die,bank,row,pos=map(int,s[2:])
                key=(ch,die,bank,row)
                if action=="sense-issue":
                    assert ch not in active
                    epochs[key]+=1
                    metrics["peak"]=max(metrics["peak"],epochs[key])
                    metrics["at_x"]+=epochs[key]==x
                    metrics["above_x"]+=epochs[key]>x
                else:
                    block=active[ch]
                    assert key==physical(block)
                    m=migrations[block]
                    if action.startswith("erase"):
                        assert pos==0 and m["issue"]==0 and m["write"]==1
                        if action=="erase-issue":
                            assert epochs[key]==x
                            m["erase_issue"]+=1
                        else:
                            assert m["erase_issue"]==1
                            epochs[key]=0
                            m["erase_finish"]+=1
                    else:
                        assert m["erase_finish"]==1
                        if action=="program-issue":
                            assert pos==m["issue"] and m["write"]==pos+1
                            m["issue"]+=1
                        else:
                            assert pos==m["finish"]<m["issue"]
                            m["finish"]+=1
                metrics[action]+=1
            elif tag=="COMMIT":
                block,new,t=map(int,s[1:])
                m=migrations.pop(block)
                assert [m[a] for a in ("write","callback","issue","finish","erase_issue","erase_finish")]==[256]*4+[1,1]
                assert active.pop(block%16)==block and new==generations[block]+1
                generations[block]=new
                elapsed.append([block,new,m["start"],t])
            else:
                raise AssertionError(f"Unexpected trigger, fault, or destination reservation: {line}")
    assert metrics["geometry"]==1 and not active and not migrations and not foreground
    assert metrics["at_x"]==len(elapsed) and metrics["above_x"]==0 and metrics["peak"]<=x
    return dict(counts=dict(metrics),migrations=elapsed)


def distribution(times):
    s=sorted(map(int,times))
    return {p:s[math.ceil(len(s)*q)-1] for p,q in (("p50",.5),("p95",.95),("p99",.99),("max",1))}


def periodic(rows,interval):
    """Single active query, infinite FIFO. A ready successor preserves native dispatch history."""
    completion=0
    response=[]
    waits=[]
    for index,item in enumerate(rows):
        arrival=index*interval
        # An idle interval would require a new device replay: retention, HBM or
        # background work can change timing during that gap.
        assert arrival<=completion
        waits.append(completion-arrival)
        completion+=item["duration_ps"]
        response.append(completion-arrival)
    return dict(arrival_interval_ps=interval,queries=len(rows),simulated_service_idle_ps=0,
                arrival_to_completion_ps=distribution(response),waiting_before_service_ps=distribution(waits),
                min_ready_time_before_prior_completion_excluding_first_ps=min(waits[1:]),
                last_arrival_ps=(len(rows)-1)*interval,last_completion_ps=completion)


def reference():
    if not PACKED_REFERENCE.exists():
        assert sha(REFERENCE)==REFERENCE_SHA
        with PACKED_REFERENCE.open("wb") as dest:
            with gzip.GzipFile(filename="",fileobj=dest,mode="wb",mtime=0,compresslevel=8) as out:
                out.write(REFERENCE.read_bytes())
    data=gzip.decompress(PACKED_REFERENCE.read_bytes())
    assert hashlib.sha256(data).hexdigest()==REFERENCE_SHA
    return json.loads(data)


def summarize(method,x,refresh_traces):
    runfile=HERE/f"{method}-x{x}.json"
    r=json.loads(runfile.read_text())
    old=json.loads((OLD/f"{method}-forward-s1-x336.json").read_text())
    off=json.loads((OLD/f"{method}-forward-s1-x0.json").read_text())
    expected=reference()
    assert r["independent_sha256"]==REFERENCE_SHA
    assert r["binary_sha256"]=="215959560f278ea49bed431a0058bbf27b9f91ada3633b915eed27e482e6fe80"
    assert sha(OLD/f"{method}-forward-s1-x336.json")==r["original_arm_sha256"]
    image=json.loads((HERE/"image.json").read_text())
    assert r["host_image_sha256"]==image["canonical_sha256"]
    assert image["source_fvecs_sha256"]==expected["input_hashes"]["sift_base.fvecs"]
    assert image["physical_input_sha256"]==old["inputs"]["base_payload_sha256"]
    assert (r["method"],r["X"],r["strict"],r["timings_ps"],r["frames"])==(method,x,True,[1,1,2720000,75000000,2000000000,3],64)
    assert [row["qid"] for row in r["queries"]]==expected["qids"]
    assert all(entry[1:]==[x,1,0,x] for entry in r["limits"])
    for s,t in zip(r["queries"],old["queries"],strict=True):
        e=expected["reference"][method][str(s["qid"])]
        for k in ("answer","payload_sha256","pages","official_hits"):
            assert s[k]==t[k]==e[k]
        assert [v[::2] for v in s["frontier"]]==[v[::2] for v in t["frontier"]]==e["frontier"]
        assert sum(g[1] for g in s["frontier"])==s["duration_ps"]
    trace=HERE/f"{method}-x{x}.events.gz"
    if refresh_traces or not trace.exists():
        pack(WORK/f"{method}-x{x}.trace",trace)
    result=evidence(trace,x)
    c=Counter(result["counts"])
    f=r["ftl"]
    rd=r["physical"]
    assert f==dict(refreshes=len(result["migrations"]),copy_reads=0,programs=c["program-finish"],
                   erases=c["erase-finish"],copy_senses=0,inflight=0)
    assert rd==dict(demand_senses=c["sense-issue"],copy_senses=0,total_senses=c["sense-issue"],peak_per_erase_epoch=c["peak"],
                    epochs_reaching_x=c["at_x"],epochs_exceeding_x=0,senses_above_x=0)
    assert r["start_pool"]==r["final_pool"]==old["init_pool"]
    assert r["query_end_ps"]==sum(s["duration_ps"] for s in r["queries"])<=r["drained_ps"]
    cumulative=np.cumsum([s["duration_ps"] for s in r["queries"]]).tolist()
    by_query=Counter(bisect_left(cumulative,event[3]) for event in result["migrations"])
    assert [by_query[i] for i in range(len(cumulative))]==[s["commits"] for s in r["queries"]]
    assert sum(s["pages"] for s in r["queries"])==c["foreground_pages"]
    stacks,channels,pcs,burst,interleave,capacity,*usage=r["hbm_stage"]
    assert (stacks,channels,pcs,burst,interleave,capacity)==(1,8,2,32,256,old["hbm_stage"]["capacity_bytes"])
    lane_bursts,busy=usage[::2],usage[1::2]
    assert len(lane_bursts)==len(busy)==16 and min(busy)>0
    page_bursts=4096//burst
    expected_lane=(2*c["foreground_pages"]+f["programs"])*page_bursts//16
    assert lane_bursts==[expected_lane]*16
    t=np.array([s["duration_ps"] for s in r["queries"]])
    # Constructed external arrival stream for the same serial FCFS front end.
    interval=50_000_000 if method=="ivf" else 200_000_000
    comparisons={}
    for name,archive in (("old_x336",old),("old_off",off)):
        old_t=np.array([s["duration_ps"] for s in archive["queries"]])
        comparisons[name]=dict(distribution_ps=distribution(old_t),same=int((old_t==t).sum()),
            faster=int((t<old_t).sum()),slower=int((t>old_t).sum()),signed_paired_delta_ps=distribution(t-old_t),
            periodic_serial_fcfs=periodic(archive["queries"],interval))
    return dict(queries=len(t),frontiers=sum(len(s["frontier"]) for s in r["queries"]),foreground_pages=c["foreground_pages"],
                official_top10_hits=sum(s["official_hits"] for s in r["queries"]),query_end_ps=r["query_end_ps"],
                drain_tail_ps=r["drained_ps"]-r["query_end_ps"],distribution_ps=distribution(t),ftl=f,physical=rd,
                archived_comparisons=comparisons,periodic_serial_fcfs=periodic(r["queries"],interval),
                qids_with_commits=[s["qid"] for s in r["queries"] if s["commits"]],
                start_commit_intervals=result["migrations"],nand_reconstruction=result["counts"],
                foreground_hbm_bursts=2*c["foreground_pages"]*page_bursts,mirror_read_hbm_bursts=f["programs"]*page_bursts,
                observed_hbm_bursts=sum(lane_bursts),source_run_sha256=sha(runfile),archived_trace_sha256=sha(trace))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refresh-traces",action="store_true")
    args=p.parse_args()
    summary={f"{m}-x{x}":summarize(m,x,args.refresh_traces) for m,x in PAIRS}
    output=HERE/"result.json"
    output.write_text(json.dumps(summary,indent=2)+"\n")
    for name,r in summary.items():
        print(name,r["distribution_ps"],r["ftl"],flush=True)
