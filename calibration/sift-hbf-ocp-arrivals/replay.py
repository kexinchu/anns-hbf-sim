"""Concurrent byte-driven SIFT1M searches, using native OFFER/POLL and whole-block replay."""
import argparse
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from queue import Queue
import struct
import sys
from threading import Thread

import numpy as np

HERE=Path(__file__).resolve().parent
CAL=HERE.parent
DIST=CAL/"sift-hbf-ocp-distribution"
sys.path.insert(0,str(DIST))
from image import IMAGE, INPUT, SIFT, BUILD, sha

p=importlib.util.spec_from_file_location("sift_search",CAL/"sift-hbf/replay.py")
sift=importlib.util.module_from_spec(p)
p.loader.exec_module(sift)
WORK=BUILD/"sift-ocp-arrivals"
NEW=BUILD/"ocp-dual-cecc/rolling_page_server"
OLD=BUILD/"sift-ocp-distribution/rolling_page_server-21595956"
PINS={"prior":"215959560f278ea49bed431a0058bbf27b9f91ada3633b915eed27e482e6fe80",
      "dual":"efcd83778fca16cfce215c3060127955dbd7c192c55cddb5b2990a579c60d786"}
TIMING=(1,1,2_720_000,75_000_000,2_000_000_000,3)
X=1_000_000
SPACING=250_000


class Search:
    """Keep the unmodified synchronous algorithm suspended in its get(ids) callback."""
    def __init__(self, qid, kind, arrival, query, metadata, expected):
        self.qid,self.kind,self.arrival,self.query,self.expected=qid,kind,arrival,query,expected
        self.answer=None
        self.phases=[]
        self.digest=hashlib.sha256()
        self.requests,self.responses=Queue(),Queue()
        def payload_scores(ids):
            self.requests.put(("need",np.asarray(ids)))
            return self.responses.get()
        def work():
            try:
                fn=sift.ivf if kind=="ivf" else sift.graph_search
                self.requests.put(("done",fn(query,metadata,payload_scores)[0]))
            except BaseException as error:
                self.requests.put(("exception",error))
        self.thread=Thread(target=work,daemon=True)

    def next_frontier(self, now):
        label, result=self.requests.get(timeout=60)
        if label=="exception":
            raise result
        if label=="done":
            assert result==self.expected["answer"] and self.digest.hexdigest()==self.expected["payload_sha256"]
            assert len(self.phases)==len(self.expected["frontier"])
            self.answer=result
            self.done=now
            self.thread.join(timeout=1)
            return None
        self.ids=result
        self.pages=np.unique(self.ids//8).tolist()
        fingerprint=sift.ids_digest(self.ids)
        assert [len(self.pages),fingerprint]==self.expected["frontier"][len(self.phases)]
        self.received={}
        self.phases.append(dict(offer=now,n=len(self.pages),candidate_ids_sha256=fingerprint))
        return self.pages

    def finish(self, now):
        assert set(self.pages)==self.received.keys()
        self.phases[-1]["last_return"]=now
        self.digest.update(struct.pack("<I",len(self.pages)))
        for page in self.pages:
            self.digest.update(struct.pack("<I",page))
            self.digest.update(self.received[page])
        vectors=np.stack([np.frombuffer(self.received[int(i)//8],"<f4",128,int(i%8)*512) for i in self.ids])
        self.responses.put(sift.score(vectors,self.query))

    def report(self):
        assert self.done-self.arrival==sum(t["last_return"]-t["offer"] for t in self.phases)
        return dict(qid=self.qid,method=self.kind,arrival=self.arrival,done=self.done,response=self.done-self.arrival,
                    answer=self.answer,official_hits=self.expected["official_hits"],payload_sha256=self.digest.hexdigest(),
                    phases=self.phases)


def overlap_trace(trace, alarm_page, mode, tags):
    active={}
    by_id={}
    peak=0
    counts=Counter()
    notices=[]
    starts=[]
    commits=[]
    archive=HERE/(trace.stem+"-events.gz")
    with trace.open() as stream, archive.open("wb") as file, gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0) as zipped:
        for row in stream:
            f=row.split()
            name=f[0]
            if name=="FG-GROUP":
                rid,tag,_=map(int,f[1:])
                by_id[rid]=tags[tag]
            elif name=="FG-ISSUE":
                rid,_,_,_=map(int,f[1:]); active[rid]=by_id[rid]
                peak=max(peak,len(set(active.values())))
            elif name=="FG-COMPLETE":
                rid,_,_,_=map(int,f[1:]); del active[rid]
            elif name=="CECC-HOST":
                rid,base,status,reason,at=map(int,f[1:])
                assert (status,reason)==(5,2)
                notices.append(dict(page=alarm_page,base=base,tag=active[rid],at=at,
                                    outstanding_queries=sorted(set(active.values())),
                                    other_outstanding_requests=sum(x!=active[rid] for x in active.values())))
            elif name=="START":
                starts.append(list(map(int,f[1:])))
            elif name=="COMMIT":
                commits.append(list(map(int,f[1:])))
            elif name=="NAND":
                if f[1] not in ("sense-issue","erase-issue","erase-finish","program-issue","program-finish"):
                    continue
                counts[f[1]]+=1
                if f[1] in ("program-issue","program-finish"):
                    base=alarm_page-(alarm_page//256%256)*256
                    _,_,ch,die,bank,block,pos=map(int,f[2:])
                    assert (ch,die,bank,block,pos)==(base%16,0,base//16%16,base//65536,counts[f[1]]-1)
            elif name=="OCP-REPLAY-WRITE":
                base,ch,dlu,n,_=map(int,f[1:])
                assert (base,ch,dlu,n)==(alarm_page-(alarm_page//256%256)*256,alarm_page%16,
                                        base//16+16*counts[name],4096)
                counts[name]+=1
            elif name not in ("CECC-SENSE","OCP-REPLAY-GEOMETRY"):
                continue
            zipped.write(row.encode())
    assert not active and peak>=2
    n=int(mode=="cecc")
    assert len(notices)==len(starts)==len(commits)==counts["erase-finish"]==counts["erase-issue"]==n
    assert counts["program-issue"]==counts["program-finish"]==counts["OCP-REPLAY-WRITE"]==256*n
    if notices:
        assert notices[0]["other_outstanding_requests"]>0 and notices[0]["at"]<starts[0][-1]<commits[0][-1]
    return dict(peak_distinct_queries_in_native_FG_ISSUE_to_FG_COMPLETE=peak,notices=notices,starts=starts,
                commits=commits,counts=dict(counts),event_archive=archive.name,event_sha256=sha(archive))


def run(mode,build):
    current=NEW if build=="dual" else OLD
    assert sha(current)==PINS[build]
    spec=json.loads(gzip.decompress((DIST/"reference.json.gz").read_bytes()))
    assert hashlib.sha256(gzip.decompress((DIST/"reference.json.gz").read_bytes())).hexdigest()=="13a99239c6236b228e37cd9c9c8392a1e6e24c96275717aed08b61fce0de7cfb"
    image=json.loads((DIST/"image.json").read_text())
    assert sha(IMAGE)==image["canonical_sha256"]
    actual_hashes={n:sha(SIFT/n) for n in spec["input_hashes"]}
    assert actual_hashes==spec["input_hashes"] and sha(INPUT/"full.payload")==image["physical_input_sha256"]
    vectors=sift.vec_file(SIFT/"sift_base.fvecs",128,"<f4")
    queries=sift.vec_file(SIFT/"sift_query.fvecs",128,"<f4")
    meta=sift.rpath(SIFT,INPUT)
    # The first graph frontier is the index's declared entry vertex (before observing a result).
    alarm_page=int(meta["graph"][2])//8
    jobs=[]
    for i,qid in enumerate(spec["qids"][:16]):
        kind=("graph","ivf")[i%2]
        jobs.append(Search(qid,kind,i*SPACING,queries[qid],meta[kind],spec["reference"][kind][str(qid)]))
    options=["--ocp-512gib","--hbm-stacks",1,"--ocp-block-replay",IMAGE]
    if mode=="cecc":
        options+=["--cecc-at",str(alarm_page),"1"]
    WORK.mkdir(parents=True,exist_ok=True)
    name=f"{build}-{mode}"
    trace=WORK/(name+".trace")
    ledger=HERE/(name+"-pages.tsv.gz")
    active={}
    tags={}
    next_job=0
    page_count=0
    with sift.AddressMedia(current,(INPUT/"full.pages",INPUT/"full.payload"),TIMING,X,True,trace,
                          options=options,frames=64) as media, ledger.open("wb") as file, gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0) as log:
        print(name,"service ready",media.process.pid,flush=True)
        log.write(b"tag\tqid\tmethod\tphase\tpage\toffered_ps\treturned_ps\tsha256\n")
        def offer(job):
            pages=job.next_frontier(media.now)
            if pages is None:
                return
            tag=len(tags)
            tags[tag]=f"{job.kind}-{job.qid}"
            job.phases[-1].update(tag=tag,other_groups_in_flight=len(active))
            media.send(f"OFFER {tag} {len(pages)} "+" ".join(f"{p*4096} 4096" for p in pages))
            assert media.receive()==["OFFER",str(tag),str(media.now)]
            active[tag]=job

        while next_job<len(jobs) or active:
            while next_job<len(jobs) and jobs[next_job].arrival==media.now:
                job=jobs[next_job]; next_job+=1
                job.thread.start(); offer(job)
            limit=jobs[next_job].arrival if next_job<len(jobs) else None
            assert limit is None or limit>media.now
            media.send("POLL "+("NEXT" if limit is None else str(limit)))
            finished=set()
            ready_times=[]
            while True:
                row=media.receive()
                if row[0]=="POLL":
                    now,n=map(int,row[1:])
                    assert n==len(ready_times) and all(t==now for t in ready_times)
                    assert media.now<=now and (limit is None or now<=limit) and (n or now==limit)
                    media.now=now
                    break
                assert row[0]=="ASYNC-PAGE" and len(row)==6
                tag,addr,size,at=map(int,row[1:5])
                p=addr//4096
                q=active[tag]
                assert addr%4096==0 and size==4096 and p in q.pages and p not in q.received
                data=bytes.fromhex(row[5])
                assert data==vectors[p*8:p*8+8].tobytes()
                q.received[p]=data
                phase=q.phases[-1]
                phase.setdefault("first_return",at)
                log.write(f"{tag}\t{q.qid}\t{q.kind}\t{len(q.phases)-1}\t{p}\t{phase['offer']}\t{at}\t{hashlib.sha256(data).hexdigest()}\n".encode())
                ready_times.append(at)
                page_count+=1
                if len(q.received)==len(q.pages):
                    finished.add(tag)
            for tag in sorted(finished):
                q=active.pop(tag)
                q.finish(media.now)
                offer(q)
        query_end=media.now
        media.command("DRAIN")
        drained=media.now
        ftl=media.counts()
        rd=media.physical_counts()
    result=[q.report() for q in jobs]
    physical=overlap_trace(trace,alarm_page,mode,tags)
    assert page_count==sum(sum(g["n"] for g in q["phases"]) for q in result)
    assert ftl["refreshes"]==len(physical["commits"]) and not ftl["inflight"]
    assert rd["total_senses"]==physical["counts"]["sense-issue"]
    out=dict(arm=name,server_sha256=sha(current),search_algorithm_sha256=sha(Path(sift.__file__)),driver_sha256=sha(Path(__file__)),
             input_hashes=actual_hashes,reference_sha256=sha(DIST/"reference.json.gz"),mirror_sha256=sha(IMAGE),
             timings_ps=list(TIMING),strict_read_limit=X,cecc_page=alarm_page if mode=="cecc" else None,
             boundary="External constructed arrivals spaced 0.25 us. Arrival to final native page return at 4 KiB. CPU work for routing, graph metadata, L2 and ranking is causal and has zero simulated duration. No GPU, production arrivals or end-to-end compute latency modeled.",
             first16_frozen_qids=spec["qids"][:16],queries=result,pages=page_count,offers=len(tags),
             page_archive=ledger.name,page_sha256=sha(ledger),last_return_ps=query_end,drain_ps=drained,
             ftl=ftl,rd=rd,wire=physical)
    (HERE/(name+".json")).write_text(json.dumps(out,indent=2)+"\n")
    print(name,page_count,len(tags),query_end,drained,physical["notices"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("control","cecc"))
    parser.add_argument("--build",choices=("dual","prior"),default="dual")
    args=parser.parse_args()
    run(args.mode,args.build)
