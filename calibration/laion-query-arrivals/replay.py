"""Replay independent LAION arrivals on EventLab's asynchronous FTL page service."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from hbf_ftl_address_layout import AddressMedia, PAGE, sha256, trace_counts, write_corpus_image

IVF = "ivf-q1"
GRAPH = "graph-q0"
EXPANDED = 1 << 30
INVALID = 2**31 - 1
TIMING = (2, 2, 2720000, 20000000, 100000000, 1)
ARMS = {IVF: ("ivf", 1), GRAPH: ("graph-exact", 0)}
WARM_PROFILE = "physical_no_trigger"


def inputs(archive, reference, cecc):
    graph_dir = archive / "graph-v1"
    candidates = graph_dir / "ivf-b128-i32-p40-s0-n1024-precision-native-fp32-candidates.npy"
    with gzip.open(cecc / "graph-exact-resident.json.gz", "rt") as stream:
        beam_record = json.load(stream)
    info = {}
    frozen_path = Path(__file__).with_name("frozen-cuda-timing.json")
    frozen = json.loads(frozen_path.read_text())
    source = [archive / "data/base.npy", graph_dir / "query.npy", graph_dir / "truth.npy",
              graph_dir / "graph.npy", candidates, cecc / "graph-exact-resident.json.gz", frozen_path]
    for name, (arm, qid) in ARMS.items():
        stats = reference / arm / "result.json"
        groups_path = graph_dir / f"{arm}-b1-i24-p40-s0-n4-validation-pages.npz"
        answer_path = graph_dir / f"{arm}-b1-i24-p40-s0-n4096.npy"
        source.extend([groups_path, answer_path])
        waits = frozen[name]["cuda_wait_ps"]
        answer = np.load(answer_path, mmap_mode="r")[qid].tolist()
        assert answer == frozen[name]["answer"]
        if stats.is_file():
            source.append(stats)
            assert sha256(stats) == frozen[name]["source_sha256"]
            resident = json.loads(stats.read_text())["profiles"][WARM_PROFILE]
            assert waits == resident["modeled_gpu_wait_ps"][qid]
            assert answer == resident["records"][qid]["answer"]
        n = 1 if name == IVF else 24
        with np.load(groups_path) as stored:
            groups = [stored[f"arr_{qid * n + r}"].astype(int).tolist() for r in range(n)]
        if name == IVF:
            ids = np.load(candidates, mmap_mode="r")[qid].astype(int).tolist()
            assert len(ids) == len(set(ids)) == 256
            assert {i // 2 for i in ids} == set(groups[0])
            gaps = [sum(waits[:2]), waits[2]]
        else:
            assert [sorted(g) for g in groups] == [sorted(g) for g in beam_record["groups"]]
            groups = beam_record["groups"]
            ids = []
            gaps = [sum(waits[:2])] + [sum(waits[i:i+3]) for i in range(2,74,3)]
            assert len(gaps) == 25 and sum(gaps) == sum(waits)
        info[name] = dict(qid=qid, groups=groups, ids=ids, answer=answer,
                          gaps=gaps, gpu_calls_ps=waits, beam=beam_record["beam"] if name == GRAPH else [])
    return info, source


def delivered_scores(ids, data, query):
    """Reproduce lane-strided FP32 L2 and the native warp reduction using CPU NumPy."""
    vectors = np.vstack([np.frombuffer(data[i // 2], dtype="<f4", offset=(i % 2)*2048, count=512)
                         for i in ids])
    delta = (vectors - query).reshape(len(ids),16,32).astype(np.float64)
    accum = np.zeros((len(ids),32), dtype=np.float32)
    for segment in range(16):
        accum = (delta[:,segment]**2 + accum).astype(np.float32)
    for offset in (16,8,4,2,1):
        accum[:,:offset] += accum[:,offset:2*offset]
    return dict(zip(ids, map(float,accum[:,0]), strict=True))


class Query:
    def __init__(self, name, arrival, spec, query, graph, truth):
        self.name, self.start, self.spec, self.query = name, arrival, spec, query
        self.graph, self.truth = graph, truth
        self.phase = 0
        self.next = arrival + spec["gaps"][0]
        self.done = None
        self.scores = {}
        self.expanded = set()
        self.seen = set()
        self.timeline = []
        self.received = {}
        self.frontier = []
        self.pending = set()

    def sorted_ids(self):
        return sorted(self.scores, key=lambda i: (self.scores[i],i))

    def group(self):
        if self.name == IVF:
            self.frontier = self.spec["ids"]
        else:
            if self.phase == 0:
                self.frontier = sorted((i*488009+586453)%1000000 for i in range(128))
            else:
                parents = [i for i in self.sorted_ids()[:256] if i not in self.expanded][:2]
                self.expanded.update(parents)
                self.frontier = sorted(set(map(int,self.graph[parents].ravel()))-self.seen)
            keys = [i | (EXPANDED if i in self.expanded else 0) for i in self.sorted_ids()[:256]]
            keys.extend([INVALID]*(256-len(keys)))
            ref_ids, ref_keys = self.spec["beam"][self.phase]
            assert self.frontier == ref_ids and keys == ref_keys, (self.name,self.phase,"beam")
            self.seen.update(self.frontier)
        pages = self.spec["groups"][self.phase]
        self.pending = {i//2 for i in self.frontier}
        assert self.pending == set(pages) and len(pages) == len(self.pending)
        return pages

    def finish_group(self, now):
        assert not self.pending
        self.scores.update(delivered_scores(self.frontier,self.received,self.query))
        self.received.clear()
        row = self.timeline[-1]
        row["last_page_ps"] = now
        self.phase += 1
        self.next = now + self.spec["gaps"][self.phase]
        if self.phase == len(self.spec["groups"]):
            result = self.sorted_ids()[:10]
            assert result == self.spec["answer"]
            self.done = self.next

    def report(self):
        answer = self.sorted_ids()[:10]
        page_wait = sum(r["last_page_ps"] - r["offered_ps"] for r in self.timeline)
        response = self.done - self.start
        assert response == page_wait + sum(self.spec["gaps"])
        return dict(arrival_ps=self.start, completed_ps=self.done, response_ps=response,
                    media_wait_ps=page_wait, frozen_cuda_intervals_ps=sum(self.spec["gaps"]),
                    rounds=len(self.timeline), pages=sum(r["pages"] for r in self.timeline),
                    verified_beams=self.phase if self.name==GRAPH else 0, answer=answer,
                    recall_at_10=len(set(answer)&set(self.truth))/10, timeline=self.timeline)


def drive(media, queries, base, output):
    outstanding = {}
    tag = returns = overlap = empty_polls = 0
    with gzip.open(output, "wt") as ledger:
        ledger.write("tag\tquery\tround\tpage\tready_ps\tsha256\n")
        while any(q.done is None for q in queries.values()) or outstanding:
            for name,q in queries.items():
                if q.done is not None or q.next is None or q.next > media.now:
                    continue
                assert q.next == media.now
                pages = q.group()
                other = sorted(k for k,v in outstanding.items() if v != name)
                overlap += bool(other)
                q.timeline.append(dict(round=q.phase,tag=tag,offered_ps=media.now,
                                       pages=len(pages),outstanding_other_tags=other))
                q.next = None
                media.send(f"OFFER {tag} {len(pages)} " + " ".join(f"{p*PAGE} {PAGE}" for p in pages))
                assert media.receive() == ["OFFER",str(tag),str(media.now)]
                outstanding[tag] = name
                tag += 1
            when = [q.next for q in queries.values() if q.done is None and q.next is not None]
            assert when or outstanding
            limit = min(when) if when else None
            media.send("POLL " + ("NEXT" if limit is None else str(limit)))
            completed = []
            while True:
                fields = media.receive()
                if fields[0] == "POLL":
                    now,count = map(int,fields[1:])
                    assert media.now <= now and (limit is None or now<=limit) and count==len(completed)
                    if not count:
                        assert now==limit
                        empty_polls += 1
                    media.now = now
                    break
                assert len(fields) == 6 and fields[0] == "ASYNC-PAGE"
                group,address,size,ready = map(int,fields[1:5])
                p,offset = divmod(address,PAGE)
                name = outstanding[group]
                q = queries[name]
                assert offset==0 and size==PAGE and p in q.pending and ready >= media.now
                data = bytes.fromhex(fields[5])
                assert len(data) == PAGE and data == base[2*p:2*p+2].tobytes(), (name,q.phase,p)
                completed.append((group,ready))
                q.received[p] = data
                q.pending.remove(p)
                ledger.write(f"{group}\t{name}\t{q.phase}\t{p}\t{ready}\t{hashlib.sha256(data).hexdigest()}\n")
                if "first_page_ps" not in q.timeline[-1]:
                    q.timeline[-1]["first_page_ps"] = ready
                returns += 1
            assert all(ready == media.now for _,ready in completed)
            for group in sorted({g for g,_ in completed}):
                q=queries[outstanding[group]]
                if not q.pending:
                    q.finish_group(media.now)
                    del outstanding[group]
        final_time=max(q.done for q in queries.values())
        if media.now < final_time:
            media.send(f"POLL {final_time}")
            assert media.receive()==["POLL",str(final_time),"0"]
            media.now=final_time
    return dict(queries={name:q.report() for name,q in queries.items()},checked_pages=returns,
                offers=tag,offers_with_another_outstanding=overlap,empty_polls=empty_polls,
                last_query_completion_ps=final_time)


def case(config):
    server, archive, reference, cecc, scratch, output, threshold, profile, arrivals = config
    t0=time.monotonic()
    name=f"{profile}-x{threshold}"
    print(f"{name} initializing",flush=True)
    spec,_ = inputs(archive, reference, cecc)
    def arr(path): return np.load(path,mmap_mode="r")
    base=arr(archive / "data/base.npy")
    graph=arr(archive / "graph-v1/graph.npy")
    vectors=arr(archive / "graph-v1/query.npy")
    truth=arr(archive / "graph-v1/truth.npy")
    queries = {key:Query(key,start,spec[key],vectors[spec[key]["qid"]],graph,truth[spec[key]["qid"]])
               for key,start in arrivals.items()}
    trace = scratch / (name+".trace")
    ledger = output / (name+"-pages.tsv.gz")
    with AddressMedia(server,(scratch/"full.pages",scratch/"full.payload"),TIMING,
                      threshold,threshold > 0,trace) as media:
        assert media.inventory()["live"]==1984
        result=drive(media,queries,base,ledger)
        media.command("DRAIN")
        result.update(drain_complete_ps=media.now,stats=media.counts(),rd_phys=media.physical_counts(),
                      pool=media.inventory(),page_evidence=ledger.name,threshold=threshold)
    physical,pressure=trace_counts(trace,threshold)
    assert physical==result["rd_phys"] and pressure["migration_commits"]==result["stats"]["refreshes"]
    assert not result["stats"]["inflight"] and result["pool"]["reserved"]==0
    if threshold:
        assert not physical["senses_above_x"] and physical["peak_per_erase_epoch"]<=threshold
    else:
        assert not result["stats"]["refreshes"]
    dest=output/(name+".trace.gz")
    with trace.open("rb") as src,gzip.open(dest,"wb",compresslevel=1) as out:
        shutil.copyfileobj(src,out)
    trace.unlink()
    result.update(trace_evidence=dest.name,pressure=pressure,wall_seconds=round(time.monotonic()-t0,3))
    (output/(name+".json")).write_text(json.dumps(result,indent=2)+"\n")
    print(f"{name} done {result['checked_pages']} pages {result['stats']['refreshes']} refreshes",flush=True)
    return name,result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server",type=Path,default=ROOT/"build/hbf-ftl-audit/open-service-build/rolling_page_server")
    parser.add_argument("--archive",type=Path,default=ROOT/"build/laion-ivf")
    parser.add_argument("--reference",type=Path,default=ROOT/"build/hbf-ftl-audit/laion-cuda-physical-verified")
    parser.add_argument("--cecc",type=Path,default=ROOT/"calibration/laion-cecc")
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--scratch",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--summarize-existing",action="store_true",help="validate and combine already completed cases")
    args=parser.parse_args()
    for name in ("archive","server","reference","cecc","out","scratch"):
        setattr(args,name,getattr(args,name).resolve())
    args.scratch.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    t0=time.monotonic()
    base_path=args.archive/"data/base.npy"
    base=np.load(base_path,mmap_mode="r")
    assert base.shape==(1_000_000,512) and base.dtype==np.float32
    if not args.summarize_existing:
        write_corpus_image(args.scratch,base,base_path)
    spec,srcs=inputs(args.archive,args.reference,args.cecc)
    first_offer_alignment = spec[IVF]["gaps"][0]-spec[GRAPH]["gaps"][0]
    assert first_offer_alignment >= 0
    arrivals={"solo-ivf":{IVF:0},"solo-graph":{GRAPH:0},"spaced":{IVF:0,GRAPH:100_000_000_000},
              "simultaneous":{IVF:0,GRAPH:0},"aligned":{IVF:0,GRAPH:first_offer_alignment},
              "aligned-graph-first":{GRAPH:first_offer_alignment,IVF:0}}
    tasks=[(args.server,args.archive,args.reference,args.cecc,args.scratch,args.out,x,p,a)
           for x in (0,261) for p,a in arrivals.items()]
    if args.summarize_existing:
        results={f"{p}-x{x}":json.loads((args.out/f"{p}-x{x}.json").read_text())
                 for x in (0,261) for p in arrivals}
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results=dict(pool.map(case,tasks))
    comparisons={}
    for x in (0,261):
        solo={IVF:results[f"solo-ivf-x{x}"]["queries"][IVF],GRAPH:results[f"solo-graph-x{x}"]["queries"][GRAPH]}
        assert results[f"aligned-x{x}"]["offers_with_another_outstanding"]>0
        assert not results[f"spaced-x{x}"]["offers_with_another_outstanding"]
        for profile in ("spaced","simultaneous","aligned","aligned-graph-first"):
            vals=results[f"{profile}-x{x}"]["queries"]
            comparisons[f"{profile}-x{x}"]={n:dict(solo_response_ps=solo[n]["response_ps"],
                response_ps=v["response_ps"],response_delta_ps=v["response_ps"]-solo[n]["response_ps"])
                for n,v in vals.items()}
    assert results["aligned-x261"]["stats"]["refreshes"]>0
    result=dict(binary_sha256=sha256(args.server),inputs_sha256={os.path.relpath(p,ROOT):sha256(p) for p in srcs},
                parameters=dict(timing=TIMING,spares_per_die=3,arrivals_ps=arrivals),
                cases={name:{k:v for k,v in data.items() if k!="queries"} for name,data in results.items()},
                comparisons=comparisons,case_wall_seconds_sum=round(sum(d["wall_seconds"] for d in results.values()),3))
    if not args.summarize_existing:
        result["full_experiment_wall_seconds"]=round(time.monotonic()-t0,3)
    (args.out/"result.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
