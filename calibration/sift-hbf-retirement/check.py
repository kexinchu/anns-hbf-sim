"""Rebuild q0 and verify SIFT retirement ledgers without the rolling server or its replay code."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAGE = 4096
META = 131072


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(path, cols, dtype):
    raw = np.memmap(path, dtype="<i4", mode="r").reshape(-1,cols+1)
    assert np.all(raw[:,0]==cols)
    return raw[:,1:].view(dtype)


def hash_ids(ids):
    return hashlib.sha256(np.asarray(ids,dtype="<u4").tobytes()).hexdigest()


def rebuild(data, index):
    vec = records(data/"sift_base.fvecs",128,"<f4")
    q = records(data/"sift_query.fvecs",128,"<f4")[0]
    correct = set(records(data/"sift_groundtruth.ivecs",100,"<i4")[0,:10])
    def distance(i, stride=1):
        d = vec[i,::stride].astype(np.int64)-q[::stride].astype(np.int64)
        return d@d, i
    centers = np.load(index/"centers.npy")
    perm = np.load(index/"by-cell.npy",mmap_mode="r")
    starts = np.load(index/"starts.npy")
    lens = np.diff(starts)
    first = np.r_[META,META+np.cumsum((40*lens+PAGE-1)//PAGE)]
    center_distances = np.sum((centers-q)**2,axis=1)
    cells = sorted(range(len(lens)),key=lambda c:(center_distances[c],c))[:8]
    ivf_pages = {}
    bag = []
    for c in cells:
        ids = perm[starts[c]:starts[c+1]].astype("<i8")
        assert np.all(np.diff(ids)>0)
        buf = vec[ids,::4].astype("u1").tobytes()+ids.tobytes()
        buf += bytes((-len(buf))%PAGE)
        for i in range(0,len(buf),PAGE):
            ivf_pages[int(first[c]+i//PAGE)]=buf[i:i+PAGE]
        bag.extend(ids.tolist())
    ranked=sorted(bag,key=lambda i:distance(i,4))[:256]
    ivf_answer=sorted(ranked,key=distance)[:10]
    raw_graph=data/"index/sift"
    with raw_graph.open("rb") as gf:
        size,degree,entry,_=struct.unpack("<QIIQ",gf.read(24))
    assert size==raw_graph.stat().st_size and degree==32
    flat=np.memmap(raw_graph,mode="r",dtype="<u4",offset=24)
    off=np.load(index/"graph-offsets.npy",mmap_mode="r")
    assert off[0]==0 and off[-1]==len(flat) and np.array_equal(flat[off[:-1]]+1,np.diff(off))
    def neighbors(n):
        return flat[off[n]+1:off[n+1]]
    graph_pages={}
    graph_steps=[(-1,"vector",{entry//8})]
    hashes=[hash_ids([entry])]
    visited={entry}
    expanded=set()
    parents=[]
    for step in range(16):
        best=sorted(visited,key=distance)[:64]
        todo=[n for n in best if n not in expanded][:2]
        if not todo:
            break
        parents.append(todo)
        expanded.update(todo)
        newer=sorted({int(i) for n in todo for i in neighbors(n)}-visited)
        visited.update(newer)
        lookup={META+n//32 for n in todo}
        graph_steps.append((step,"adjacency",lookup))
        for page in lookup-graph_pages.keys():
            matrix=np.full((32,32),2**32-1,dtype="<u4")
            for j in range(32):
                row=neighbors(32*(page-META)+j)
                matrix[j,:len(row)]=row
            graph_pages[page]=matrix.tobytes()
        if newer:
            hashes.append(hash_ids(newer))
            graph_steps.append((step,"vector",{n//8 for n in newer}))
    graph_answer=sorted(visited,key=distance)[:10]
    assert len(visited)==835
    def expected(page,meta):
        buf=meta[page] if page>=META else vec[page*8:page*8+8].tobytes()
        assert len(buf)==4096
        return hashlib.sha256(buf).hexdigest()
    arms={
        "ivf": ([(0,"list",set(ivf_pages)),(1,"vector",{n//8 for n in ranked})],ivf_pages,ivf_answer,
                dict(cells=cells,entries=len(bag),finalists=hash_ids(ranked))),
        "graph":(graph_steps,graph_pages,graph_answer,dict(parents=parents,visited=len(visited),frontiers=hashes))}
    return {name:(steps, {p:expected(p,meta) for _,_,ids in steps for p in ids}, answer,route,len(correct & set(answer)))
            for name,(steps,meta,answer,route) in arms.items()}


def verify_publication(path, arm):
    with gzip.open(path,"rt") as stream:
        rows=[line.split() for line in stream]
    def events(tag):
        return [list(map(int,row[1:])) for row in rows if row[0]==tag]
    source=arm["source_first_page"]
    reserves=[r for r in events("RESERVE") if r[0]==source]
    starts=[r for r in events("START") if r[0]==source]
    commits=[r for r in events("COMMIT") if r[0]==source]
    failed=arm["tag"].endswith("retired")
    assert not events("RET-DUE") and len(events("COMMIT"))==arm["maintenance"]["refreshes"]
    assert len(starts)==len(reserves)==1+int(failed) and len(commits)==1 and commits[0][1]==1
    assert [r[2] for r in starts]==[r[-1] for r in reserves] and all(r[1]==0 for r in starts)
    assert all(r[1]==source for r in reserves) and len({r[2] for r in reserves})==len(reserves)
    nand=[]
    for row in rows:
        if row[0]!="NAND":
            continue
        ch,die,bank,block,off=map(int,row[4:])
        slot=ch+2*bank+32*die+16384*block
        nand.append((row[1],int(row[2]),slot,off))
    senses=sum(a=="sense-issue" and s==source and t<=starts[0][-1] for a,t,s,o in nand)
    assert senses==arm["demand_watermark"]
    faulty=events("PROGRAM-FAIL")
    report=events("RETIRE-REPORT")
    ack=events("RETIRE-SLOT")
    assert len(faulty)==len(report)==len(ack)==int(failed)
    end=commits[0][-1]
    limits=[end]
    if failed:
        slot=reserves[0][2]
        assert report[0][0]==slot and report[0][1]>0 and report[0][2:4]==[8,1]
        addr=source+64*arm["fault_offset"]
        assert faulty[0][:2]==[addr,slot] and ack[0][:3]==[source,addr,slot]
        assert starts[0][-1]<faulty[0][-1]<report[0][-1]<=ack[0][-1]<=reserves[1][-1]<end
        assert not any(s==slot and t>ack[0][-1] for _,t,s,o in nand)
        assert arm["retired_slots"]==[slot]
        limits.insert(0,ack[0][-1])
    for j,(res,limit) in enumerate(zip(reserves,limits,strict=True)):
        writes=[(t,o) for a,t,s,o in nand if a=="program-finish" and s==res[2] and res[-1]<=t<=limit]
        length=arm["fault_offset"]+1 if failed and j==0 else arm["source_prefix_pages"]
        assert [o for _,o in writes]==list(range(length)) and writes[-1][0]<limit
        assert not any(a=="sense-issue" and s==res[2] and res[-1]<=t<limit for a,t,s,o in nand)
    for t,g in arm["publication"]["snapshot_times_and_generations"]:
        assert g==int(t>=end)
    return dict(natural_trigger_senses=senses, committed_generation=commits[0][1], commit_ps=end,
                final_destination_last_program_ps=writes[-1][0], wire_status_and_info=report[0][2:4] if report else None)


def check(args):
    canonical=rebuild(args.data,args.index)
    result=json.loads((args.dir/"result.json").read_text())
    reports={}
    for tag, arm in result["arms"].items():
        name=tag.split("-")[0]
        stages,hashes,answer,route,hits=canonical[name]
        assert (arm["route"],arm["answer"],arm["official_top10_hits"])==(route,answer,hits)
        log=args.dir/arm["page_ledger"]
        assert digest(log)==arm["page_ledger_sha256"]
        with gzip.open(log,"rt") as stream:
            rows=list(csv.DictReader(stream,delimiter="\t"))
        cursor=0
        prev=arm["begin_ps"]
        count=Counter()
        for step,stage,ids in stages:
            group=rows[cursor:cursor+len(ids)]
            cursor+=len(ids)
            assert {int(r["page"]) for r in group}==ids and len(group)==len(ids)
            offered=prev
            for row in group:
                p=int(row["page"])
                assert (int(row["step"]),row["stage"])==(step,stage) and row["sha256"]==hashes[p]
                assert int(row["offered_ps"])==offered and int(row["ready_ps"])>=prev
                prev=int(row["ready_ps"])
            count[stage]+=len(ids)
        assert cursor==len(rows)==arm["returned_pages"] and prev-arm["begin_ps"]==arm["query_ps"]
        assert arm["drain_end_ps"]-prev==arm["post_query_drain_ps"]
        physlog=args.dir/arm["publication_ledger"]
        assert digest(physlog)==arm["publication_ledger_sha256"]
        reports[tag]=dict(verified_returns=dict(count), verified_bytes=cursor*PAGE,
                          verified_answer=answer, official_top10_hits=hits,publication=verify_publication(physlog,arm))
    for name in canonical:
        a,b=(result["arms"][name+"-"+s] for s in ("control","retired"))
        assert all(result["deltas_ps"][name][k]==b[k]-a[k] for k in result["deltas_ps"][name])
    sources = {name:digest(args.data/name) for name in
               ("sift_base.fvecs","sift_query.fvecs","sift_groundtruth.ivecs","index/sift")}
    pinned = json.loads((args.index/"metadata.json").read_text())["data_sha256"]
    assert all(pinned[name]==value for name,value in sources.items())
    build = json.loads((args.dir/"provenance.json").read_text())["archived_build_files_sha256"]
    assert build["rolling_page_server"]==result["server_sha256"]
    return dict(input_sha256=sources, server_sha256=result["server_sha256"],
                result_sha256=digest(args.dir/"result.json"), checks=reports)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("/home/kexin/DAC-2027-archive-20261211/data/sift"))
    parser.add_argument("--index",type=Path,default=ROOT/"build/hbf-ftl-audit/sift-1m-check")
    parser.add_argument("--dir",type=Path,default=HERE)
    args=parser.parse_args()
    verified=check(args)
    (args.dir/"independent.json").write_text(json.dumps(verified,indent=2)+"\n")
    print("Checked 2,400 actual page completions, four paths to top-10, and all source-publication histories.")
