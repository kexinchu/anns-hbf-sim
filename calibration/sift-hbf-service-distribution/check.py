"""Independently derive SIFT ordered frontiers, full-page digests and exact ground truth."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=Path("/home/kexin/DAC-2027-archive-20261211/data/sift")
BUILD=ROOT/"build/hbf-ftl-audit"
SEED=20261212
N=128


def file_hash(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def texmex(path,width,dtype):
    raw=np.memmap(path,dtype="<i4",mode="r").reshape(-1,width+1)
    assert np.all(raw[:,0]==width)
    return raw[:,1:].view(dtype)


def l2(rows,query):
    d=rows.astype(np.int32)-query.astype(np.int32)
    return np.einsum("ij,ij->i",d,d,dtype=np.int64)


def official_distances(vectors,queries,truth,qids):
    probe=np.ascontiguousarray(queries[qids])
    assert np.array_equal(probe,probe.astype(np.uint8))
    qnorm=np.einsum("ij,ij->i",probe,probe)
    best=np.full((101,len(qids)),np.inf,dtype=np.float32)
    for first in range(0,len(vectors),8192):
        data=np.ascontiguousarray(vectors[first:first+8192])
        assert np.array_equal(data,data.astype(np.uint8))
        # Each coordinate is an integer in [0,255]. Every positive partial dot or
        # squared norm is <= 128*255^2, and two such terms still fit exactly in FP32.
        d=np.einsum("ij,ij->i",data,data)[:,None]+qnorm[None,:]-2*(data@probe.T)
        best=np.partition(np.concatenate((best,np.partition(d,100,axis=0)[:101])),100,axis=0)[:101]
    best.sort(axis=0)
    result={}
    for col,qid in enumerate(qids):
        official=truth[qid]
        assert len(set(official))==100
        ds=l2(vectors[official],queries[qid])
        assert np.array_equal(np.sort(ds),best[:100,col])
        cutoff=int(best[9,col])
        result[int(qid)]=dict(kth_loss=cutoff,top10_boundary_tie=bool(best[10,col]==cutoff),
                              top100_distances_match=True,official_first10_distances_valid=bool(np.all(ds[:10]<=cutoff)))
        assert result[int(qid)]["official_first10_distances_valid"]
    return result


def read_graph(path, n):
    with path.open("rb") as source:
        total,max_degree,entry,frozen=struct.unpack("<QIIQ",source.read(24))
    assert path.stat().st_size==total and max_degree==32 and frozen==0
    words=np.memmap(path,dtype="<u4",mode="r",offset=24)
    offset=np.empty(n+1,dtype=np.int64)
    p=0
    for i in range(n):
        offset[i]=p
        degree=int(words[p])
        assert 0<degree<=max_degree
        p+=degree+1
    offset[-1]=p
    assert p==len(words)
    return entry,words,offset


def ivf(q,vectors,centers,nodes,starts):
    cs=np.sum((centers-q)**2,axis=1)
    probes=sorted(range(len(centers)),key=lambda c:(cs[c],c))[:8]
    candidates=np.concatenate([nodes[starts[c]:starts[c+1]] for c in probes])
    coarse=l2(vectors[candidates,::4],q[::4])
    keep=candidates[sorted(range(len(candidates)),key=lambda i:(coarse[i],candidates[i]))[:256]]
    exact=l2(vectors[keep],q)
    answer=sorted(zip(exact,keep))[:10]
    return [keep],[int(i) for _,i in answer]


def graph(q,vectors,entry,words,offset):
    scored={entry:int(l2(vectors[entry:entry+1],q)[0])}
    expanded=set()
    groups=[[entry]]
    for _ in range(16):
        # Distinct implementation: keep a sorted distance-ID pair list, and track
        # membership in the score dictionary rather than copying the simulator's frontier.
        ranked=sorted((d,i) for i,d in scored.items())[:64]
        parent=[i for _,i in ranked if i not in expanded][:2]
        if not parent:
            break
        expanded.update(parent)
        neighbors=set()
        for i in parent:
            neighbors.update(words[offset[i]+1:offset[i+1]].tolist())
        new=sorted(i for i in neighbors if i not in scored)
        if new:
            groups.append(new)
            scored.update(zip(new,map(int,l2(vectors[new],q)),strict=True))
    return groups,[i for _,i in sorted((d,i) for i,d in scored.items())[:10]]


def describe(groups,answer,vectors,q,official,cutoff):
    digest=hashlib.sha256()
    frontiers=[]
    for ids in groups:
        ids=np.asarray(ids,dtype="<u4")
        pages=sorted({int(i)//8 for i in ids})
        digest.update(struct.pack("<I",len(pages)))
        for p in pages:
            digest.update(struct.pack("<I",p))
            digest.update(vectors[p*8:p*8+8].tobytes())
        frontiers.append([len(pages),hashlib.sha256(ids.tobytes()).hexdigest()])
    return dict(answer=answer,official_hits=len(set(answer)&set(official[:10])),
                hits_accepting_kth_distance_ties=int(np.sum(l2(vectors[answer],q)<=cutoff)),
                pages=sum(n for n,_ in frontiers),frontier=frontiers,payload_sha256=digest.hexdigest())


def build_expectation(args):
    vectors=texmex(args.data/"sift_base.fvecs",128,"<f4")
    queries=texmex(args.data/"sift_query.fvecs",128,"<f4")
    truth=texmex(args.data/"sift_groundtruth.ivecs",100,"<i4")
    qids=np.random.default_rng(SEED).permutation(len(queries))[:N]
    assert not set(qids)&{0,1,2,3}
    centers=np.load(args.sift/"centers.npy")
    nodes=np.load(args.sift/"by-cell.npy")
    starts=np.load(args.sift/"starts.npy")
    meta=json.loads((args.sift/"metadata.json").read_text())
    hashes={f:file_hash(args.data/f) for f in ("sift_base.fvecs","sift_query.fvecs","sift_groundtruth.ivecs","index/sift")}
    assert all(meta["data_sha256"][f]==h for f,h in hashes.items())
    labels=np.full(len(vectors),-1,dtype="<i4")
    labels[nodes]=np.repeat(np.arange(len(centers)),np.diff(starts))
    assert np.all(labels>=0) and hashlib.sha256(labels.tobytes()).hexdigest()==meta["labels_sha256"]
    assert hashlib.sha256(centers.tobytes()).hexdigest()==meta["centers_sha256"]
    exact=official_distances(vectors,queries,truth,qids)
    graph_source=read_graph(args.data/"index/sift",len(vectors))
    result={arm:{} for arm in ("ivf","graph")}
    for ix in qids:
        i=int(ix)
        q=queries[i]
        for arm,method,params in (("ivf",ivf,(centers,nodes,starts)),("graph",graph,graph_source)):
            groups,answer=method(q,vectors,*params)
            result[arm][i]=describe(groups,answer,vectors,q,truth[i],exact[i]["kth_loss"])
    report=dict(qids=qids.tolist(),input_hashes=hashes,official_truth=exact,reference=result,
                independent_inputs="Original header-bearing fvecs/ivecs, original variable-length graph and re-derived offsets, IVF centers/order with verified assignment fingerprint. No replay functions, server output, vector media image or stored 32-coordinate codes used.")
    args.expected.parent.mkdir(parents=True,exist_ok=True)
    args.expected.write_text(json.dumps(report,separators=(",",":"))+"\n")


def audit_service(run, pages):
    # The independent frontier audit supplies foreground page count. Successful
    # FTL copy reads are the other HBM clients, irrespective of NAND sense hits.
    ftl = run["ftl"]
    rd = run["physical"]
    assert run["server_sha256"] == "f0146013d1106bddcbbc51ee9d1c0b2df721688d8c51621cf5d00cfd6dad421d"
    assert run["media_timing"] == [1, 1, 2720000, 75000000, 2000000000, 3]
    assert run["query_seed"] == SEED and run["frames"] == 64
    assert not ftl["inflight"] and not run["final_pool"]["reserved"]
    assert ftl["copy_reads"] == ftl["programs"] and ftl["copy_senses"] == rd["copy_senses"]
    assert rd["total_senses"] == rd["demand_senses"] + rd["copy_senses"]
    assert rd["senses_above_x"] == 0 and rd["epochs_exceeding_x"] == 0
    if run["threshold"]:
        assert rd["peak_per_erase_epoch"] <= run["threshold"]
    else:
        assert ftl["refreshes"] == ftl["copy_reads"] == ftl["erases"] == 0
    assert run["drained_ps"] >= run["query_end_ps"]
    assert sum(r["duration_ps"] for r in run["queries"]) == run["query_end_ps"]
    assert sum(r["commits"] for r in run["queries"]) <= ftl["refreshes"]
    demand, maintenance = (n * (4096 // 32) * 2 for n in (pages, ftl["copy_reads"]))
    assert run["hbm_bursts"] == demand + maintenance
    if "hbm_stage" in run:
        stage = run["hbm_stage"]
        assert stage["stacks"] == run["stacks"] and stage["burst_bytes"] == 32
        assert stage["demand_bursts"] == demand and stage["migration_bursts"] == maintenance
        assert sum(stage["per_lane_bursts"]) == demand + maintenance
        lanes = stage["stacks"] * stage["channels_per_stack"] * stage["pseudochannels_per_channel"]
        assert len(stage["per_lane_bursts"]) == len(stage["per_lane_busy_ps"]) == lanes
        # A 4096-byte aligned frame contains 16 whole 256-byte interleave
        # units. With one stack it spans each lane once, even after the lane
        # rotation in the pinned HBM address decoder. With two it spans half.
        assert (stage["channels_per_stack"], stage["pseudochannels_per_channel"],
                stage["interleave_bytes"]) == (8, 2, 256)
        visits_per_lane_per_page = 2 * stage["interleave_bytes"] // stage["burst_bytes"]
        for n, busy_ps in zip(stage["per_lane_bursts"], stage["per_lane_busy_ps"], strict=True):
            assert (n > 0) == (busy_ps > 0)
            assert n % visits_per_lane_per_page == 0
            if stage["stacks"] == 1:
                assert n == (pages + ftl["copy_reads"]) * visits_per_lane_per_page

    return dict(foreground_pages=pages, migration_pages=ftl["copy_reads"],
                foreground_hbm_bursts=demand, migration_hbm_bursts=maintenance,
                reported_hbm_bursts=run["hbm_bursts"], lane_counts_archived="hbm_stage" in run)


def verify(args):
    expected=json.loads(args.expected.read_text())
    qids=expected["qids"]
    truth=expected["official_truth"]
    present={}
    missing=[]
    for mode in ("ivf","graph"):
        for order,stacks in (("forward",1),("forward",2),("reverse",1)):
            for x in (0,336):
                name=f"{mode}-{order}-s{stacks}-x{x}"
                f=args.out/(name+".json")
                if not f.exists():
                    missing.append(name)
                    continue
                run=json.loads(f.read_text())
                assert all(run["inputs"]["data_sha256"][k]==h for k,h in expected["input_hashes"].items())
                assert (run["mode"],run["ordering"],run["stacks"],run["threshold"])==(mode,order,stacks,x)
                rows=run["queries"]
                assert [r["qid"] for r in rows]==(qids if order=="forward" else qids[::-1])
                pages=frontiers=raw_hits=tie_hits=0
                for r in rows:
                    ref=expected["reference"][mode][str(r["qid"])]
                    for key in ("answer","pages","payload_sha256","official_hits"):
                        assert r[key]==ref[key],(name,r["qid"],key)
                    assert [[n,h] for n,t,h in r["frontier"]]==ref["frontier"]
                    assert sum(t for n,t,h in r["frontier"])==r["duration_ps"]
                    pages+=ref["pages"];frontiers+=len(ref["frontier"])
                    raw_hits+=ref["official_hits"];tie_hits+=ref["hits_accepting_kth_distance_ties"]
                present[name]=dict(queries=len(rows),ordered_answers=len(rows),ordered_frontiers=frontiers,
                    complete_4KiB_page_returns=pages,official_hits=raw_hits,hits_accepting_cutoff_ties=tie_hits,
                    hbm=audit_service(run, pages), run_sha256=file_hash(f))
    report=dict(expected_sha256=file_hash(args.expected),sample_seed=SEED,expected_query_count=N,
                expected_run_count=12,checked_run_count=len(present),complete=not missing,missing_runs=missing,
                original_inputs_sha256=expected["input_hashes"],official_top100_distance_multisets_verified=len(truth),
                queries_with_tie_at_10_11=[q for q in qids if truth[str(q)]["top10_boundary_tie"]],
                all_query_ids_outside_prior_0_to_3=not bool(set(qids)&{0,1,2,3}),
                expected_method_totals={m:dict(groups=sum(len(r["frontier"]) for r in rows.values()),
                    pages=sum(r["pages"] for r in rows.values()),official_hits=sum(r["official_hits"] for r in rows.values()))
                    for m,rows in expected["reference"].items()},
                per_run=present)
    if missing and not args.available:
        raise RuntimeError(f"{len(missing)} of 12 runs are pending; pass --available for a partial audit.")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "independent.json"
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(report,indent=2)+"\n")
    temp.replace(path)
    print(f"Verified {len(present)}/12 runs; kth-boundary ties={report['queries_with_tie_at_10_11']}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--sift",type=Path,default=BUILD/"sift-1m-check")
    p.add_argument("--out",type=Path,default=HERE)
    p.add_argument("--expected",type=Path,default=BUILD/"sift-service-distribution-audit/expected.json")
    p.add_argument("--prepare",action="store_true",help="Rebuild and write the independent expectation, then exit.")
    p.add_argument("--available",action="store_true",help="Emit a partial report if any of the 12 runs is missing.")
    args=p.parse_args()
    if args.prepare or not args.expected.exists():
        build_expectation(args)
    if not args.prepare:
        verify(args)
