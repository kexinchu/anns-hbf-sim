"""Paired native CUDA IVF and exact graph searches of the complete original LAION image."""
import argparse
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

import cupy as cp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from hbf_ftl_address_layout import PAGE, cap_address_space, decode, sha256, trace_counts, write_corpus_image
from hbf_ftl_cuda_closure import CheckedEndpoint, ResidentMedia
from hbf_ftl_cuda_original_sample import CudaReturns, TimedAddressMedia, array_sha


ARMS = ("ivf", "graph-exact")
PROFILE = ("off", "cecc")


def json_sha(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


class Server(TimedAddressMedia):
    def __init__(self, binary, files, target, trace):
        image, payload = files
        command = [str(binary), str(image), "--ftl", "0", "2", "2", "2720000", "20000000",
                   "100000000", "1", "--pool", "3"]
        if target is not None:
            command += ["--cecc-at", str(target), "1"]
        env = {k:v for k,v in os.environ.items() if not k.startswith("HBF_")}
        env.update(HBF_PAYLOAD_IMAGE=str(payload), HBF_FTL_TRACE=str(trace))
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=env, text=True, preexec_fn=cap_address_space)
        self.arrivals = []
        self.payload = True
        self.now = self.senses = self.requests = 0

    def cecc(self):
        self.send("CECC")
        tag, *values = self.receive()
        assert tag == "CECC" and len(values) == 3
        return list(map(int, values))


def fixture(args, arm, graph, queries, base):
    source = graph / f"{arm}-b1-i24-p40-s0-n4-validation-pages.npz"
    n = 1 if arm == "ivf" else 24
    with np.load(source) as f:
        archived_pages = [sorted(map(int, f[f"arr_{i}"])) for i in range(n)]
    group_log = []
    endpoint = CheckedEndpoint(args.archive, graph, arm, 1, 40, 24, graph/"native256.so", None)
    try:
        resident = ResidentMedia(None, args.out, sample=group_log, sample_all=True)
        resident.cuda_gaps = []
        endpoint.graph_trace = []
        result, _ = endpoint.batch(queries, resident, False)
        expect = np.load(graph/f"{arm}-b1-i24-p40-s0-n4096.npy", mmap_mode="r")[0]
        np.testing.assert_array_equal(result[0], expect)
        rounds = [list(map(int,g)) for g in group_log]
        assert [sorted(g) for g in rounds] == archived_pages
        beam = endpoint.graph_trace
        ids = endpoint.hids[0].tolist() if arm == "ivf" else []
        target = next(p for p in rounds[0] if decode(p)[3]<30)
        plan = dict(groups=rounds, cuda_wait_ps=resident.cuda_gaps, candidates=ids,
                    beam=beam, answer=result[0].tolist(), target=target)
        hashes = {page:array_sha(base[2*page:2*page+2]) for g in rounds for page in g}
        assert all(len(set(g)) == len(g) for g in rounds)
        return plan, hashes
    finally:
        endpoint.close()


def trace_audit(raw, evidence, active, target, stats, physical):
    independent, pressure = trace_counts(raw, 0)
    assert independent == physical and stats["refreshes"] == pressure["migration_commits"] == int(active)
    first = target - 64*decode(target)[4]
    retained = {b"CECC-SENSE",b"CECC-HOST",b"START",b"RESERVE",b"COMMIT",b"FG-ISSUE",b"FG-COMPLETE"}
    record = {tag:[] for tag in ("CECC-SENSE","CECC-HOST","START","RESERVE","COMMIT")}
    programs = erases = post_commit_foreground = 0
    prefix_offsets = []
    with raw.open("rb") as src, gzip.open(evidence,"wb",compresslevel=3) as dst:
        for line in src:
            f = line.split()
            if f[0] in retained or (f[:1] == [b"NAND"] and f[1] in
                    (b"sense-issue",b"program-issue",b"program-finish",b"erase-issue",b"erase-finish")):
                dst.write(line)
            tag = f[0].decode()
            if tag in record:
                record[tag].append(list(map(int,f[1:])))
            if f[:2] == [b"NAND",b"program-finish"]:
                programs += 1
                prefix_offsets.append(int(f[8]))
            erases += f[:2] == [b"NAND",b"erase-finish"]
            if tag=="FG-ISSUE" and record["COMMIT"] and int(f[2])//PAGE == target:
                post_commit_foreground += 1
    if active:
        assert len(record["CECC-SENSE"]) == 1 and len(record["CECC-HOST"]) >= 1
        gen = record["CECC-SENSE"][0]
        assert gen[0:2] == [target, first]
        assert all(h[1:4] == [first, 5, gen[3]] for h in record["CECC-HOST"])
        assert min(h[-1] for h in record["CECC-HOST"]) >= gen[-1]
        assert record["START"][0][2] >= min(h[-1] for h in record["CECC-HOST"])
        assert gen[-1] <= record["START"][0][2] < record["COMMIT"][0][2]
        assert record["COMMIT"][0][:2] == [first,1] and post_commit_foreground >= 1
        assert prefix_offsets==list(range(256))
    else:
        assert not any(record.values())
    assert programs==stats["programs"] and erases==stats["erases"]
    return dict(**pressure, trace_sha256=sha256(evidence), stages=record, nand_program_finishes=programs,
                nand_erase_finishes=erases, foreground_reads_of_target_after_commit=post_commit_foreground)


def evaluate(args, graph, q, truth, host, arm, profile, plan, checksums):
    active = profile=="cecc"
    target=plan["target"]
    before=host.mapping(target)
    assert before==(0,*decode(target))
    assert host.cecc()==[0,0,0]
    endpoint=CheckedEndpoint(args.archive, graph, arm, 1, 40, 24, graph/"native256.so", None)
    endpoint.base=None
    assert endpoint.physical_slots is None
    records=[]
    prefix=arm+"-"+profile
    try:
        with gzip.open(args.out/(prefix+"-pages.tsv.gz"),"wt",compresslevel=3) as page_log:
            page_log.write("query\tround\toriginal_page\tround_start_ps\tpage_ready_ps\n")
            for trial in range(2):
                delivery=CudaReturns(host,0,plan,checksums,page_log)
                endpoint.graph_trace=[]
                start=host.now
                answer,times=endpoint.batch(q,delivery,False)
                np.testing.assert_array_equal(answer[0],plan["answer"])
                assert endpoint.graph_trace==plan["beam"]
                assert next(delivery.rounds,None) is None and next(delivery.gaps,None) is None
                assert endpoint.base is None and endpoint.physical_slots is None
                mismatched_ivf_positions=0
                if arm=="ivf":
                    ids=endpoint.hids[0].tolist()
                    assert sorted(ids)==sorted(plan["candidates"])
                    mismatched_ivf_positions=sum(x!=y for x,y in zip(ids,plan["candidates"],strict=True))
                end=host.now
                host.command("DRAIN")
                after=host.mapping(target)
                cecc=host.cecc()
                assert after[0]==int(active) and (after[1:5]!=before[1:5])==active
                assert cecc[0]==cecc[2]==int(active) and (cecc[1]>=1)==active
                records.append(dict(trial=trial,ordered_top10=answer[0].tolist(),matched_ground_truth_ids=len(set(answer[0])&set(truth)),
                    page_returns=delivery.page_reads,rounds=delivery.round_number,changed_issue_order_rounds=delivery.order_changes,
                    live_ivf_reordered_positions=mismatched_ivf_positions, response_ps=end-start,query_start_ps=start,
                    service_media_ps=times["media_ps"],drain_ps=host.now-end,acked_target_map=after,cecc=cecc))
        counters=host.counts(); physical=host.physical_counts(); pool=host.inventory()
        assert pool["live"]==1984 and pool["free"]==pool["spares"]==12 and pool["reserved"]==0 and not counters["inflight"]
    finally:
        endpoint.close()
    return dict(original_target=target,initial_target_map=before,records=records,ftl=counters,physical=physical,pool=pool)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("server","archive","out"):
        ap.add_argument(name,type=lambda s:Path(s).resolve())
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    stamp=monotonic()
    g=args.archive/"graph-v1"
    qp=g/"query.npy"
    query=np.load(qp,mmap_mode="r")[0:1]
    truth=np.load(g/"truth.npy",mmap_mode="r")[0]
    bp=args.archive/"data/base.npy"
    base=np.load(bp,mmap_mode="r")
    assert base.shape==(1_000_000,512) and base.dtype==np.dtype("<f4")
    meta=dict(server_sha256=sha256(args.server),base_sha256=sha256(bp),native_sha256=sha256(g/"native256.so"),
        gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),query=0,query_sha256=array_sha(query),
        geometry=dict(host_channels=2,dies_per_channel=2,banks_per_die=16,pages_per_block=256,
                      frames=8,live_blocks=1984,spares_per_die=3,core_links_per_channel=2),
        original_4KiB_pages=500000,simulation_timing_ps=dict(sense=2720000,program=20000000,erase=100000000),
        ivf_probes=40,ivf_candidates=256,graph_rounds=24,arms={})
    with tempfile.TemporaryDirectory() as tmp, (args.archive/"hbf-gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        files=write_corpus_image(Path(tmp),base,bp)
        prepared={arm:fixture(args,arm,g,query,base) for arm in ARMS}
        for arm,(plan,hashes) in prepared.items():
            with gzip.open(args.out/(arm+"-resident.json.gz"),"wt",compresslevel=3) as f:
                json.dump(dict(**plan,payload_sha256=hashes),f,separators=(",",":"))
            meta["arms"][arm]=dict(checked_round_sets_sha256=json_sha([sorted(v) for v in plan["groups"]]),
                resident_beam_sha256=json_sha(plan["beam"]),reference_cuda_wait_ps=plan["cuda_wait_ps"],
                target=plan["target"],profiles={})
        with ExitStack() as cleanup:
            hosts={}
            for arm in ARMS:
                for profile in PROFILE:
                    trace=Path(tmp)/(arm+"-"+profile+".trace")
                    host=Server(args.server,files,prepared[arm][0]["target"] if profile=="cecc" else None,trace)
                    hosts[arm,profile]=(cleanup.enter_context(host),trace)
            for (arm,profile),(host,trace) in hosts.items():
                assert host.receive()==["READY","8"]
                plan,hashes=prepared[arm]
                print(arm,profile,"ready",flush=True)
                record=evaluate(args,g,query,truth,host,arm,profile,plan,hashes)
                meta["arms"][arm]["profiles"][profile]=record
                print(arm,profile,record["records"][0]["cecc"],record["ftl"],flush=True)
        for arm in ARMS:
            data=meta["arms"][arm]
            for profile in PROFILE:
                rec=data["profiles"][profile]
                record=trace_audit(hosts[arm,profile][1],args.out/(arm+"-"+profile+".events.gz"),
                                   profile=="cecc",data["target"],rec["ftl"],rec["physical"])
                rec["trace"]=record
            off,cecc=(data["profiles"][p] for p in PROFILE)
            assert all(x["ordered_top10"]==y["ordered_top10"] and x["page_returns"]==y["page_returns"]
                       for x,y in zip(off["records"],cecc["records"],strict=True))
    assert meta["server_sha256"]==sha256(args.server)
    meta["wall_s"]=monotonic()-stamp
    (args.out/"result.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("paired CUDA CECC checks passed",meta["wall_s"],flush=True)


if __name__=="__main__":
    main()
