"""Independent OCP §5.7 address oracle and original exported-slot relocation audit."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
CAL = HERE.parent
ROOT = CAL.parent
BUILD = ROOT / "build/hbf-ftl-audit"
DEFAULT = BUILD / "rolling_page_server-release-be035291"
SHA = "be03529181fca4778ea147a24798ca031fad12642e846847c2929d36241d9b29"
PDF_SHA = "307531eb8053f00cbeccbc907ddff0a9c4fe6f9d0066a077ce33b0ac99312da3"
PAGE, HOST = 4096, 64


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def rewrite_span(global_byte, channels=16, r1=1, r2=16, r3=256):
    """Return OCP local DLU, host global page, and device tuple for the original exported block."""
    global_page, byte = divmod(global_byte, PAGE)
    first_dlu, channel = divmod(global_page, channels)
    r4 = PAGE // HOST
    r5 = r1 * r2  # Chosen page-round-robin striping within a channel.
    a1 = first_dlu * r4 + byte // HOST  # channel-local 64-byte address
    l1 = a1 // r4
    b1, within = divmod(l1, r3 * r5)
    lane = within % r5
    die, bank = divmod(lane, r2)
    l2 = b1 * r3 * r5 + lane
    return [(l2 + j*r5, (l2 + j*r5)*channels + channel,
             (channel, die, bank, b1, j)) for j in range(r3)]


def fixture(binary, directory, length, cache=False):
    # Nonzero channel, bank, block, triggering page and 64B-sector offset catch unit errors.
    first = 65589
    span = rewrite_span((first + 3*256)*PAGE + 64)
    assert span[0] == (4099, first, (5, 0, 3, 1, 0)) and span[-1][0] == 8179
    source = [row[1] for row in span]
    base = directory / f"{length}-{'cache' if cache else 'warning'}"
    image, payload, trace = [base.with_suffix(ext) for ext in (".pages", ".payload", ".trace")]
    image.write_text("".join(f"{page}\n" for page in source[:length]))
    def page_data(i):
        return hashlib.shake_256(f"original-page-{i}".encode()).digest(PAGE) if i < 4 else bytes(PAGE)
    payload.write_bytes(b"".join(page_data(i) for i in range(length)))
    options = ["--ocp-512gib","--frames","64","--pool","3"]
    if not cache:
        options += ["--disturb-headroom","--cecc-at",str(source[3]),"1"]
    command = [str(binary),str(image),"--ftl",("8" if cache else "336"),"1","1",
               "2720000","75000000","2000000000","3",*options]
    if cache:
        requests = [(source[3]*PAGE+i*HOST, HOST) for i in range(64)]
        lines = [f"READ rolling 1 {addr} {length}" for addr,length in requests]
    else:
        requests = [(source[3]*PAGE+HOST,HOST)] + [(p*PAGE,PAGE) for p in source[:4]]
        lines = [f"READ rolling 1 {requests[0][0]} {HOST}","DRAIN"]
        lines += [f"READ rolling 1 {a} {n}" for a,n in requests[1:]]
    commands = [f"MEDIA-MAP {source[3]}",*lines,"DRAIN",f"MEDIA-MAP {source[3]}",
                "FTL","CECC","RD-PHYS","MAINT","QUIT"]
    proc = subprocess.run(command,input="\n".join(commands)+"\n",text=True,capture_output=True,
                          timeout=90,check=True,env={**os.environ,"HBF_PAYLOAD_IMAGE":str(payload),"HBF_FTL_TRACE":str(trace)})
    rows = [s.split() for s in proc.stdout.splitlines()]
    events = [s.split() for s in trace.read_text().splitlines()]
    def values(items, tag):
        return [list(map(int,s[1:])) for s in items if s[0] == tag]
    def nand(action):
        return [tuple(map(int,s[4:9])) for s in events if s[:2]==["NAND",action]]
    returns = [s for s in rows if s[0]=="PAGE"]
    assert len(returns) == len(requests)
    for (address,n),s in zip(requests,returns):
        assert [address,n] == list(map(int,s[1:3]))
        p,offset = divmod(address, PAGE)
        assert bytes.fromhex(s[4]) == page_data(source.index(p))[offset:offset+n]
    before,after = values(rows,"MEDIA-MAP")
    assert tuple(before[2:]) == span[3][2] and before[1]==0
    counts, = values(rows,"FTL")
    rd, = values(rows,"RD-PHYS")
    issued = nand("program-issue")
    assert issued == nand("program-finish")
    data = dict(checked_foreground_requests=len(requests),checked_foreground_bytes=sum(n for _,n in requests),
                source_first_global_page=first,source_first_local_dlu=span[0][0],
                source_last_global_page=span[-1][1],source_last_local_dlu=span[-1][0],
                mapped_trigger_before=before,mapped_trigger_after=after,ftl=counts,rd_phys=rd)
    if cache:
        assert not issued and counts[:5] == [0]*5 and rd[:3] == [1,0,1] and before==after
        return data
    reserve, = values(events,"RESERVE")
    assert reserve[0] == reserve[1] == first and reserve[2] != first
    destination = rewrite_span(reserve[2]*PAGE)
    assert issued == [r[2] for r in destination[:length]]
    assert tuple(after[2:]) == destination[3][2] and after[1] == 1
    assert set(issued).isdisjoint(row[2] for row in span)
    assert counts[:4] == [1,length,length,1] and counts[5] == 0
    start, = values(events,"START")
    commit, = values(events,"COMMIT")
    maint, = values(rows,"MAINT")
    assert commit[2] - start[2] == maint[1]
    notices = values(events,"CECC-HOST")
    assert len(notices)==1 and notices[0][2:4]==[5,2]
    data.update(prefix_pages=length,original_block_literal_programs=256,
                missing_count_relative_to_full_write_length=256-length,
                writes_to_original_exported_block=0,destination_first_global_page=reserve[2],
                destination_first_local_dlu=destination[0][0],destination_last_program_page=issued[-1][-1],
                active_refresh_ps=maint[1],cecc_status_reason=notices[0][2:4])
    return data


def length_delta(ftl):
    assert ftl["inflight"] == 0
    full = 256 * ftl["refreshes"]
    programmed = ftl["programs"]
    assert 0 <= programmed <= full and programmed==ftl["copy_reads"]
    return dict(commits=ftl["refreshes"],archived_programs=programmed,
                same_commits_full_block_programs=full,additional_programs=full-programmed)


def workloads():
    sift = {}
    for path in sorted((CAL/"sift-hbf-service-distribution").glob("*-x*.json")):
        data = read(path)
        total = length_delta(data["ftl"])
        # Only intervals without inflight work at either boundary permit per-query attribution.
        bounded = [r for r in data["queries"] if not (r["inflight_begin"] or r["inflight_end"])]
        shorter = {r["qid"]:256*r["commits"]-r["migration_programs"] for r in bounded
                   if 256*r["commits"] != r["migration_programs"]}
        assert all(delta>0 for delta in shorter.values())
        sift[path.stem] = dict(**total,per_query_definite_short_program_counts=shorter,
                               queries_crossing_a_migration_boundary=len(data["queries"])-len(bounded))
    assert len(sift)==12
    traces = {}
    # One query per wordline fixture; physical issue details are independently reconstructed.
    records=read(CAL/"laion-wordline/result.json")["records"]
    for name,record in records.items():
        path = CAL / "laion-wordline" / record["events"]
        assert sha(path)==record["events_sha256"]
        active, lengths = {}, []
        with gzip.open(path,"rt") as f:
            for line in f:
                s=line.split()
                if s[0]=="RESERVE":
                    logical,source,dest=map(int,s[1:4])
                    src = rewrite_span(source*PAGE,2,2)
                    dst = rewrite_span(dest*PAGE,2,2)
                    assert logical not in active and src[0][2]!=dst[0][2]
                    active[logical]=(src,dst,[])
                elif s[:2]==["NAND","program-finish"]:
                    address=tuple(map(int,s[4:9]))
                    hit=[a for a in active.values() if a[1][0][2][:4]==address[:4]]
                    assert len(hit)==1
                    hit[0][2].append(address)
                elif s[0]=="COMMIT":
                    logical=int(s[1])
                    src,dst,issued=active.pop(logical)
                    assert issued == [r[2] for r in dst[:len(issued)]] and len(issued)>0
                    lengths.append((logical,len(issued)))
        assert not active
        delta=length_delta(record["ftl"])
        assert len(lengths)==delta["commits"] and sum(n for _,n in lengths)==delta["archived_programs"]
        traces[name]=dict(**delta,committed_prefix_histogram=dict(Counter(n for _,n in lengths)),
                          shorter_source_blocks=[l for l,n in lengths if n<256])
    arrivals={k:length_delta(v["stats"]) for k,v in read(CAL/"laion-query-arrivals/result.json")["cases"].items()}
    transient={}
    transient_cases=read(CAL/"laion-retention-transient/result.json")["cases"]
    for method, variants in transient_cases.items():
        transient[method]={}
        for variant, data in variants.items():
            commits,reads,programs,erases,_,inflight=data["ftl"]
            assert erases==commits==data["all_drained_commits"] and reads==programs
            assert sum(layer[1] for layer in data["per_layer_senses_programs_erases"])==programs
            transient[method][variant]=length_delta(dict(inflight=inflight,refreshes=commits,
                                                          programs=programs,copy_reads=reads))
        fresh=transient[method]["cold_age"]
        for variant, item in transient[method].items():
            if variant!="cold_age":
                assert item["commits"]-fresh["commits"]==2
                assert item["archived_programs"]-fresh["archived_programs"]==10
    cecc={}
    for method,entry in read(CAL/"laion-cecc/result.json")["arms"].items():
        cecc[method]={case:length_delta(data["ftl"]) for case,data in entry["profiles"].items()}
    return dict(sift_128=sift,laion_q0_wordline=traces,laion_q0_graph_q1_ivf_open_offers=arrivals,
                laion_q0_sparse_retention=transient,laion_q0_cecc_full_corpus=cecc)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server",type=Path,default=DEFAULT)
    parser.add_argument("--out",type=Path,default=HERE/"result.json")
    args=parser.parse_args()
    assert sha(args.server)==SHA and sha(BUILD/"external-reference/ocp-v070.pdf")==PDF_SHA
    with tempfile.TemporaryDirectory() as temp:
        cases={n:fixture(args.server,Path(temp),n) for n in (4,232,256)}
        cache=fixture(args.server,Path(temp),4,cache=True)
    result=dict(binary_sha256=SHA,official_pdf_sha256=PDF_SHA,
                inputs=dict(geometry=dict(channels=16,dies_per_channel=1,banks_per_die=16,
                             block_pages=256,local_stripe_dlus=16,host_interleave_bytes=PAGE),
                            ps=dict(sense=2720000,program=75000000,erase=2000000000)),
                known_warning_cases=cases,cache_unit_diagnostic=cache,archived_workloads=workloads(),
                scope="Full-length counts condition on the archived number of commits. They only compare write lengths; address, source acquisition, scheduling and timing can change with an in-place implementation. The padded real runs still relocate to a different exported block. This simulation does not specify how nonexistent source pages would be acquired by compliant host software.")
    args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
