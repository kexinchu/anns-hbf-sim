"""Fix the eight-layer IVF image and query; vary only the age notice lead at the 85 C reference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

import replay


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PIN="be03529181fca4778ea147a24798ca031fad12642e846847c2929d36241d9b29"
REFERENCE_LEADS_US=(500,700,800,825,850,900,1000,1200)
VARIANT="bounded_fine"


def ledger(source,case):
    events=[]
    for line in (source/"trace").open():
        words=line.split()
        if words[0]=="NAND":
            action=words[1]
            if action in ("sense-issue","sense-finish","program-issue","program-finish","erase-issue","erase-finish"):
                t,rid,ch,die,bank,block,row=map(int,words[2:])
                events.append((t,rid,replay.height(ch,die),action,(bank,block,row)))
    for b,record in case["aging"].items():
        h=record["height"]
        due,start,end=[record[k] for k in ("notice_ps","migration_start_ps","publication_ps")]
        # The FTL reserves this die from START to publication. Check actual physical
        # identities/coordinates to separate the target erase and programs from source reads.
        local=[e for e in events if e[2]==h and start<=e[0]<=end]
        starts={}; spans={"sense":0,"program":0,"erase":0}
        ops={k:[] for k in spans}
        for t,rid,_,action,coord in local:
            typ,phase=action.split("-")
            if phase=="issue":
                assert rid not in starts
                starts[rid]=(typ,t,coord)
            else:
                source_type,issued,where=starts.pop(rid)
                assert typ==source_type and where==coord
                spans[typ]+=t-issued
                ops[typ].append((issued,t,coord))
        assert not starts and len(ops["erase"])==1
        rows=8 if h==6 else 2
        assert len(ops["program"])==rows and len(ops["sense"])<=rows
        dest_addr=ops["erase"][0][2][:2]
        assert all(addr[:2]==dest_addr for _,_,addr in ops["program"])
        assert all(addr[:2]!=dest_addr for _,_,addr in ops["sense"])
        assert {addr[2] for _,_,addr in ops["program"]}==set(range(rows))
        remaining=end-start-sum(spans.values())
        assert remaining>=0
        hard=record["ideal_continuous_hard_deadline_ps"]
        record.update(actual_wall_budget_at_notice_ps=hard-due,ftl_wait_before_start_ps=start-due,
                      migration_service_ps=end-start,physical_operation_counts={k:len(v) for k,v in ops.items()},
                      physical_operation_service_ps=spans,other_serial_service_ps=remaining,
                      destination_bank_block=list(dest_addr),typed_destination_erase_before_first_program=True)
        assert ops["erase"][0][1]<=min(t for t,_,_ in ops["program"])
        assert (hard-due)-(start-due)-(end-start)==record["continuous_wall_slack_at_publish_ps"]


def simulate(options,lead):
    args=SimpleNamespace(work=options.work/str(lead),server=options.server,
                         closure=options.closure,vectors=options.vectors)
    supplied=replay.prepare(args,"ivf")
    if not options.reuse:
        replay.run_case(args,"ivf",VARIANT,lead_ps=lead*10**6)
    root=args.work/"ivf"
    case=replay.audit(root,"ivf",VARIANT,options.binary_sha,*supplied,lead_ps=lead*10**6)
    ledger(root/VARIANT,case)
    case["history_sha256"]=replay.sha(root/VARIANT/"history")
    case["all_aged_sources_timely"]=case["continuous_late_aged_sources"]==0
    return lead,case


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server",type=Path,default=ROOT/"build/hbf-ftl-audit/ftl-extended/release/rolling_page_server")
    p.add_argument("--expected-sha256",default=PIN)
    p.add_argument("--closure",type=Path,default=ROOT/"build/hbf-ftl-audit/laion-cuda-physical-verified")
    p.add_argument("--vectors",type=Path,default=ROOT/"build/laion-ivf/graph-v1")
    p.add_argument("--work",type=Path,default=ROOT/"build/hbf-ftl-audit/laion-retention-lead")
    p.add_argument("--out",type=Path,default=HERE/"ivf-lead-sweep.json")
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--reuse",action="store_true")
    a=p.parse_args()
    a.binary_sha=replay.sha(a.server)
    assert a.binary_sha==a.expected_sha256
    with ThreadPoolExecutor(a.jobs) as ex:
        results=dict(ex.map(lambda n:simulate(a,n),REFERENCE_LEADS_US))
    assert replay.sha(a.server)==a.binary_sha
    ref=results[700]
    for k in ("top10","source_sha256","ordered_rounds_digest","protocol_sha256","profile_sha256","history_sha256",
              "archived_compute_waits_including_protocol_ticks_ps","post_drain_verified_mappings"):
        assert all(r[k]==ref[k] for r in results.values()),k
    assert all(r["ftl"][:4]==ref["ftl"][:4] for r in results.values())
    original=json.loads((HERE/"result.json").read_text())
    prior=original["cases"]["ivf"]["bounded_fine"]
    repeat_keys=("query_media_wait_ps","query_foreground_window_ps","ordered_rounds_digest","source_sha256",
                 "top10","ftl","rd_phys","ret_late","per_layer_senses_programs_erases")
    comparison={k:prior[k]==ref[k] for k in repeat_keys}
    prior_by_height={r["height"]:r for r in prior["aging"].values()}
    for r in ref["aging"].values():
        old=prior_by_height[r["height"]]
        comparison["aged-source-times-height-"+str(r["height"])]=all(old[k]==r[k] for k in
            ("notice_ps","migration_start_ps","publication_ps","ideal_continuous_hard_deadline_ps"))
    out={"server_sha256":a.binary_sha,"paired_old_700us_server_sha256":original["server_sha256"],
         "paired_old_700us_identical_fields":comparison,"reference_leads_us":list(REFERENCE_LEADS_US),
         "source_initial_reference_ps_remaining":{str(h):replay.NOTICE["ivf"][h]+replay.LEAD for h in (6,7)},
         "protocol":"Every arm uses the same q0, page bytes, source snapshot ages, 8-layer thermal profile, arrivals and frozen CUDA waits; only --retention-lead changes. Independent temperatures and ages are reconstructed from each arm's endogenous NAND issue timeline. Positive wall slack means timely publication. Cases are distinct configured 85 C equivalent leads in microseconds; there is no assumed interpolation between them.",
         "cases":results}
    a.out.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
