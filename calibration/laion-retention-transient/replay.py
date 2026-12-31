"""Verify transient 8-layer retention under two frozen, original-address LAION q0 workloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib import util
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = util.spec_from_file_location("stack", HERE.parent / "laion-stack-channels/replay.py")
stack = util.module_from_spec(spec)
spec.loader.exec_module(stack)
PS_MS = 10**9
DAY = 86_400_000 * PS_MS
LEAD = 700_000_000
# Both workloads actually address a 2-page prefix at height 7 and an 8-page prefix at height 6.
BLOCK_HEIGHT = {295011: 7, 491632: 6}
# The history is given at workload READY. Notice levels bracket foreground demand
# using the constant top drive and the real archived q0 phase start for each algorithm.
NOTICE = {"ivf": {6: 19_000_000_000, 7: 22_400_000_000},
          "graph-exact": {6: 1_090_000_000, 7: 1_240_000_000}}
ARMS = {"ivf": 3, "graph-exact": 5}
MODES = {"cold_age": ("bounded", 125_000_000), "bounded_fine": ("bounded", 125_000_000),
         "bounded_coarse": ("bounded", 2_000_000_000), "sampled_coarse": ("sampled", 2_000_000_000)}
ENERGY_PJ = {"sense-issue": 10_000, "program-issue": 100_000, "erase-issue": 200_000}
LAYER_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]
sha = stack.archive.sha


def height(ch, die):
    return LAYER_ORDER[ch * 4 + die]


def prepare(args, arm):
    root = args.work/arm
    rounds, pages, answer = stack.archive.prepare_input(args.closure, root, arm)
    data = json.loads((args.closure/arm/"result.json").read_text())
    qpair = stack.npy_prefix(args.vectors/"query.npy", "<f4", 512, 4096)
    assert hashlib.sha256(qpair).hexdigest() == data["queries_sha256"]
    assert answer == list(struct.unpack("<10q", stack.npy_prefix(args.vectors/"truth.npy", "<i8", 10, 80)))
    assert all((b+128) in pages or (b+7*128) in pages for b in BLOCK_HEIGHT)
    rows = (root/"local.protocol").read_text().splitlines()
    assert rows[-3:] == ["RD-PHYS", "DRAIN", "QUIT"]
    targets = [b + (1 if h == 7 else 7)*128 for b,h in BLOCK_HEIGHT.items()]
    verify = "READ rolling 2 " + " ".join(f"{p*4096} 4096" for p in targets)
    rows = rows[:-3] + ["RET", "WAIT 12000000000", "DRAIN", "RET-CLOCK", "FTL", "RET", "RET-LATE",
                         "RD-PHYS", *[f"THERM {i}" for i in range(8)],
                         *[f"MAP {p}" for p in targets], verify, "QUIT"]
    (root/"protocol").write_text("\n".join(rows)+"\n")
    return rounds, pages, answer, np.frombuffer(qpair[:2048], dtype="<f4").astype(np.float64)


def run_case(args, arm, variant, *, lead_ps=LEAD):
    binary_sha=sha(args.server)
    root = args.work/arm
    dest = root/variant
    dest.mkdir(parents=True, exist_ok=True)
    mode, step = MODES[variant]
    (dest/"thermal").write_text(
        "layers 8 ambient_mC 85000 capacity_nJ_per_K 1000 vertical_uW_per_K 10000 "
        f"sink_uW_per_K 10000 sample_ps {step} sense_pJ 10000 program_pJ 100000 erase_pJ 200000 "
        "lane_layers 0 2 4 6 1 3 5 7 layer_power_uW 0 0 0 0 0 0 0 20000\n")
    cmd = [args.server, root/"corpus.pages", "--ftl", ARMS[arm], 4, 1, 2720000, 20000000,
           100000000, 1, "--host-channels", 2, "--ocp-single-stack", "--pool", 3,
           "--retention", DAY, 85000, 1040, "--retention-lead", lead_ps, "--thermal-profile",
           dest/"thermal", "--retention-thermal", mode]
    if variant != "cold_age":
        history = dest/"history"
        history.write_text("".join(f"{b} {DAY-LEAD-NOTICE[arm][h]}\n" for b,h in BLOCK_HEIGHT.items()))
        cmd += ["--retention-history", history]
    cmd = list(map(str,cmd))
    (dest/"argv.json").write_text(json.dumps(cmd)+"\n")
    env = {k:v for k,v in os.environ.items() if not k.startswith("HBF_")}
    env.update(HBF_FTL_TRACE=str(dest/"trace"), HBF_PAYLOAD_IMAGE=str(root/"q0.payload.bin"))
    with (root/"protocol").open() as src, (dest/"stdout").open("w") as out, (dest/"stderr").open("w") as err:
        subprocess.run(cmd, stdin=src, stdout=out, stderr=err, env=env, check=True, timeout=1800)
    assert sha(args.server)==binary_sha
    (dest/"receipt.json").write_text(json.dumps({"binary_sha256":binary_sha, "argv_sha256":sha(dest/"argv.json"),
         "stdout_sha256":sha(dest/"stdout"),"trace_sha256":sha(dest/"trace"),"protocol_sha256":sha(root/"protocol"),
         "profile_sha256":sha(dest/"thermal"),"history_sha256":sha(dest/"history") if variant!="cold_age" else None,
         "payload_sha256":sha(root/"q0.payload.bin")},indent=2)+"\n")
    print(arm, variant, "returned", flush=True)


def parse_responses(root, dest, rounds, pages, answer, query):
    fixture=(root/"q0.payload.bin").read_bytes()
    expected={p:fixture[i*4096:(i+1)*4096] for i,p in enumerate(pages)}
    result={"rounds":[], "thermal":{}, "late_map":{}, "ret":[]}
    fetched={}
    candidates=[]
    initial={}
    checked_post=set()
    previous=0
    for line in (dest/"stdout").open():
        cmd,*v=line.split()
        if cmd=="MAP":
            p,g,*coord=map(int,v)
            if "snapshot_end_ps" not in result:
                assert g==0 and p not in initial
                initial[p]=coord
            else:
                assert initial[p][:2]==coord[:2]
                result["late_map"][p]=[g,*coord]
        elif cmd=="BEGIN":
            assert v==["0"] and set(initial)==set(pages)
        elif cmd=="WAIT":
            now=int(v[0])
            assert now>previous
            previous=now
        elif cmd=="PAGE":
            addr,size,t=map(int,v[:3]); p,off=divmod(addr,4096); raw=bytes.fromhex(v[3])
            assert not off and raw==expected[p] and size==len(raw)==4096 and p not in fetched
            fetched[p]=raw
            if "snapshot_end_ps" in result:
                checked_post.add(p)
            else:
                vs=np.frombuffer(raw,dtype="<f4").reshape(2,512)
                for j,s in enumerate(np.sum(np.square(vs-query),axis=1)):
                    candidates.append((float(s),p*2+j))
        elif cmd=="READ":
            now=int(v[0])
            if "snapshot_end_ps" not in result:
                batch=rounds[len(result["rounds"])]
                assert set(batch)==set(fetched)
                buf=hashlib.sha256()
                for p in batch:
                    buf.update(struct.pack("<Q",p)); buf.update(fetched[p])
                result["rounds"].append([len(batch),now-previous,buf.hexdigest()])
            fetched.clear()
            previous=now
        elif cmd=="DRAIN":
            result["snapshot_end_ps"]=int(v[0])
            previous=int(v[0])
        elif cmd=="RET":
            result["ret"].append(list(map(int,v)))
            if len(result["ret"])==1:
                result["query_end_ps"]=previous
        elif cmd=="THERM":
            result["thermal"][int(v[0])]=(int(v[1]),float(v[2]),list(map(int,v[3:])))
        elif cmd in ("RD-PHYS","FTL","RET-LATE"):
            result[cmd]=list(map(int,v))
        elif cmd=="RET-CLOCK":
            result[cmd]=v[0]
        elif cmd=="READY":
            assert int(v[0])==8
        else:
            raise ValueError(cmd)
    result["cpu_top10"]=[x[1] for x in sorted(candidates)[:10]]
    assert result["cpu_top10"]==answer
    assert len(candidates)==2*len(pages) and len(result["rounds"])==len(rounds)
    assert checked_post==set(result["late_map"]) and len(checked_post)==2
    return result


def audit(root,arm,variant,binary_sha,rounds,pages,answer,query,*,lead_ps=LEAD):
    from continuous import Continuous
    dest=root/variant
    receipt=json.loads((dest/"receipt.json").read_text())
    assert receipt=={"binary_sha256":binary_sha,"argv_sha256":sha(dest/"argv.json"),"stdout_sha256":sha(dest/"stdout"),
                     "trace_sha256":sha(dest/"trace"),"protocol_sha256":sha(root/"protocol"),
                     "profile_sha256":sha(dest/"thermal"),"history_sha256":sha(dest/"history") if variant!="cold_age" else None,
                     "payload_sha256":sha(root/"q0.payload.bin")}
    report=parse_responses(root,dest,rounds,pages,answer,query)
    assert not (dest/"stderr").stat().st_size
    mode,step=MODES[variant]
    assert report["RET-CLOCK"]==mode
    notices={}; starts={}; commits={}; pulses=[]; counts=np.zeros((8,3),int)
    end=report["snapshot_end_ps"]
    for line in (dest/"trace").open():
        event,*v=line.split()
        if event=="NAND" and v[0] in ENERGY_PJ:
            kind=v[0]; t,_,ch,die,*_=map(int,v[1:])
            if t<=end:
                h=height(ch,die)
                pulses.append((t,h,ENERGY_PJ[kind]))
                counts[h,list(ENERGY_PJ).index(kind)]+=1
        elif event in ("RET-DUE","START","COMMIT"):
            b,_,t=map(int,v)
            dictionary={"RET-DUE":notices,"START":starts,"COMMIT":commits}[event]
            if t<=end:
                assert b not in dictionary
                dictionary[b]=t
    expected_notices=set(BLOCK_HEIGHT) if variant!="cold_age" else set()
    assert set(notices)==expected_notices
    assert set(starts)==set(commits) and set(notices)<=set(starts)
    nr=int(variant!="cold_age")*2
    read_refreshes={"ivf":1,"graph-exact":7}[arm]
    assert report["ret"][-1]==[nr,nr,read_refreshes,0]
    assert report["FTL"][0]==len(commits)==nr+read_refreshes
    sums=counts.sum(axis=0).tolist()
    assert report["RD-PHYS"][0]==len(pages)
    assert sums==[report["RD-PHYS"][2],report["FTL"][2],report["FTL"][3]]
    assert all(m[0]==int(variant!="cold_age") for m in report["late_map"].values())
    sense,prog,erase=sums
    samples=[s[0] for s in report["thermal"].values()]
    assert len(samples)==8 and len(set(samples))==1
    points=set(notices.values())|set(starts.values())|set(commits.values())|set(samples)
    model=Continuous(pulses,step,end,points,mode)
    sensor_diff=0.
    for h,(t,mc,c) in report["thermal"].items():
        assert counts[h].tolist()==c
        sensor_diff=max(sensor_diff,abs(model.before[model.at(t),h]-mc/1000))
    assert sensor_diff<1e-8
    aging={}
    worst=0
    late=0
    for b,n in notices.items():
        h=BLOCK_HEIGHT[b]
        # The initial history fixes the hard limit. Varying the notice lead does not alter it.
        hard=NOTICE[arm][h]+LEAD
        threshold=hard-lead_ps
        c=commits[b]
        held=model.crossing(threshold,h,held=True)
        assert abs(n-held)<=4,(variant,h,n,held)
        when=model.crossing(threshold,h); hard_when=model.crossing(hard,h)
        if mode=="bounded":
            assert n<=when+4
        remaining=hard-model.val(c,h)
        held_remaining=hard-model.val(c,h,True)
        late+=int(held_remaining<0)
        worst=max(worst,-held_remaining)
        aging[b]=dict(height=h,notice_ps=n,migration_start_ps=starts[b],publication_ps=c,
                      held_clock_notice_reconstruction_error_ps=n-held,
                      ideal_continuous_notice_ps=when,ideal_continuous_hard_deadline_ps=hard_when,
                      notice_minus_continuous_wall_ps=n-when,
                      continuous_wall_slack_at_publish_ps=hard_when-c,
                      continuous_85C_equivalent_slack_at_publish_ps=remaining,
                      held_85C_equivalent_slack_at_publish_ps=held_remaining)
    assert report["RET-LATE"][:2]==[len(commits),late] and abs(report["RET-LATE"][2]-worst)<5
    durations=[r[1] for r in report["rounds"]]
    hashes=[r[2] for r in report["rounds"]]
    return dict(top10=answer,rounds=len(rounds),pages=len(pages),payload_bytes=len(pages)*4096,
                ordered_rounds_digest=hashlib.sha256(bytes.fromhex("".join(hashes))).hexdigest(),
                post_drain_verified_mappings=report["late_map"],query_media_wait_ps=sum(durations),
                query_foreground_window_ps=report["query_end_ps"],
                archived_compute_waits_including_protocol_ticks_ps=report["query_end_ps"]-sum(durations),
                per_round_media_wait_ps=durations,patrol_status_at_query_return=report["ret"][0],
                patrol_status_after_drain=report["ret"][1],ftl=report["FTL"],rd_phys=report["RD-PHYS"],
                ret_late=report["RET-LATE"],continuous_late_aged_sources=sum(v["continuous_wall_slack_at_publish_ps"]<0 for v in aging.values()),
                all_drained_commits=len(commits),drained_end_ps=end,aging=aging,
                per_layer_senses_programs_erases=counts.tolist(),last_sensor_ps=samples[0],
                last_sensor_C=[report["thermal"][i][1]/1000 for i in range(8)],
                independent_sensor_max_abs_error_C=sensor_diff,independent_quadrature_8_vs_16_max_age_error_ps=model.roundoff_ps,
                source_sha256=sha(root/"q0.payload.bin"),trace_sha256=sha(dest/"trace"),protocol_sha256=sha(root/"protocol"),
                profile_sha256=sha(dest/"thermal"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server",type=Path,default=ROOT/"build/hbf-ftl-audit/retention-transient-build/rolling_page_server")
    ap.add_argument("--closure",type=Path,default=ROOT/"build/hbf-ftl-audit/laion-cuda-physical-verified")
    ap.add_argument("--vectors",type=Path,default=ROOT/"build/laion-ivf/graph-v1")
    ap.add_argument("--work",type=Path,default=ROOT/"build/hbf-ftl-audit/laion-retention-transient")
    ap.add_argument("--out",type=Path,default=HERE/"result.json")
    ap.add_argument("--jobs",type=int,default=3)
    ap.add_argument("--reuse",action="store_true")
    ap.add_argument("--simulate-only",action="store_true")
    args=ap.parse_args()
    pin=sha(args.server)
    inp={arm:prepare(args,arm) for arm in ARMS}
    if not args.reuse:
        with ThreadPoolExecutor(args.jobs) as ex:
            futures=[ex.submit(run_case,args,arm,mode) for arm in ARMS for mode in MODES]
            for job in futures:
                job.result()
    assert sha(args.server)==pin
    if not args.simulate_only:
        report = {"server_sha256":pin,"cases":{},"source":{},"parameters":{
            "initial_notice_remaining_equiv_ps_by_arm_height":NOTICE,"retention_lifetime_eq_ps":DAY,
            "lead_eq_ps":LEAD,"reference_C":85,"activation_eV":1.040,"top_drive_W":.02,
            "layer_C_J_per_K":1e-6,"vertical_and_sink_G_W_per_K":.01,
            "sense_program_erase_energy_pJ":ENERGY_PJ,"lane_heights":LAYER_ORDER,"controls":MODES,
            "foreground_read_trigger_per_block":ARMS,"spares_per_die":3,"frames":8,"local_dies_per_channel":4,
            "channels":2,"core_links_per_channel":1,"speed_grade":1,"sense_program_erase_ps":[2720000,20000000,100000000]},
            "accounting":"Query media wait is the sum of blocking READ intervals; the foreground window adds archived CUDA compute WAITs. Post-query 12 ms of observation, final DRAIN, and two operational checks of published bytes are excluded. Each query's frontier, payload, placements and compute intervals agree across its four arms. Disturb thresholds count foreground demand for scheduling; RD-PHYS includes actual physical cache effects and copy senses and may exceed the threshold. Physical energy is charged at issue. Deadline slack is the hard deadline minus publication, positive if timely; after publication the reported crossing extrapolates the old source along the actual lane heat path. Exact continuous clocks and interval-held production semantics are separate."}
        for arm in ARMS:
            cases={mode:audit(args.work/arm,arm,mode,pin,*inp[arm]) for mode in MODES}
            report["cases"][arm]=cases
            for key in ["top10","source_sha256","ordered_rounds_digest","protocol_sha256","archived_compute_waits_including_protocol_ticks_ps"]:
                assert all(r[key]==cases["cold_age"][key] for r in cases.values())
            report["source"][arm]={"cuda_closure_summary_sha256":sha(args.closure/arm/"result.json"),
                "q0_rounds_plus_q1_archive_sha256":sha(args.closure/arm/"resident-corpus-page-rounds.json"),
                "q0_page_list_sha256":sha(args.work/arm/"corpus.pages")}
        args.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
