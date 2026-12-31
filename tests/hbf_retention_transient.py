"""Test continuous RC age, safe temperature envelopes, sensor compatibility, and FTL publication."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"calibration/hbf-retention-transient"))
from oracle import Oracle

DAY=86400*10**12
REMAINING=3_000_000_000
LEAD=400_000_000
HEAT={"sense-issue":0,"program-issue":1,"erase-issue":2}
ALL_PAGES=[32*die+ch for die in range(4) for ch in range(2)]
STEPS=[2_000_000_000,500_000_000,125_000_000,31_250_000]


def run(binary,d,step,mode,drive_uw=20000,energy=(0,0,0),probe_ps=None,pages=ALL_PAGES,legacy=False,stop_ps=8_000_000_000):
    d.mkdir(parents=True,exist_ok=True)
    assert pages==sorted(pages)
    (d/"pages").write_text("".join(f"{p}\n" for p in pages))
    (d/"payload").write_bytes(b"".join(bytes([p+1])*4096 for p in pages))
    (d/"history").write_text("".join(f"{p} {DAY-REMAINING}\n" for p in pages))
    (d/"thermal").write_text(f"layers 8 ambient_mC 85000 capacity_nJ_per_K 1000 "
        f"vertical_uW_per_K 10000 sink_uW_per_K 10000 sample_ps {step} sense_pJ {energy[0]} "
        f"program_pJ {energy[1]} erase_pJ {energy[2]} lane_layers 0 2 4 6 1 3 5 7 "
        f"layer_power_uW 0 0 0 0 0 0 0 {drive_uw}\n")
    cmd=[str(binary),str(d/"pages"),"--ftl","0","4","1","2720000","20000000","100000000","1",
         "--host-channels","2","--ocp-single-stack","--pool","1",
         "--retention",str(DAY),"85000","1040","--retention-history",str(d/"history"),"--retention-lead",str(LEAD),
         "--thermal-profile",str(d/"thermal")]
    if mode and not legacy:
        cmd+=["--retention-thermal",mode]
    ops=[] if legacy else ["RET-CLOCK"]
    if probe_ps:
        ops += [f"WAIT {probe_ps-1}", f"READ rolling 1 {pages[-1]*4096} 4096"]
    ops += [f"WAIT {stop_ps-1}", "DRAIN", "RET-LATE", "RET", *(f"THERM {h}" for h in range(8)),
            f"READ rolling {len(pages)} "+" ".join(f"{p*4096} 4096" for p in pages),
            *(f"MAP {p}" for p in pages),"QUIT"]
    env={k:v for k,v in os.environ.items() if not k.startswith("HBF_")}
    env.update(HBF_FTL_TRACE=str(d/"trace"),HBF_PAYLOAD_IMAGE=str(d/"payload"))
    proc=subprocess.run(cmd,input="\n".join(ops)+"\n",text=True,capture_output=True,env=env,timeout=20)
    assert proc.returncode==0,proc.stderr
    rows=[line.split() for line in proc.stdout.splitlines()]
    trace=[line.split() for line in (d/"trace").read_text().splitlines()]
    for row in (r for r in rows if r[0]=="PAGE"):
        assert bytes.fromhex(row[4])==bytes([int(row[1])//4096+1])*4096
    assert len([r for r in rows if r[0]=="PAGE"])==len(pages)+int(probe_ps is not None)
    notices={int(r[1]):int(r[3]) for r in trace if r[0]=="RET-DUE"}
    commits={int(r[1]):int(r[3]) for r in trace if r[0]=="COMMIT" and r[2]=="1"}
    maps={int(r[1]):int(r[2]) for r in rows if r[0]=="MAP"}
    assert set(notices)==set(commits) and set(commits)<=set(pages)
    assert all(maps[p]==1 for p in commits)
    assert all(maps[p] in (0,1) for p in pages)
    lates=[int(x) for x in next(r for r in rows if r[0]=="RET-LATE")[1:]]
    assert lates[0]==len(commits)
    if not legacy: assert ["RET-CLOCK",mode or "bounded"] in rows
    temps=[(int(r[1]),int(r[2]),float(r[3])/1000) for r in rows if r[0]=="THERM"]
    pulse_events=[(int(r[2]),int(r[5])*2+int(r[4]),energy[HEAT[r[1]]],r[1])
                  for r in trace if r[0]=="NAND" and r[1] in HEAT and energy[HEAT[r[1]]]]
    first_response=next(int(r[3]) for r in rows if r[0]=="PAGE") if probe_ps else None
    return dict(notices=notices,commits=commits,lates=lates,temperatures=temps,
                pulses=pulse_events,probe_service_ps=first_response-probe_ps if probe_ps else None)


def audit(output,step,mode,drive_uw,thermal_tol=2e-11):
    notices,commits=output["notices"],output["commits"]
    pulses=[(t,h,pj) for t,h,pj,_ in output["pulses"]]
    end=6_000_000_000
    records=[]
    for page in sorted(commits):
        h=page//32*2+page%2
        oracle=Oracle(h,drive_uw*1e-6,pulses,step,end,tolerance=thermal_tol)
        notice=notices[page]; commit=commits[page]
        cont_notice=oracle.threshold((REMAINING-LEAD)/1e9)
        hard=oracle.threshold(REMAINING/1e9)
        accounted_notice,accounted_age=oracle.held_clock(mode,(REMAINING-LEAD)/1e9,commit)
        assert abs(notice-accounted_notice)<=2,(page,notice,accounted_notice)
        published=oracle.age(commit)*1e9
        if mode=="bounded":
            assert notice<=cont_notice+2 and accounted_age*1e9+1>=published
        records.append(dict(height=h,page=page,ret_due_ps=notice,commit_ps=commit,
                      continuous_notice_ps=cont_notice,continuous_hard_deadline_ps=hard,
                      notice_error_wall_ps=notice-cont_notice,commit_minus_hard_wall_ps=commit-hard,
                      commit_overrun_continuous_equivalent_ps=max(0.,published-REMAINING),
                      commit_overrun_held_equivalent_ps=max(0.,accounted_age*1e9-REMAINING)))
    held_overruns=[math.ceil(x["commit_overrun_held_equivalent_ps"]) for x in records]
    assert sum(x>1 for x in held_overruns)==output["lates"][1]
    assert abs(max(held_overruns,default=0)-output["lates"][2])<=2
    for h,t,reported in output["temperatures"]:
        # Thermal queries report the last grid sample before an equal-time pulse.
        oracle=Oracle(h,drive_uw*1e-6,pulses,step,t)
        assert abs(reported-oracle.temperature(t,include_equal=False))<1e-8
    cont_late=sum(r["commit_minus_hard_wall_ps"]>0 for r in records)
    return dict(sensor_step_ps=step,service_RET_LATE=output["lates"],continuous_late_commits=cont_late,
                maximum_abs_notice_error_wall_ps=max(abs(r["notice_error_wall_ps"]) for r in records),
                first_foreground_probe_service_ps=output["probe_service_ps"],
                energetic_events=dict(Counter(v[-1] for v in output["pulses"])),by_height=records)


def verify(binary,root,old=None):
    result={"server_sha256":sha256(binary.read_bytes()).hexdigest(),"heating":{},"probe":{},"pulses":{}}
    compact={}
    for mode in ["sampled","bounded"]:
        runs=[]
        for step in STEPS:
            tag=f"{mode}-{step}"
            output=run(binary,root/tag,step,mode)
            assert len(output["commits"])==8
            runs.append(audit(output,step,mode,20000))
            if mode=="sampled" and old is not None:
                hist=run(old,root/("legacy-"+str(step)),step,None,legacy=True)
                assert hist==output
        errors=[r["maximum_abs_notice_error_wall_ps"] for r in runs]
        assert all(a>b for a,b in zip(errors,errors[1:]))
        result["heating"][mode]=runs
        for step in (STEPS[0],STEPS[-1]):
            output=run(binary,root/f"probe-{mode}-{step}",step,mode,probe_ps=1_700_000_000)
            result["probe"][f"{mode}-{step}"]=audit(output,step,mode,20000)
        # Inter-sample demand pulse then maintenance sense/program/erase produces instantaneous
        # jumps as well as later conduction to an unheated neighboring layer.
        output=run(binary,root/f"pulses-{mode}",STEPS[0],mode,drive_uw=0,
                   energy=(12_000_000,1_500_000,750_000),probe_ps=350_000_000,pages=[96,97])
        result["pulses"][mode]=audit(output,STEPS[0],mode,0)
        assert set(result["pulses"][mode]["energetic_events"])==set(HEAT)
        compact[mode]=run(binary,root/f"short-{mode}",STEPS[0],mode,stop_ps=1_900_000_000)
    assert result["heating"]["sampled"][0]["continuous_late_commits"]>0
    assert result["heating"]["sampled"][0]["service_RET_LATE"]==[8,0,0]
    assert all(r["continuous_late_commits"]==0 for r in result["heating"]["bounded"])
    assert all(r["continuous_late_commits"]==0 for r in result["heating"]["sampled"][-1:])
    explicit=run(binary,root/"explicit",STEPS[0],"bounded")
    assert run(binary,root/"default",STEPS[0],None)==explicit
    cut=1_900_000_000
    result["short_horizon_1p9ms"]={
        m:{"publications_after_draining":len(r["commits"]),
           "publications_by_cut":sum(t<=cut for t in r["commits"].values()),
           "notices_by_cut":sum(t<=cut for t in r["notices"].values())}
        for m,r in compact.items()}
    result["short_horizon_1p9ms"]["continuous_patrol_due_by_cut"]=sum(
        r["continuous_notice_ps"]<=cut for r in result["heating"]["bounded"][0]["by_height"])
    assert result["short_horizon_1p9ms"]["bounded"]["notices_by_cut"] > result["short_horizon_1p9ms"]["continuous_patrol_due_by_cut"] > result["short_horizon_1p9ms"]["sampled"]["notices_by_cut"]
    # Independent stricter quadrature must produce the same ceil-ps reference on the 8 heating paths.
    reference=[Oracle(h,.020,[],STEPS[0],6_000_000_000,tolerance=1e-13) for h in range(8)]
    for h,ref in enumerate(reference):
        baseline=result["heating"]["bounded"][0]["by_height"][h]
        assert abs(ref.threshold(2.6)-baseline["continuous_notice_ps"])<=1
        assert abs(ref.threshold(3.)-baseline["continuous_hard_deadline_ps"])<=1
    if old is not None: result["legacy_binary_sha256_sampled_reproduction"]=sha256(old.read_bytes()).hexdigest()
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("server",type=Path)
    p.add_argument("--legacy",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as name:
        data=verify(args.server.resolve(),Path(name),args.legacy.resolve() if args.legacy else None)
    if args.out: args.out.write_text(json.dumps(data,indent=2)+"\n")
    print("pass",data["server_sha256"],data["short_horizon_1p9ms"])
