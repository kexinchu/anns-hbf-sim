"""Observe FTL mapping/pool across replay, last NAND completion and terminal errors."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

PAGES = (0, 1, 32, 64)
PAGE = 4096
SNAP = ["MAP 0", "MEDIA-MAP 0", "MAP 64", "MEDIA-MAP 64", "POOL", "FTL", "RECOVERY"]
TRIGGER = ["BEGIN", "READ rolling 1 0 64"]


def take(rows, key):
    return [r[1:] for r in rows if r[0] == key]


def run(server, root, name, fault, timeout, script, spares=1, heat=True):
    path=root/name
    path.mkdir()
    data={p:hashlib.shake_256(f"publish:{p}".encode()).digest(PAGE) for p in PAGES}
    (path/"pages").write_text("".join(f"{p}\n" for p in PAGES))
    (path/"payload").write_bytes(b"".join(data.values()))
    (path/"thermal").write_text("layers 1 ambient_mC 75000 capacity_nJ_per_K 1000 vertical_uW_per_K 1000 "
        f"sink_uW_per_K 10000 sample_ps 100000 sense_pJ 0 program_pJ {24_000_000 if heat else 0} "
        "erase_pJ 0 lane_layers 0 0 layer_power_uW 0\n")
    args=[server,path/"pages","--ftl","1","1","1","4000000","20000000","100000000","1","--pool","1",
          "--device-spares-per-bank",str(spares),"--program-fault",str(fault),"unusable","1",
          "--retention","86400000000000000","85000","0","--thermal-profile",path/"thermal",
          "--thermal-io","80000","85000","95000","130000","50000",str(timeout)]
    env={k:v for k,v in os.environ.items() if not k.startswith("HBF_")}
    env.update(HBF_PAYLOAD_IMAGE=str(path/"payload"),HBF_FTL_TRACE=str(path/"events"))
    proc=subprocess.run(args,input="\n".join([*script,"QUIT",""]),text=True,capture_output=True,timeout=15,env=env)
    rows=[r.split() for r in proc.stdout.splitlines()]
    events=[r.split() for r in (path/"events").read_text().splitlines()]
    pages=take(rows,"PAGE")
    for address,count,_,raw in pages:
        page,offset=divmod(int(address),PAGE)
        assert bytes.fromhex(raw)==data[page][offset:offset+int(count)]
    return proc,rows,events


def snapshot(rows, retired=0):
    mappings=take(rows,"MAP")
    physical=take(rows,"MEDIA-MAP")
    pools=take(rows,"POOL")
    result=[]
    assert len(physical)==len(mappings)==2*len(pools)
    for i,inventory in enumerate(pools):
        m0,m2=([int(v) for v in r] for r in mappings[2*i:2*i+2])
        p0,p2=([int(v) for v in r] for r in physical[2*i:2*i+2])
        assert m0[0]==p0[0]==0 and m2[0]==p2[0]==64
        assert m0[1:6]==m2[1:6] and p0[1:6]==p2[1:6]
        assert m0[1:5]==p0[1:5] and m0[6]==p0[6]==0 and m2[6]==p2[6]==2
        live,free,reserved,spares,*_=map(int,inventory)
        assert live==2 and spares==2 and free+reserved+(retired if i==len(pools)-1 else 0)==spares
        result.append([m0[1],m0[5],p0[5],reserved])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server",type=Path)
    parser.add_argument("--evidence",type=Path)
    args=parser.parse_args()
    server=args.server.resolve()
    if args.evidence:
        args.evidence.mkdir(parents=True,exist_ok=True)
    report={"server_sha256":hashlib.sha256(server.read_bytes()).hexdigest(),"cases":{}}
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for fault in (0,32):
            long=400_000_000
            result,rows,events=run(server,root,f"reference{fault}",fault,long,TRIGGER+SNAP+["DRAIN"]+SNAP)
            assert result.returncode==0,result.stderr
            initial=int(take(rows,"READ")[0][0])
            hold=next(int(r[1]) for r in events if r[:1]==["WIRE"] and r[2]=="held" and r[6]=="replay")
            fail_at=int(take(events,"PROGRAM-FAIL")[0][2])
            final_nand=max(int(r[2]) for r in events if r[:2]==["NAND","program-finish"])
            commit=int(take(events,"COMMIT")[0][2])
            assert initial < fail_at < hold < final_nand < commit
            old=[0,0,0,1]
            new=[1,64,65,0]
            assert snapshot(rows)==[old,new]
            script=TRIGGER[:]
            now=initial
            marks=(fail_at,hold,final_nand,commit-1,commit)
            for mark in marks:
                assert mark>now
                script += [f"WAIT {mark-now-1}", *SNAP]
                now=mark
            result,rows,events=run(server,root,f"boundary{fault}",fault,long,script+["DRAIN"]+SNAP)
            assert result.returncode==0,result.stderr
            assert [int(v[0]) for v in take(rows,"WAIT")]==list(marks)
            assert snapshot(rows)==[old,old,old,old,new,new]
            assert len(take(events,"COMMIT"))==1
            # A dependent foreground read requested during replay must observe
            # real bytes only after the replacement is live. Its physical sense
            # starts a second migration that reclaims the original page-0 slot.
            script=TRIGGER+[f"WAIT {hold-initial-1}",*SNAP,
                            f"READ rolling 1 {PAGE*32} 4096","DRAIN",*SNAP,
                            f"READ rolling 1 {PAGE*64+64} 128"]
            result,rows,events=run(server,root,f"waiting{fault}",fault,long,script)
            assert result.returncode==0,result.stderr
            assert [int(r[0]) for r in take(rows,"PAGE")]==[0,PAGE*32,PAGE*64+64]
            assert snapshot(rows)==[old,[2,0,0,0]]
            commits=take(events,"COMMIT")
            assert [int(r[1]) for r in commits[:2]]==[1,2]
            submitted=[r for r in take(events,"FG-ISSUE") if int(r[1])==PAGE*32]
            assert len(submitted)==1 and int(submitted[0][3])>=int(commits[0][2])
            recycled=[r for r in events if r[:2]==["NAND","erase-issue"] and list(map(int,r[4:8]))==[0,0,0,0]]
            assert recycled and int(recycled[0][2])>int(commits[0][2])
            # If the actual wire hold expires, neither reading nor draining may
            # publish a partial replacement. The original single-sector read
            # completed before the migration and is the only published result.
            # With a short timeout the middle-page scenario stops at its earlier
            # page-gate delay. Use page 0 here to isolate the later wire timeout.
            if fault==0:
                timeout=8_000_000
                for name,op in (("drain_timeout","DRAIN"),("reader_timeout",f"READ rolling 1 {PAGE*32} 4096")):
                    result,rows,events=run(server,root,name,fault,timeout,TRIGGER+[f"WAIT {hold-initial-1}",*SNAP,op,*SNAP])
                    assert result.returncode!=0 and "thermal admission timeout" in result.stderr
                    assert [int(r[0]) for r in take(rows,"PAGE")]==[0]
                    assert snapshot(rows)==[old] and not take(rows,"DRAIN") and not take(events,"COMMIT")
                    assert [int(r[0]) for r in take(events,"WIRE-TIMEOUT")]==[hold+timeout]
                    report["cases"][name]={"published_source":old,"error":result.stderr.strip(),"deadline_ps":hold+timeout}
            report["cases"][f"page{fault}"]={"source_before_host_ack":old,"published_after_ack":new,
                "program_fail_ps":fail_at,"wire_held_ps":hold,"last_nand_program_end_ps":final_nand,
                "first_commit_ps":commit,"snapshot_ticks_ps":marks,"source_slot_reused_at_gen":2,
                "queued_target_read_issue_ps":int(submitted[0][3]),"first_original_slot_erase_ps":int(recycled[0][2])}
        # Failure at the middle page with no hidden spare:
        # snapshot after the silicon failure and before the host reports it.
        result,rows,events=run(server,root,"reference_dead",32,long,TRIGGER+SNAP+["DRAIN"]+SNAP,spares=0,heat=False)
        fail=int(take(events,"PROGRAM-FAIL")[0][2])
        initial=int(take(rows,"READ")[0][0])
        result,rows,events=run(server,root,"mid_no_spare",32,long,TRIGGER+[f"WAIT {fail-initial-1}",*SNAP,
            f"READ rolling 1 {PAGE*64} 64",*SNAP],spares=0,heat=False)
        assert result.returncode==0 and len(take(events,"RETIRE-SLOT"))==1, result.stderr
        assert snapshot(rows,retired=1)==[old,[0,0,0,0]] and not take(events,"COMMIT") and len(take(rows,"PAGE"))==1
        errors=take(rows,"PAGE-ERROR")
        assert len(errors)==1 and int(errors[0][0])==PAGE*64 and errors[0][-1]=="RefreshSpareExhausted"
        report["cases"]["mid_no_spare"]={"failure_ps":fail,"error":errors[0][-1],"last_snapshot":[0,0,0,0]}
        if args.evidence:
            for path in root.iterdir():
                with (path/"events").open("rb") as src,gzip.open(args.evidence/(path.name+".trace.gz"),"wb",compresslevel=1) as dst:
                    shutil.copyfileobj(src,dst)
            (args.evidence/"verdict.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report))


if __name__=="__main__":
    main()
