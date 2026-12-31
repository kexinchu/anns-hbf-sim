"""Verify OCP v0.7 §5.7 channel-local whole-bank-block writes on native EventLab."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

PAGE = 4096


def content(page):
    return hashlib.shake_256(f"ocp-host-block-v1/{page}".encode()).digest(PAGE)


def trial(server, root, mib, scenario, full_capacity=False, archive=None):
    root.mkdir()
    ch, dies, banks, pages = (16 if full_capacity else 2), (1 if full_capacity else 2), 16, 256*mib
    stride = ch*dies*banks
    # Nonzero channel, bank and block, and the last die where multiple dies are configured.
    target = stride*pages + ((dies-1)*banks+3)*ch + 1
    independent = target-banks*ch if dies>1 else target-1
    targets = [target+i*stride for i in range(pages)]
    other = independent+stride*2
    trigger = targets[7]
    listed = sorted([other, trigger, targets[3]])
    sparse = root/"sparse"
    sparse.write_text("".join(f"{p}\n" for p in listed))
    (root/"listed.bin").write_bytes(b"".join(content(p) for p in listed))
    full = root/"full.bin"
    with full.open("wb") as output:
        for base in (independent,target):
            for j in range(pages):
                output.write(content(base+j*stride))
    threshold = 1 if scenario=="demand" else pages+5
    argv = [server,sparse,"--ftl",str(threshold),str(dies),str(min(2,dies)),"2720000","20000000","100000000",
            "--block-mib",str(mib),"--pool","2","--disturb-headroom","--ocp-block-replay",full]
    if full_capacity:
        argv.append("--ocp-512gib")
    uecc = scenario in ("uecc", "uecc_retire")
    retry = scenario in ("retry_only", "retry_cecc")
    retire = scenario in ("retire", "uecc_retire")
    cecc = scenario not in ("demand", "retention", "uecc", "uecc_retire", "retry_only")
    refresh = scenario != "retry_only"
    if uecc or retry:
        argv.extend(("--read-fault",str(trigger),"1","uecc" if uecc else "retry","1"))
    if scenario=="retention":
        lifetime = 86_400_000_000_000_000
        (root/"age").write_text(f"{target} {lifetime-1}\n")
        argv.extend(("--retention",str(lifetime),"85000","1040","--retention-history",root/"age"))
    elif cecc:
        argv.extend(("--cecc-at",str(trigger),"2" if retry else "1"))
    failed = retire or scenario in ("missing","budget")
    if retire or scenario in ("reusable","replace","missing","budget"):
        how = "unusable" if scenario=="replace" or retire else "reusable"
        argv.extend(("--program-fault",str(targets[3]),how,"4" if scenario=="budget" else "1",
                     "--device-spares-per-bank","1" if scenario=="replace" else "0"))
    if scenario=="missing":
        argv.extend(("--replay-buffer-pages","1"))
    env = {k:v for k,v in os.environ.items() if not k.startswith("HBF_")}
    env.update(HBF_PAYLOAD_IMAGE=str(root/"listed.bin"),HBF_FTL_TRACE=str(root/"trace"))
    width = PAGE if scenario=="healthy" and mib==1 else 64
    start = ["WAIT 0"] if scenario=="retention" else [f"READ rolling 1 {trigger*PAGE} {width}"]
    reads_once = lambda req: "READ bank "+str(len(req))+" "+" ".join(f"{p*PAGE} {PAGE}" for p in req)
    # In the threshold-one arm, any later foreground miss would create another maintenance job.
    after = [] if scenario=="demand" else [reads_once(targets[i:i+64]) for i in range(0,len(targets),64)] if not failed else [reads_once([trigger,other])]
    if not refresh:
        after = [reads_once([trigger,other])]
    concurrent = ["DRAIN"] if scenario=="demand" else [
        f"OFFER 9 2 {other*PAGE+64} 128 {targets[-1]*PAGE+64} 128", "POLL NEXT", "POLL NEXT", "DRAIN"]
    ops=[f"MAP {trigger}", f"READ-LIMIT {trigger}", *start, *concurrent, f"MAP {trigger}", f"MEDIA-MAP {trigger}",
         "RETIRED-SLOTS","POOL","FTL","RD-PHYS","RECOVERY","CECC","READ-RECOVERY",*after,"QUIT"]
    proc=subprocess.run(argv,input="\n".join(ops)+"\n",env=env,capture_output=True,text=True,timeout=180)
    assert proc.returncode==0,(scenario,proc.stderr)
    rows=[r.split() for r in proc.stdout.splitlines()]
    events=[r.split() for r in (root/"trace").read_text().splitlines()]
    def numbers(items,tag):
        return [list(map(int,r[1:])) for r in items if r[0]==tag]
    reserve = 2 if retry or uecc else 0
    assert numbers(rows,"READ-LIMIT")==[[threshold,1,reserve,threshold-reserve]]
    assert numbers(events,"OCP-REPLAY-GEOMETRY")==[[dies,banks,pages,64,dies*banks]]
    assert not numbers(events,"RESERVE")
    starts,commits=numbers(events,"START"),numbers(events,"COMMIT")
    assert [s[:2] for s in starts]==([[target,0]] if refresh else []),(scenario,starts)
    writes=numbers(events,"OCP-REPLAY-WRITE")
    physical_writes=numbers(events,"OCP-PROGRAM")
    l1=trigger//ch
    b1,bank_offset=divmod(l1,dies*banks*pages)
    l2=b1*dies*banks*pages + bank_offset%(dies*banks)
    expected=[l2+j*dies*banks for j in range(pages)]
    assert l2*ch+1==target and all(r[0:2]==[target,1] and r[3]==PAGE for r in writes)
    attempted=4 if failed else pages if refresh else 0
    assert [r[2] for r in writes]==expected[:attempted]
    expected_attempts=(list(range(4))+list(range(pages))) if scenario in ("reusable","replace") else list(range(attempted))
    if scenario=="budget":
        expected_attempts=list(range(4))*4
    assert [r[3] for r in physical_writes]==expected_attempts
    assert all(r[0]==target and r[1]==1 and r[2]==expected[r[3]] for r in physical_writes)
    nands=[(r[1],int(r[2]),*map(int,r[4:])) for r in events if r[0]=="NAND"]
    in_lane=[r for r in nands if r[2:5]==(1,dies-1,3)]
    progs=[r for r in in_lane if r[0]=="program-issue"]
    erases=[r for r in in_lane if r[0]=="erase-finish"]
    assert [r[-1] for r in progs]==expected_attempts
    for zero in [r for r in progs if r[-1]==0]:
        assert sum(r[1]<=zero[1] for r in erases)==sum(r[1]<=zero[1] and r[-1]==0 for r in progs)
    assert len(erases)==expected_attempts.count(0)
    backend_blocks=list(dict.fromkeys(r[-2] for r in progs))
    assert len(backend_blocks)==(2 if scenario=="replace" else int(refresh))
    assert not refresh or backend_blocks[0]==b1
    wire_reports=numbers(events,"RETIRE-REPORT")
    assert len(wire_reports)==int(retire)
    good=[];errors=[];async_at={}
    for r in rows:
        if r[0] not in ("PAGE","PAGE-ERROR","ASYNC-PAGE","ASYNC-PAGE-ERROR"):
            continue
        pos=1+int(r[0].startswith("ASYNC-"))
        address,size,t=map(int,r[pos:pos+3])
        p,off=divmod(address,PAGE)
        if r[0].endswith("ERROR"):
            errors.append((p,r[-1]))
        else:
            assert bytes.fromhex(r[-1])==content(p)[off:off+size]
            if r[0].startswith("ASYNC-"):
                async_at[p]=t
            good.append((p,size))
    normal=numbers(rows,"MAP")
    assert normal[0]==[trigger,0,1,dies-1,3,b1,7]
    ftl,=numbers(rows,"FTL")
    assert ftl[0]==int(refresh and not failed) and ftl[1]==ftl[4]==ftl[-1]==0
    peak=numbers(rows,"RD-PHYS")[0]
    assert peak[3]<=threshold and peak[-1]==0
    trigger_errors = [(trigger,"UncorrectableRead")] if uecc else []
    if not refresh:
        assert not errors and not commits and ftl==[0]*len(ftl) and normal[1]==normal[0]
        assert numbers(rows,"MEDIA-MAP")==[normal[0]] and numbers(rows,"RETIRED-SLOTS")==[[0]]
        assert (trigger,PAGE) in good and (other,PAGE) in good and len(async_at)==2
    elif not failed:
        assert errors==trigger_errors and [r[:2] for r in commits]==[[target,1]]
        assert normal[-1]==[trigger,1,1,dies-1,3,b1,7]
        assert numbers(rows,"MEDIA-MAP")==[[trigger,1,1,dies-1,3,backend_blocks[-1],7]]
        finish=max(r[1] for r in in_lane if r[0]=="program-finish")
        assert commits[0][-1]>finish
        assert not any(a=="sense-issue" and starts[0][-1]<=t<=commits[0][-1] for a,t,*_ in in_lane)
        if scenario!="demand":
            assert [p for p,n in good if n==PAGE] and sorted(p for p,n in good[-pages:] if n==PAGE)==targets
            assert starts[0][-1]<async_at[other]<commits[0][-1]<async_at[targets[-1]]
        assert numbers(rows,"RETIRED-SLOTS")==[[0]]
    else:
        assert not commits
        if retire:
            assert wire_reports[0][0]==target and wire_reports[0][2:4]==[8,1]
            assert numbers(rows,"RETIRED-SLOTS")==[[1,target]]
            error,stop="RetiredExportedBlock",wire_reports[0][-1]
        else:
            error="MissingRecoveryData" if scenario=="missing" else "RecoveryBudgetExhausted"
            abort,=[r for r in events if r[0]=="OCP-REPLAY-ABORT"]
            assert abort[1:4]==[str(target),str(targets[3]),error] and numbers(rows,"RETIRED-SLOTS")==[[0]]
            stop=int(abort[-1])
        assert any(r==["MAP-ERROR",str(trigger),error] for r in rows)
        assert any(r==["MEDIA-MAP-ERROR",str(trigger),error] for r in rows)
        assert sorted(errors)==sorted(trigger_errors+[(trigger,error),(targets[-1],error)])
        assert all(not(r[1]>stop and r[2:5]==(1,dies-1,3)) for r in nands)
        assert async_at[other]<stop and (other,PAGE) in good
    if scenario=="retention":
        assert numbers(events,"RET-DUE")==[[target,dies+dies-1,1]]
    if scenario=="demand":
        assert not numbers(events,"CECC-HOST") and not numbers(events,"RET-DUE")
    warnings, deliveries = numbers(events,"CECC-SENSE"), numbers(events,"CECC-HOST")
    assert len(warnings)==len(deliveries)==int(cecc)
    assert numbers(rows,"CECC")==[[int(cecc),int(cecc),int(cecc and not failed)]]
    issued = numbers(events,"FG-ISSUE")
    initial_senses = []
    initial_hits = []
    if scenario!="retention":
        first_issue = issued[0]
        assert first_issue[1:3]==[trigger*PAGE,width]
        # A later query can reread this row after erase. Restrict to the original request.
        if refresh:
            end = starts[0][-1]
        else:
            end = issued[1][-1]
        initial_senses = [r for r in in_lane if r[0]=="sense-finish" and r[-2:]==(b1,7) and r[1]<end]
        initial_hits = [r for r in in_lane if r[0]=="cache-hit" and r[-2:]==(b1,7) and r[1]<end]
        assert len(initial_senses)==1+int(retry)
        if width==PAGE:
            assert len(initial_hits)==PAGE//64-1
        if cecc:
            # The fault injector runs exactly once at the specified successful NAND sense.
            # A cached sibling command cannot generate another ECC report.
            sampled, delivered = warnings[0], deliveries[0]
            assert sampled==[trigger,target,1+int(retry),2,initial_senses[-1][1]]
            assert delivered[:4]==[first_issue[0],target,5,2]
            assert sampled[-1]<delivered[-1]<=starts[0][-1]
    faults, receipts = numbers(events,"READ-FAULT"), numbers(events,"READ-ERROR-HOST")
    assert len(faults)==len(receipts)==int(uecc or retry)
    if faults:
        status, info = (4,2) if uecc else (6,3)
        assert faults[0][:-1]==[trigger,target,0,0,status,info]
        assert receipts[0][:-1]==[issued[0][0],trigger*PAGE,0,status,info,int(retry)]
        assert faults[0][-1]<receipts[0][-1]
        retry_events = [r for r in in_lane if r[0]=="retry-sense"]
        assert len(retry_events)==int(retry)
        if retry:
            assert receipts[0][-1]<retry_events[0][1]<=initial_senses[-1][1]
            commands = [r for r in events if r[0]=="WIRE" and r[2]=="handoff"
                        and r[4]==str(first_issue[0]) and r[7]=="R"]
            assert [int(r[-1]) for r in commands]==[0,receipts[0][4]]
            assert int(commands[1][1])==receipts[0][-1] and commands[1][3]!=commands[0][3]
            assert all(r[5:10]==["1","ordinary","R","64","0"] for r in commands)
        assert numbers(rows,"READ-RECOVERY")[0][:5]==[1,int(retry),int(retry),int(uecc),0]
    else:
        assert numbers(rows,"READ-RECOVERY")[0][:5]==[0]*5
    trace_info={}
    if archive:
        name=root.name+"-wire.log.gz"
        with (archive/name).open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as f:
            for e in events:
                if e[0] in ("START","COMMIT","FG-ISSUE","FG-COMPLETE","READ-FAULT","READ-ERROR-HOST","RET-DUE","CECC-SENSE","CECC-HOST","RETIRE-REPORT","RETIRE-SLOT","PROGRAM-FAIL") or e[0].startswith("OCP-") or (
                    e[0]=="NAND" and (e[1] in ("sense-issue","sense-finish","retry-sense","erase-issue","erase-finish","program-issue","program-finish") or
                     (e[1]=="cache-hit" and width==PAGE and int(e[2])<starts[0][-1]))):
                    f.write((" ".join(e)+"\n").encode())
                elif e[0]=="WIRE" and e[4]==str(issued[0][0]) and e[7]=="R":
                    f.write((" ".join(e)+"\n").encode())
        trace_info=dict(ledger=name,sha256=hashlib.sha256((archive/name).read_bytes()).hexdigest())
    return dict(mib=mib, channels=ch,dies=dies,R3=pages,R5=dies*banks,L2=l2,trigger_dlu=l1,
                trace=trace_info,corrected_read_reports=len(deliveries),read_faults=receipts,
                triggering_senses=len(initial_senses),triggering_cache_hit_commands=len(initial_hits),
                sparse_records=listed,mirror_sha256=hashlib.sha256(full.read_bytes()).hexdigest(),
                expected_exported_write_dlus=len(writes),physical_programs=len(progs),physical_blocks=backend_blocks,
                physical_erases=len(erases),copy_senses=ftl[4],commits=commits,retirement=wire_reports,
                independent_ready_ps=async_at.get(other), blocked_source_ready_ps=async_at.get(targets[-1]),
                verified_bytes=sum(n for _,n in good),verified_entire_target=(
                    len({p for p,n in good if n==PAGE} & set(targets))==pages), errors=errors)


def invalid(server,root):
    p=root/"small"
    p.mkdir()
    (p/"pages").write_text("0\n")
    (p/"sparse").write_bytes(content(0))
    full=p/"full"
    env={k:v for k,v in os.environ.items() if not k.startswith("HBF_")}
    env["HBF_PAYLOAD_IMAGE"]=str(p/"sparse")
    argv=[server,p/"pages","--ftl","1","2","1","2720000","20000000","100000000","--ocp-block-replay",full]
    for name,data,msg in (("short",content(0),"exactly R3"),("extra",bytes(PAGE*256+1),"exactly R3"),
                          ("disagreement",bytes(PAGE*256),"disagrees with sparse payload")):
        full.write_bytes(data)
        r=subprocess.run(argv,input="QUIT\n",env=env,capture_output=True,text=True,timeout=8)
        assert r.returncode and msg in r.stderr and "READY" not in r.stdout,(name,r)
    del env["HBF_PAYLOAD_IMAGE"]
    r=subprocess.run(argv,input="QUIT\n",env=env,capture_output=True,text=True,timeout=8)
    assert r.returncode and "requires HBF_PAYLOAD_IMAGE" in r.stderr and "READY" not in r.stdout


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("server",type=Path)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    server=args.server.resolve()
    out=dict(server_sha256=hashlib.sha256(server.read_bytes()).hexdigest(),scenarios={})
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        for mib,scenario,capacity in [(1,"healthy",False),(2,"healthy",True),(4,"healthy",True),
                                    (1,"retention",False),(1,"demand",False),(1,"uecc",False),(1,"retry_only",False),
                                    (1,"retry_cecc",False),(1,"uecc_retire",False),(1,"reusable",False),
                                    (1,"replace",False),(1,"retire",False),(1,"missing",False),(1,"budget",False)]:
            tag=f"{mib}m-{scenario}"
            out["scenarios"][tag]=trial(server,root/tag,mib,scenario,capacity, args.out.parent if args.out else None)
            print(tag,flush=True)
        invalid(server,root)
        out["rejected_at_startup"]=["short-mirror","trailing-mirror-byte","mismatched-sparse-bytes","missing-sparse-payload"]
    if args.out:
        args.out.write_text(json.dumps(out,indent=2)+"\n")
