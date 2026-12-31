"""Test two completed CECC responses on old in-flight reads, same bank-block vs adjacent block."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from hbf_ocp_block_replay import content, PAGE


CHANNELS, DIES, BANKS, PAGES = 2, 2, 16, 256
STRIDE = CHANNELS*DIES*BANKS
A = STRIDE*PAGES + (BANKS+3)*CHANNELS+1
B = A+STRIDE*PAGES  # Same channel, die and bank, distinct NAND block.
INDEPENDENT = A-BANKS*CHANNELS


def run(server, directory, same_block):
    blocks = sorted([A, B, INDEPENDENT])
    second = A if same_block else B
    expected_rewrites = [A] if same_block else [A, B]
    alarms = [A+3*STRIDE, second+7*STRIDE]
    # Already issued on this die when the reports arrive; a premature erase would race these.
    holds = [A+10*STRIDE, B+12*STRIDE]
    old = [(alarms[0], 64), (alarms[1], 64), (holds[0], PAGE), (holds[1], PAGE)]
    waiting = [(INDEPENDENT+5*STRIDE, 128), (A+22*STRIDE, 128)]
    listed = sorted({*alarms, *holds, waiting[0][0]})
    directory.mkdir()
    sparse, data, full, trace = [directory/name for name in ("sparse", "listed", "mirror", "trace")]
    sparse.write_text("".join(f"{p}\n" for p in listed))
    data.write_bytes(b"".join(content(p) for p in listed))
    full.write_bytes(b"".join(content(f+j*STRIDE) for f in blocks for j in range(PAGES)))
    cmd = [server,sparse,"--ftl","0","2","2","2720000","20000000","100000000",
           "--pool","2","--ocp-block-replay",full]
    for p in alarms:
        cmd.extend(["--cecc-at",str(p),"1"])
    env = {k:v for k,v in os.environ.items() if not k.startswith("HBF_")}
    env.update(HBF_FTL_TRACE=str(trace), HBF_PAYLOAD_IMAGE=str(data))
    def read(prefix, items):
        return prefix+" "+str(len(items))+" "+" ".join(f"{p*PAGE} {size}" for p,size in items)

    actions = [read("OFFER 40", old), *(["POLL NEXT"]*len(old)), read("OFFER 41", waiting),
               "POLL NEXT", "POLL NEXT", "DRAIN", "CECC", "FTL", "RD-PHYS", "RETIRED-SLOTS"]
    for f in blocks:
        actions.extend([f"MAP {f}", f"MEDIA-MAP {f}"])
        actions.extend(read("READ bank", [(f+j*STRIDE,PAGE) for j in range(i,i+64)])
                       for i in range(0,PAGES,64))
    actions.extend(["DRAIN", "CECC", "FTL", "QUIT"])
    proc = subprocess.run(cmd, input="\n".join(actions)+"\n",env=env, text=True,
                          capture_output=True,timeout=120)
    assert proc.returncode==0,proc.stderr
    rows = [r.split() for r in proc.stdout.splitlines()]
    events = [r.split() for r in trace.read_text().splitlines()]
    def values(lines, tag):
        return [tuple(map(int,r[1:])) for r in lines if r[0]==tag]

    assert not [r for r in rows if "ERROR" in r[0]]
    completed = {}
    originals = []
    for r in rows:
        if r[0] not in ("PAGE","ASYNC-PAGE"):
            continue
        tagged = r[0]=="ASYNC-PAGE"
        address, size, at = map(int,r[1+tagged:4+tagged])
        p = address//PAGE
        assert address%PAGE==0 and bytes.fromhex(r[-1])==content(p)[:size]
        if tagged:
            key = (int(r[1]),p,size)
            assert key not in completed
            completed[key] = at
        else:
            originals.append((p,size))
    assert set(completed)=={(tag,p,size) for tag, items in ((40,old),(41,waiting)) for p,size in items}
    assert sorted(originals)==sorted((f+j*STRIDE,PAGE) for f in blocks for j in range(PAGES))
    assert values(rows,"RETIRED-SLOTS")==[(0,)]
    expected_counts = (2,2,len(expected_rewrites))
    assert values(rows,"CECC")==[expected_counts]*2
    assert values(rows,"FTL")==[(len(expected_rewrites),0,PAGES*len(expected_rewrites),len(expected_rewrites),0,0)]*2

    starts, commits = values(events,"START"), values(events,"COMMIT")
    assert [r[:2] for r in starts]==[(f,0) for f in expected_rewrites]
    assert [r[:2] for r in commits]==[(f,1) for f in expected_rewrites]
    assert not values(events,"RESERVE")
    first_start, last_commit = starts[0][-1], commits[-1][-1]
    sense = values(events,"CECC-SENSE")
    host = values(events,"CECC-HOST")
    old_issued = {addr//PAGE:(req,t) for req,addr,size,t in values(events,"FG-ISSUE") if t<first_start}
    old_done = {key:completed[40,key,size] for key,size in old}
    old_wire_done = {addr//PAGE:t for req,addr,size,t in values(events,"FG-COMPLETE")
                     if addr//PAGE in old_issued and req==old_issued[addr//PAGE][0]}
    assert set(old_wire_done)==set(old_done)
    assert all(old_wire_done[p]<=old_done[p] for p in old_done)
    host_by_id = {req:(base,status,reason,t) for req,base,status,reason,t in host}
    assert set(old_issued)=={p for p,_ in old}
    assert len(sense)==len(host_by_id)==len(host)==2
    # Join both host notices to their actual read IDs and to their completed physical senses.
    nand = [(r[1],int(r[2]),int(r[3]),*map(int,r[4:])) for r in events if r[0]=="NAND"]
    def physical_page(ch,die,bank,b,j):
        return STRIDE*(PAGES*b+j)+CHANNELS*(BANKS*die+bank)+ch
    def physical_events(action, page):
        return [(t,tid) for kind,t,tid,*addr in nand
                if kind==action and physical_page(*addr)==page and t<first_start]
    evidence = []
    for p,base,count,reason,t in sense:
        assert p in alarms and base==(A if p==alarms[0] else second) and reason==2
        finish, = physical_events("sense-finish",p)
        issued, = physical_events("sense-issue",p)
        assert issued[1]==finish[1] and issued[0]<finish[0]==t
        req,_ = old_issued[p]
        delivered_base,status,delivered_reason,heard = host_by_id[req]
        assert (delivered_base,status,delivered_reason)==(base,5,reason)
        assert t<heard<=old_done[p]<=first_start
        evidence.append(dict(page=p,block=base,old_request_id=req,nand_ticket=issued[1],
                             sense_issue=issued[0],sense_finish=t,block_epoch_senses=count,
                             host_status=status,host_reason=delivered_reason,host_notice=heard))
    assert {e["page"] for e in evidence}==set(alarms)
    notices = sorted(e["host_notice"] for e in evidence)
    assert max(t for _,t in old_issued.values())<notices[0]<notices[1]<first_start
    # A nontriggering foreground read of this same physical bank was already issued
    # before even the first notice and remains outstanding when the second notice arrives.
    surviving = [p for p in holds if old_issued[p][1]<notices[0] and old_wire_done[p]>notices[1]]
    assert surviving and max(old_done.values())<=first_start
    assert first_start<completed[41,waiting[0][0],128]<commits[0][-1]
    assert completed[41,waiting[1][0],128]>last_commit
    writes, programs = values(events,"OCP-REPLAY-WRITE"), values(events,"OCP-PROGRAM")
    assert [(f,c,local,n) for f,c,local,n,_ in writes]==[
        (f,1,f//CHANNELS+j*DIES*BANKS,PAGE) for f in expected_rewrites for j in range(PAGES)]
    assert [(f,c,local,j) for f,c,local,j,_ in programs]==[
        (f,1,f//CHANNELS+j*DIES*BANKS,j) for f in expected_rewrites for j in range(PAGES)]
    for i,(f,_,start) in enumerate(starts):
        finish = commits[i][-1]
        assert not i or start>=commits[i-1][-1]
        lane = [(kind,t,physical_page(*addr)) for kind,t,_,*addr in nand if start<=t<finish and addr[:2]==[1,1]]
        erase, = [(t,page) for k,t,page in lane if k=="erase-finish"]
        issue = [(t,page) for k,t,page in lane if k=="program-issue"]
        done = [(t,page) for k,t,page in lane if k=="program-finish"]
        expected = [f+j*STRIDE for j in range(PAGES)]
        assert [p for _,p in issue]==[p for _,p in done]==expected
        assert erase[1]==f and erase[0]<=issue[0][0]<done[-1][0]<finish
        assert not [k for k,t,page in lane if k=="sense-issue"]
    maps = values(rows,"MAP")
    assert maps==values(rows,"MEDIA-MAP")
    assert [(p,generation) for p,generation,*_ in maps]==[(f,int(f in expected_rewrites)) for f in blocks]
    return dict(notices=evidence, original_reads={p:dict(issue=old_issued[p][1],wire_done=old_wire_done[p],page_ready=old_done[p]) for p,_ in old},
                outstanding_at_both_notices=surviving,starts=starts,commits=commits,
                host_writes=len(writes),physical_programs=len(programs),physical_erases=len(starts),
                independent_ready_ps=completed[41,waiting[0][0],128],
                affected_ready_ps=completed[41,waiting[1][0],128], maps=maps,
                verified_bytes=sum(n for p,n in originals)+sum(n for _,_,n in completed),
                mirror_sha256=hashlib.sha256(full.read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    server=args.server.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        samples={name:run(server,Path(tmp)/name,same) for name,same in (("same_block",True),("adjacent_block_same_bank",False))}
    output=json.dumps(dict(server_sha256=hashlib.sha256(server.read_bytes()).hexdigest(),cases=samples),indent=2)+"\n"
    if args.out:
        args.out.write_text(output)
    print(output)
