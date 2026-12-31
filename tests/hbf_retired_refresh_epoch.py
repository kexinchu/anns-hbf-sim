"""Verify the retention epoch after overlapping source deadlines and a retired refresh destination."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from hbf_ftl_anns_closure import Media
from hbf_retention_contract import wait_until

PAGE = 4096
LIFETIME = 5_000_000_000
FIRST_DUE = 1_000_000_000
SAMPLE = FIRST_DUE + 180_000_000
TIMING = (2, 2, 2_720_000, 20_000_000, 100_000_000, 1)


class EpochMedia(Media):
    def __init__(self, binary, root, options):
        args = [binary, root/"pages", "--ftl", "2", *map(str,TIMING), "--pool", "3", *map(str,options)]
        env = {key:value for key,value in os.environ.items() if not key.startswith("HBF_")}
        env.update(HBF_PAYLOAD_IMAGE=str(root/"payload"), HBF_FTL_TRACE=str(root/"trace"))
        self.payload = True
        self.now = self.requests = self.senses = 0
        self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, env=env)
        try:
            assert self.receive() == ["READY","8"]
        except BaseException:
            self.process.kill()
            self.process.wait()
            raise


def decode(page):
    local, channel = divmod(page, 2)
    row, bank = divmod(local, 16)
    within, die = divmod(row, 2)
    block, offset = divmod(within, 256)
    return channel, die, bank, block, offset


def run(server, root, failed):
    root.mkdir()
    pages = (0, 32, 64)
    data = {p:hashlib.shake_256(f"epoch/{p}".encode()).digest(PAGE) for p in pages}
    (root/"pages").write_text("".join(f"{p}\n" for p in pages))
    (root/"payload").write_bytes(b"".join(data[p] for p in pages))
    (root/"history").write_text(f"0 {LIFETIME-FIRST_DUE}\n")
    opts = ["--retention", LIFETIME, 85000, 1040, "--retention-history", root/"history",
            "--device-spares-per-bank", 0]
    if failed:
        opts += ["--program-fault", 64, "unusable", 1]
    trace = root/"trace"
    with EpochMedia(server, root, opts) as io:
        io.command("TEMP 0 1 25000")
        assert io.fetch_pages([0],0,64)[0] == data[0][:64]
        wait_until(io,FIRST_DUE-1_000_000)
        assert io.fetch_pages([64],0,64)[64] == data[64][:64]
        assert io.mapping(0)[0] == 0 and io.counts()["inflight"] == 1
        first_notice = io.retention_counts()
        io.send(f"OFFER 7 2 64 128 {32*PAGE+64} 128")
        assert io.receive() == ["OFFER","7",str(io.now)]
        ready = {}
        def poll_next():
            io.send("POLL NEXT")
            received = 0
            while True:
                fields = io.receive()
                if fields[0] == "POLL":
                    assert int(fields[2]) == received and int(fields[1]) >= io.now
                    io.now = int(fields[1])
                    return
                tag, group, address, amount, t, content = fields
                p, off = divmod(int(address),PAGE)
                assert tag == "ASYNC-PAGE" and group == "7" and p not in ready and (off,int(amount)) == (64,128)
                assert bytes.fromhex(content) == data[p][64:192]
                ready[p] = int(t)
                received += 1
        poll_next()
        assert set(ready) == {32} and io.mapping(0)[0] == 0
        wait_until(io,SAMPLE)
        sample_map = io.mapping(0)
        poll_next()
        assert set(ready) == {0,32}
        io.command("DRAIN")
        gen1 = io.mapping(0)
        first = io.retention_counts()
        # At 85 C the new age advances exactly one per picosecond. Wait across
        # one whole new source lifetime, never far enough to reach a third.
        wait_until(io,FIRST_DUE + LIFETIME + 1_000_000_000)
        io.command("DRAIN")
        gen2 = io.mapping(0)
        final = io.retention_counts()
        assert io.mapping(32)[0]==0 and io.counts()["refreshes"]==2
        io.send("RETIRED-SLOTS")
        _, count, *items = io.receive()
        retired = list(map(int,items))
        assert int(count) == len(retired) == int(failed)
        io.send("RET-LATE")
        _, *late = io.receive()
        assert io.fetch_pages([64],0,PAGE)[64] == data[64]
    events = [line.split() for line in trace.read_text().splitlines()]
    def rows(kind):
        return [list(map(int,e[1:])) for e in events if e[0]==kind]
    starts, commits, due, reserves = (rows(kind) for kind in ("START","COMMIT","RET-DUE","RESERVE"))
    assert len(starts)==2+int(failed) and len(commits)==len(due)==2
    assert [(p,g) for p,g,_ in commits] == [(0,1),(0,2)]
    assert [r[1] for r in starts] == ([0,0,1] if failed else [0,1])
    assert [r[:2] for r in due]==[[0,0],[0,0]] and due[0][-1]==FIRST_DUE
    assert first_notice==dict(notices=1,retention_refreshes=0,disturb_refreshes=0,both_refreshes=0)
    assert first==dict(notices=1,retention_refreshes=1,disturb_refreshes=1,both_refreshes=1)
    assert final==dict(notices=2,retention_refreshes=2,disturb_refreshes=1,both_refreshes=1)
    c1,c2=(r[-1] for r in commits)
    assert FIRST_DUE < starts[0][-1] < ready[32] < c1 < ready[0]
    assert sample_map[0]==int(SAMPLE>=c1) and gen1[0]==1 and gen2[0]==2
    assert int(SAMPLE<c1)==int(failed)
    assert len({r[2] for r in reserves[:1+int(failed)]})==1+int(failed)
    assert gen1[1:]==decode(reserves[-2][2]) and gen2[1:]==decode(reserves[-1][2])
    def programs(attempt):
        logical,old,slot,t0 = reserves[attempt]
        end = reserves[attempt+1][-1] if attempt+1<len(reserves) else c2+1
        target = decode(slot)[:4]
        return [(int(e[2]),int(e[-1])) for e in events if e[:2]==["NAND","program-finish"]
                and t0<=int(e[2])<end and tuple(map(int,e[4:8]))==target]
    copied = [programs(i) for i in range(len(reserves))]
    assert all([p for _,p in run]==[0,1] for run in copied)
    authoritative_zero = copied[-2][0][0]
    assert due[1][-1] == authoritative_zero+LIFETIME and starts[-1][-1]==due[1][-1]
    assert copied[-2][-1][0] < c1 and copied[-1][-1][0] < c2
    discarded_zero = None
    if failed:
        status, = rows("RETIRE-REPORT")
        retire, = rows("RETIRE-SLOT")
        failure, = rows("PROGRAM-FAIL")
        assert status[2:4]==[8,1] and retire[:3]==[0,64,retired[0]]
        assert failure[:2]==[64,retired[0]] and ready[32]<failure[-1]<status[-1]<=retire[-1]<=SAMPLE<c1
        assert retired[0] not in [r[2] for r in reserves[1:]]
        discarded_zero = copied[0][0][0]
        assert due[1][-1] > discarded_zero+LIFETIME
    else:
        assert not rows("RETIRE-REPORT") and not rows("RETIRE-SLOT") and not rows("PROGRAM-FAIL")
    assert list(map(int,late)) == [2,2,max(c1-FIRST_DUE,c2-due[1][-1])]
    return dict(first_due_ps=FIRST_DUE, independent_read_ready_ps=ready[32], waiting_source_read_ready_ps=ready[0],
                intermediate_snapshot_ps=SAMPLE, intermediate_mapping_generation=sample_map[0],
                discarded_first_program_ps=discarded_zero, authoritative_first_program_ps=authoritative_zero,
                commits_ps=[c1,c2], second_due_ps=due[1][-1], generations=[gen1[0],gen2[0]],
                retirement_reports=rows("RETIRE-REPORT"), retired_slots=retired, second_snapshot_reasons=final,
                verified_return_bytes=2*64+2*128+PAGE)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    server=args.server.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        results={name:run(server,Path(tmp)/name,bad) for name,bad in (("control",False),("retired",True))}
    report=dict(server_sha256=hashlib.sha256(server.read_bytes()).hexdigest(),scenarios=results)
    if args.out:
        args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))
