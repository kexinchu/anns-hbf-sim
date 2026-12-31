"""T091. Instrument tiny copies of the reviewed E028 clock, never a workload run.

Use one bank/channel so a separate FIFO calculation yields exact ACK ticks.
The production source on disk remains unchanged. Only slab size, global QD,
and diagnostic writes differ in the test build.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from audit import E, ROOT, sha

SOURCE = r"""
#include <iostream>
int main(){
   int P,G,C,mode;
   while(std::cin>>P>>G>>C>>mode){
       double meta[10]={0,13,52,0,.001},out[24]={},stats[8]={};
       double w[14]={0,.001,.001,0,.004,.004,32, 0,.001,.001,0,.0025,.0025,20};
       int pg[13];uint8_t m[13],k[13];uint16_t r[13],s[13];
       std::cout<<"case "<<P<<" "<<G<<" "<<C<<" "<<mode<<"\n";
       for(int i=0;i<13;++i){
           pg[i]=i*20000+37;m[i]=13;r[i]=4;
           k[i]=(mode==0?0:mode==1?9:i%3==0?0:i%3==1?4:12);s[i]=k[i]?2:0;
       }
       run(1,P,G,C,1.,meta,w,pg,m,r,k,s,out,stats);
       std::cout<<"end "<<int(out[9])<<" "<<int(out[10])<<" "<<int(out[15])<<" "<<int(stats[5])<<"\n";
   }
}
"""


def build(src, dest):
    text = (src / "clock.cpp").read_text()
    edits = [
        ("slab=524288, qd=20000", "slab=8, qd=4"),
        ("live++;requests++;", 'std::cout<<"send "<<i<<" "<<extra<<" "<<t<<" "<<offset<<" "<<span[mask]*width<<" "<<hit<<"\\n";'),
        ("auto &b=a[k];int j=i/slab;", 'std::cout<<"ack "<<i<<" "<<bool(tag&suffix)<<" "<<t<<"\\n";'),
        ("T cost=ticks(dispatch_us/1000);", 'std::cout<<"start "<<u<<" "<<now<<"\\n";'),
        ("b.need+=g.need;", 'std::cout<<"publish "<<u<<" "<<now<<"\\n";'),
        ("s.ready=t;", 'std::cout<<"ready "<<j<<" "<<t<<"\\n";'),
        ("T start=now;advance(now+ticks(w[0]));", 'std::cout<<"score "<<j<<" "<<now<<"\\n";'),
    ]
    for i, (anchor, extra) in enumerate(edits):
        assert text.count(anchor) == 1, anchor
        text = text.replace(anchor, extra if i == 0 else anchor + extra)
    subprocess.run(["g++", "-std=c++17", "-O1", "-I", str(src), "-x", "c++", "-", "-o", str(dest)],
                   input="#include <iostream>\n" + text + SOURCE, text=True, check=True,
                   env={**os.environ, "TMPDIR": str(dest.parent)})


def check(params, events):
    p, grain, slots, mode = params
    mask = [0 if mode == 0 else 9 if mode == 1 else (0, 4, 12)[i % 3] for i in range(13)]
    ack, active, arrivals, fills, publication, start, ready, score = {}, {}, [], [], {}, {}, {}, {}
    total = hits = 0
    for event, v in events:
        if event == "send":
            i, extra, t, offset, beats, hit = v
            assert len(active) < 4 and (i, extra) not in active and (i, extra) not in ack
            active[i, extra] = t
            if extra:
                assert mask[i] and t >= publication[i // grain] >= ack[i, 0]
            rows = [r for r in range(4) if ((mask[i] if extra else 13) >> r) & 1]
            width = (1024 - p if extra else p) // 64
            assert offset == (p // 16 if extra else 0) + min(rows) * width
            assert beats == (max(rows) - min(rows) + 1) * width
            installed = [page for time, page in fills if time <= t]
            expected = (slots == 3 and extra) or (slots and i in installed[-min(slots, 2):])
            assert bool(hit) == bool(expected)
            if not hit:
                fills.append((max(fills[-1][0] if fills else 0, t) + 60_000_000, i))
            arrivals.append((t if hit else fills[-1][0], hit, len(arrivals), beats, i, extra))
            hits += hit
            total += extra
        elif event == "ack":
            i, extra, t = v
            assert active.pop((i, extra)) < t
            ack[i, extra] = t
        elif event == "start":
            u, t = v
            indices = range(u * grain, min((u + 1) * grain, 13))
            assert t >= max(ack[i, 0] for i in indices)
            assert len(set(i // 8 for i in indices)) == 1 and u not in start
            start[u] = t
        elif event == "publish":
            u, t = v
            assert t == start[u] + 3_000_000 + min(grain, 13 - u * grain) * 1_500_000
            publication[u] = t
        elif event == "ready":
            j, t = v
            assert t == max(ack[i, 1] if mask[i] else publication[i // grain]
                            for i in range(8*j, min(8*j + 8, 13)))
            ready[j] = t
        elif event == "score":
            j, t = v
            assert t >= ready[j] and j == len(score)
            score[j] = t
        elif event == "end":
            assert v == [total, hits, len(publication), 4]
        else:
            raise ValueError(event)
    assert not active and len(ack) == 13 + sum(bool(m) for m in mask)
    assert len(score) == 2 and len(publication) == (13 + grain - 1) // grain
    wire = receive = 0
    for arrival, _, _, beats, i, extra in sorted(arrivals):
        wire = max(wire, arrival) + 1000 * beats
        receive = max(wire, receive) + 64 * beats
        assert ack[i, extra] == receive, (params, i, extra, receive, ack[i, extra])
    return hits, len(ack), len(start)


def audit(run=""):
    src = E / "configs/versions" / run if run else E / "code"
    if run:
        hashes = json.loads((E / "results" / run / "run.json").read_text())["source_versions"]["sha256"]
        for path in (src / "clock.cpp", src / "bank.hpp"):
            assert sha(path) == hashes[str(path.relative_to(ROOT))]
    print("clock.cpp", sha(src / "clock.cpp"), "bank.hpp", sha(src / "bank.hpp"))
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="audit-") as tmp:
        exe = Path(tmp) / "mini"
        build(src, exe)
        cases = [f"{p} {g} {c} {m}" for p in (64, 512, 960) for g in (1, 2, 4, 8)
                 for c in (0, 1, 2, 3) for m in (0, 1, 2)]
        result = subprocess.run([str(exe)], input="\n".join(cases), text=True, check=True, capture_output=True)
    totals = []
    for line in result.stdout.splitlines():
        name, *fields = line.split()
        nums = [int(x) for x in fields]
        if name == "case":
            params, events = nums, []
        else:
            events.append((name, nums))
            if name == "end":
                totals.append(check(params, events))
    assert len(totals) == len(cases)
    print("PASS", len(cases), "synthetic cases, hits / exact ACK ticks / feedback groups", *map(sum, zip(*totals)))


if __name__ == "__main__":
    audit(*sys.argv[1:])
