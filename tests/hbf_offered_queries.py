"""Interleaved host arrivals use the same FTL, frame limits, HBM events and returned bytes."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


PAGE = 4096


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    server = str(parser.parse_args().server.resolve())
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        image, backing, trace = (root / name for name in ("image", "data", "trace"))
        data = {p: hashlib.shake_256(f"arrival page {p}".encode()).digest(PAGE) for p in (0,1,64,128)}
        image.write_text("".join(f"{p}\n" for p in data))
        backing.write_bytes(b"".join(data.values()))
        def run(commands, threshold=0, options=(), error=None):
            args = [server, str(image), "--ftl", str(threshold), "2","1","2720000","20000000","100000000",
                    "--pool","1","--frames","2", *options]
            result = subprocess.run(args, input="\n".join([*commands, "QUIT"])+"\n", text=True, capture_output=True,
                                    env={**os.environ, "HBF_PAYLOAD_IMAGE":str(backing), "HBF_FTL_TRACE":str(trace)},
                                    timeout=25)
            if error:
                assert result.returncode and error in result.stderr, result.stderr
                return [], [], []
            assert result.returncode == 0, result.stderr
            groups, rows, pages = [], [], []
            for line in result.stdout.splitlines():
                record = line.split()
                if record[0] in ("ASYNC-PAGE", "PAGE"):
                    tagged = record[0] == "ASYNC-PAGE"
                    tag = int(record[1]) if tagged else None
                    addr, size, ready = map(int, record[1 + tagged:4 + tagged])
                    p, offset = divmod(addr, PAGE)
                    assert bytes.fromhex(record[-1]) == data[p][offset:offset+size]
                    pages.append((tag, addr, size, ready))
                    if tagged:
                        groups.append(ready)
                else:
                    fields = (record[0], *map(int, record[1:]))
                    if record[0] == "POLL":
                        assert fields[2] == len(groups) and all(t <= fields[1] for t in groups)
                        groups.clear()
                    rows.append(fields)
            assert not groups
            return pages, rows, trace.read_text().splitlines()

        # One group has identical timing, independent of the blocking vs offered API.
        batch = "2 0 4096 4096 128"
        legacy, _, _ = run([f"READ rolling {batch}"])
        async_pages, _, _ = run([f"OFFER 17 {batch}", "POLL NEXT", "POLL NEXT"])
        assert [(a,s,t) for _,a,s,t in async_pages] == [(a,s,t) for _,a,s,t in legacy]

        # A second offer arrives during the first sense; subscribers are allowed
        # to read the same page. A CECC must reach the host exactly once. All
        # bytes from both generations survive publication and queue contention.
        first = "OFFER 0 2 0 64 262144 128"
        second = "OFFER 1 2 64 128 4096 4096"
        for threshold, options in [(0, ["--cecc-at","0","1"]), (8, ["--cecc-at","0","1","--disturb-headroom"])]:
            pages, rows, trace_events = run([first, "POLL 1000000", second, *(["POLL NEXT"]*4),
                                             "DRAIN","CECC","RD-PHYS","MAP 0",
                                             "OFFER 0 1 0 64","POLL NEXT","POLL NEXT"], threshold, options)
            assert rows[:4] == [("READY",2),("OFFER",0,0),("POLL",1000000,0),("OFFER",1,1000000)]
            assert min(p[3] for p in pages) > 1000000
            assert Counter(p[:3] for p in pages) == Counter(
                [(0,0,64), (0,262144,128), (1,64,128), (1,4096,PAGE), (0,0,64)])
            assert ("CECC",1,1,1) in rows and any(r[0]=="MAP" and r[2]==1 for r in rows)
            assert sum(e.startswith("FG-GROUP ") for e in trace_events) == 5
            assert sum(e.startswith("CECC-HOST ") for e in trace_events) == 1
            assert sum(e.startswith("COMMIT ") for e in trace_events) == 1
            ledger = next(r for r in rows if r[0]=="RD-PHYS")
            if threshold:
                assert ledger[4] <= threshold and ledger[-1] == 0
            assert rows[-1][0] == "POLL" and rows[-1][2] == 0

        # DRAIN can settle a group without consuming it. Its ready times still
        # refer to the original independent frame completions.
        held, rows, _ = run([f"OFFER 23 {batch}", "DRAIN", "POLL NEXT"])
        assert [(a,s,t) for _,a,s,t in held] == [(a,s,t) for _,a,s,t in legacy]
        assert rows[-1][2] == 2
        run([first, first], error="duplicate outstanding offer tag")
        run([first, "READ rolling 1 0 64"], error="poll outstanding offers")
        run(["POLL 10","POLL 9"], error="POLL time precedes current clock")
        run([first], error="uncollected offered page results")
    print("PASS individual arrivals, shared physical frames, overlapping pages, FTL health and publication")


if __name__ == "__main__":
    main()
