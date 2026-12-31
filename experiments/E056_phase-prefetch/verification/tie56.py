"""Irrelevant simultaneous arrival order? Check the separate diagnostic trace and paired runs."""
from base56 import E, ROOT, SOURCE, ints, read, load, source, sha
from trace56 import manifest
import numpy as np

def main():
    root=E/"results/tie-001"
    manifest(root)
    raw=root/"raw"
    cfg=load(raw/"build.json")
    original=source(E/"results/build-003/raw/driver.cpp")
    assert cfg["base"]==sha(original) and cfg["binary"]==sha(raw/"probe")
    expected=original.read_text().split("// One flow of ordered GPU calls.")[0]
    assert (raw/"probe.cpp").read_text()==expected+(raw/"source/experiments/E056_phase-prefetch/code/diagnose.hpp").read_text()
    samples=read(raw/"arrivals.csv")
    assert len(samples)==12
    commands=np.memmap(SOURCE/"commands0.bin",mode="r",dtype="<u4").reshape(-1,4)
    notes=[]
    for dev,run in (("calendar","paired-001"),("detailed","paired-detail-001")):
        rec=load(raw/f"{dev}.json")
        assert rec["rc"]==0 and "validated 3599086 original completions before input #3600000" in rec["stderr"]
        for p,h in rec["inputs"].items():assert sha(p)==h
        path=ROOT/f"build/e056-phase/{run}/guard2400w75xpaired/r0"
        ids=np.memmap(path/"ack.u32",mode="r",dtype="<u4")
        ticks=np.cumsum(np.fromfile(path/"ack_dt.u32","<u4",count=3_600_000),dtype=np.int64)
        rows=[s for s in samples if s["backend"]==dev]
        assert len(rows)==6
        for i,row in enumerate(rows,3577356):
            q=int(row["ordinal"])
            assert q==ids[i] and int(row["land_tick"])==ticks[i]
            assert int(row["epoch"])==commands[q,3]==15 and int(row["channel"])==(commands[q,2]&15)
            assert int(row["ack_index"])==i
            assert ticks[i]==max(3*int(row["media_ps"]),ticks[i-1])+4096
        assert int(rows[2]["media_ps"])==int(rows[3]["media_ps"])==7211119734
        notes.append([(s["channel"],s["ordinal"]) for s in rows[2:4]])
        print(dev,notes[-1],rows[2]["media_ps"],"ps. Diagnostic prefix checked against this backend's SQ and ACK data")
    assert notes[0]==notes[1][::-1]
    print("PASS same media time, same group, opposite order. Independent review of diagnostic sources and original logs.")


if __name__=="__main__":
    assert __debug__
    main()
