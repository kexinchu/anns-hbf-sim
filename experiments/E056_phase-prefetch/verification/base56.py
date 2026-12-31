"""T207 validate historical E054 K4/L3 through the independent T197 checker."""
from pathlib import Path
import sys
import numpy as np
import csv
from fractions import Fraction
from functools import lru_cache

V=Path(__file__).resolve().parent
E=V.parent
D=E.parent/"E054_subslots"
sys.path.append(str(D/"verification"))
from reference import ROOT,N,USE,TPS,GIT,load,source,sha,ints,read,layout,keys_and_pages,expected_digest,C,E39
from replay_review import collect
from events import ack_checks,bells_checked,clock,summary
from ceiling import floor_ticks,rates

BASE=D/"results/lead-001/raw/k4l3"
COST=BASE/"fees.csv"
RUNS=E/"results"
SOURCE=ROOT/"build/e054-subslots/gpu-001/k4"
QB=43204.58095650489
BW=1931.2596311316177


def old_prices(rep):
    fees=[f for f in ints(source(COST)) if f["rep"]==rep]
    assert len(fees)==48 and sum(r["pages"] for r in fees)==N
    return fees


def group_map():
    fees=old_prices(0)
    return layout([sum(f["pages"] for f in fees if f["batch"]==b) for b in range(16)],4)


def keys():
    from reference import OLD
    frozen=np.load(source(E39/"score-004/raw/keys.npz"))
    truth=np.load(ROOT/C["truth"])[256:1280]
    actual=np.load(source(D/"results/score-002/raw/keys.npz"))
    for r in range(2):
        hits=0
        for b in range(16):
            key=actual[f"c4_keys{r*16+b:02}"]
            assert np.array_equal(key,frozen[f"keys{r*16+b:02}"])
            hits+=int((key.astype("<u4")[:,:,None]==truth[64*b:64*b+64,None,:]).any(axis=2).sum())
        assert hits==9742
        checks=load(source(D/"results/gpu-001/raw/checks.json"))
        path=SOURCE/f"commands{r}.bin"
        assert expected_digest(group_map(),r,path)==checks["sq"][str(path)]==sha(path)
        print("E054",r,"graded ordered keys 10,240 hits",hits,"SQ",sha(path))
    fixture=load(source(D/"results/score-002/raw/stats.json"))
    budget=fixture["peak_bytes"]+checks["bytes_used"]+40*2**20
    assert budget==6744571904 and budget<7*2**30
    print(f"E054 budget {budget}, headroom {(7*2**30-budget)/2**20} MiB")


if __name__=="__main__":
    assert __debug__
    records=collect(["lead-001","detail-001"])
    keys()
    baseline,passes,settings=records["lead-001","k4l3"]
    assert abs(baseline["qps"]-QB)<1e-7 and abs(baseline["useful_GBs"]-BW)<1e-7
    print("Historical price and endpoint",baseline)
    print("PASS independent K4/L3 workload, prices, both media backends and upper bound")
