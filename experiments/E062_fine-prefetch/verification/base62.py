"""T231. Read historical inputs and reconstruct address order, costs and endpoints offline."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
from fractions import Fraction
import csv
import sys

V=Path(__file__).resolve().parent
E=V.parent
RES=E/"results"
P=E.parent/"E056_phase-prefetch"
sys.path.append(str(P/"verification"))
from base56 import (ROOT, D, E39, GIT, BASE, COST, N, USE, TPS, C, QB, BW,
                    source, load, sha, read, ints, keys, keys_and_pages, old_prices,
                    layout, expected_digest, collect, np)
from reference import STORE

@lru_cache(maxsize=None)
def spec(k):
    assert k in (4,64)
    old=old_prices(0)
    counts=[sum(v["pages"] for v in old if v["batch"]==b) for b in range(16)]
    assert old_prices(1)[0]["pages"]==counts[0]-sum(v["pages"] for v in old[1:3])
    return layout(counts,k)

@lru_cache(maxsize=None)
def digest(x):
    return sha(Path(x))

if __name__=="__main__":
    assert __debug__
    records=collect(["lead-001","detail-001"])
    keys()
    baseline,passes,_=records["lead-001","k4l3"]
    print("E054 comparable endpoint",baseline)
    assert abs(baseline["qps"]-QB)<1e-7 and abs(baseline["useful_GBs"]-BW)<1e-7
    assert abs(baseline["contention_us"]-417.739393625)<1e-8
    for k in (4,64):
        groups=spec(k)
        counts=Counter(g["batch"] for g in groups)
        capacity=(4*2**30//k)//4096
        slack=sum(capacity-g["pages"] for g in groups)
        assert all(v["pages"]==capacity or i==len(groups)-1 or groups[i+1]["group"]==0 for i,v in enumerate(groups))
        for r in (0,1):
            assert all(sum(v['pages'] for v in groups if v['batch']==i)==sum(v['pages'] for v in old_prices(r) if v['batch']==i) for i in range(16))
            print("independent SQ digest",k,r,expected_digest(groups,r))
        print("K",k,"capacity",capacity,"groups",len(groups),"counts",list(counts.values()),"min pages",min(g["pages"] for g in groups),"tail slack pages",slack)
    print("PASS inherited answers, layout, billing, K4 and K64 expected address signatures")


def manifest(run):
    m=load(run/"run.json")
    assert m["experiment_id"]=="E062" and m["run_id"]==run.name
    assert m["working_directory"]==str(ROOT)
    assert m["source_versions"]["git"]==GIT
    assert m["status"] in ("failed","completed")
    assert (m["status"]=="completed")==(m["exit_code"]==0)
    assert m["created_at"]<=m["started_at"]<=m["finished_at"]
    env=m["environment"]
    if env["resource"]=="gpu":
        assert env["processes"]=="" and "4060 Laptop" in env["gpu"]
        assert env["lock"]==str(ROOT/"build/laion-ivf/scale/data/30m.gpu.lock")
    if env["resource"]=="cpu":
        assert env["lock"]=="/tmp/anns-hbf-e031-cpu.lock"
    for rel,h in m["raw_sha256"].items():
        assert digest(ROOT/rel)==h,rel
    for rel,h in m["source_versions"]["sha256"].items():
        assert digest(run/"raw/source"/rel)==h,rel
    if run.name.startswith("build-") and m["status"]=="completed":
        old=D/"results/build-002/raw"
        raw=run/"raw"
        build=load(source(raw/"build.json"))
        for p,h in build["hashes"].items():assert digest(Path(p))==h
        prev=source(old/"driver.cpp").read_text()
        olddriver=source(old/"source/experiments/E054_subslots/code/driver.hpp").read_text()
        driver=source(raw/"source"/E.relative_to(ROOT)/"code/driver.hpp").read_text()
        if run.name=="build-002":
            import difflib
            primary=source(RES/"build-001/raw/driver.cpp").read_text()
            revision=source(raw/"driver.cpp").read_text()
            assert primary.endswith(driver)
            oldmed=primary[:-len(driver)]
            assert revision.startswith(oldmed)
            print("Changed driver lines:")
            for line in difflib.unified_diff(primary.splitlines(),revision.splitlines(),n=0):print(line)
            driver=revision[len(oldmed):]
        assert prev.endswith(olddriver) and "#include <openssl/sha.h>\n#include <iomanip>\n"+prev[:-len(olddriver)]+driver==source(raw/"driver.cpp").read_text()
        print("E054 media unchanged,",len(build["hashes"]),"build input/output hashes")
    print(run.name,m["status"],len(m["raw_sha256"]),"raw hashes,",len(m["source_versions"]["sha256"]),"archived source hashes")
    return m
