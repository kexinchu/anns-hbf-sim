"""T197. Independent workload, references and ring placements. No simulation."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import sys
import numpy as np

E = Path(__file__).resolve().parents[1]
P = E.parent / "E053_slot-flow"
sys.path.append(str(P / "verification"))
from inputs import (ROOT, E39, E46, C, STORE, OLD, N, USE, TPS, G, H, keys_and_pages,
                    references, ints, sha, load, source)
from audit import verify_prices as previous_prices
BASE = P / "results/small-001/raw/fit320"
POOL = 4 * 2**30 // 4096
CUT = 327_680
GIT = "c58dd196480cca6343c08d92487a59fa3953a584"
SLOTS = [2,3,4,8,16,32]
BASE_QPS = 43_039.876061
BASE_BW = 1_923.897266


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def pinned(run):
    rec = load(run / "run.json")
    assert rec["run_id"] == run.name and rec["experiment_id"] == "E054"
    assert rec["source_versions"]["git"] == GIT
    assert rec["status"] in ("failed", "completed")
    assert (rec["status"] == "completed") == (rec["exit_code"] == 0)
    assert rec["started_at"] <= rec["finished_at"]
    assert Path(rec["working_directory"]) == ROOT
    env = rec["environment"]
    if env["resource"] == "gpu":
        assert Path(env["lock"]) == ROOT / "build/laion-ivf/scale/data/30m.gpu.lock"
        assert env.get("processes","") == ""
    if env["resource"] == "cpu":
        assert env["lock"] == "/tmp/anns-hbf-e031-cpu.lock"
    for name, h in rec["raw_sha256"].items():
        assert sha(ROOT/name) == h, (run, name)
    for name, h in rec["source_versions"]["sha256"].items():
        assert sha(run/"raw/source"/name) == h, (run, name)
    print(run.name, rec["status"], "pinned", len(rec["raw_sha256"]), "raw artifacts and", len(rec["source_versions"]["sha256"]), "source files")
    return rec


def layout(counts, k, full=False):
    """Generate each boundary independently, including global epoch, 0-based slot and offset."""
    grain = POOL // k
    groups = []
    first = 0
    for b,n in enumerate(counts):
        edges = [0,CUT,n] if k==2 and not full else [*range(0,n,grain),n]
        for j,(a,z) in enumerate(zip(edges,edges[1:])):
            epoch = len(groups)+1
            slot = (epoch-1)%k
            assert 0<z-a<=grain and slot*grain+z-a<=POOL
            groups.append(dict(batch=b,group=j,epoch=epoch,slot=slot,pages=z-a,
                               dest=slot*grain,offset=first+a,within=a))
        first+=n
    assert first==N and sum(x['pages'] for x in groups)==N
    return groups


def expected_digest(spec, rep, actual=None):
    """Physical command pair from E039, bytewise epoch and destinations generated here."""
    old = np.memmap(STORE/f"list_fp32/commands{rep}.bin","<u4","r").reshape(-1,4)
    if actual is not None:
        val = np.memmap(actual,"<u4","r").reshape(-1,4)
        assert val.shape==old.shape==(N,4)
    h=hashlib.sha256()
    for r in spec:
        at,n=r["offset"],r["pages"]
        ar=old[at:at+n].copy()
        ar[:,1]=np.arange(r["dest"],r["dest"]+n)
        ar[:,3]=r["epoch"]
        if actual is not None:
            assert np.array_equal(val[at:at+n],ar)
        h.update(ar)
    return h.hexdigest()


def baseline(counts):
    references()
    billed=previous_prices(BASE,load(source(BASE/"config.json")))
    assert billed==ints(source(BASE/"fees.csv"))
    wall=wire=0
    response=[]
    for i in range(2):
        run=BASE/f"r{i}"
        stats=load(source(run/"stats.json"))
        groups=ints(source(run/"groups.csv"))
        assert len(groups)==32 and groups[-1]["end"]==stats["wall_ticks"]
        for v,w in zip(groups,layout(counts,2)):
            assert all(v[c]==w[c] for c in ("batch","group","pages"))
        rec=load(source(run/"receipt.json"))
        assert expected_digest(layout(counts,2),i)==rec["inputs"][str(Path(load(BASE/"config.json")["external"])/f"commands{i}.bin")]
        wall+=stats["wall_ticks"]
        wire+=3*stats["wire_any_ps"]
        response.extend(x["end"]-x["admit"] for x in groups[1::2])
    qps=2048*TPS/wall
    bw=2*USE*TPS/wall/1e9
    assert abs(qps-BASE_QPS)<1e-6 and abs(bw-BASE_BW)<1e-6, (qps,bw)
    print(f"E053 fit320 {qps:.6f} QPS, {bw:.6f} useful GB/s, {wire/wall*100:.6f}% duty, "
          f"mean {sum(response)/32*1e3/TPS:.6f} ms, P99 {max(response)*1e3/TPS:.6f} ms")
    print(f"2 TB/s requires {2e12/(USE/1024):.6f} QPS, per-batch time {1e6*(USE/16)/2e12:.6f} us")


if __name__=="__main__":
    assert __debug__
    counts=keys_and_pages()
    baseline(counts)
    for k in SLOTS:
        groups=layout(counts,k)
        numbers=np.bincount([v['batch'] for v in groups])
        print("slots",k,"capacity pages",POOL//k,"unused bytes",POOL%k*4096,"groups",len(groups),
              "per-batch",numbers.tolist(),"shortest",min(v["pages"] for v in groups),"pages")
    print("PASS independent placements and E039/E053 references")
