"""T197. Audit GPU SQs, plan boundaries, per-group trial coverage and raw timings."""
from collections import defaultdict
from statistics import median, mean
import hashlib
import sys
import numpy as np
from reference import (E, E39, OLD, ROOT, STORE, POOL, N, H, SLOTS, C, keys_and_pages,
                       pinned, sha, load, source, layout, expected_digest, ints, read)


def controls(raw):
    trials = {}
    for row in ints(raw/"cost.csv"):
        k,r,b,j,t = (row[s] for s in ("slots","rep","batch","group","trial"))
        nums = tuple(row[h] for h in ("emit_ns","bell_ns","cq_ns"))
        assert (nums[0]>0)==(j==0) and min(nums[1:])>0
        assert (k,r,b,j,t) not in trials
        trials[k,r,b,j,t] = (row["pages"],sum(nums))
    return trials


def projected(trials,k,r,b,num):
    before=[sum(trials[2,r,b,v,m][1] for v in (0,1)) for m in range(6)]
    after=[sum(trials[k,r,b,v,m][1] for v in range(num)) for m in range(6)]
    return median(x-y for x,y in zip(after,before))*14.56128/67/1e3


def commands(run,counts):
    rec=pinned(run)
    assert rec["environment"]["resource"]=="gpu"
    raw=run/"raw"
    metadata=load(raw/"checks.json")
    assert metadata["pairs_per_pass"]==49_491_635
    assert metadata["bytes_used"]<7*2**30
    for f,h in load(raw/"inputs.json").items():
        assert sha(f)==h
    trials=controls(raw)
    # Recompute owner multiplicities and valid rows from physical list sizes
    # without using the producer's directory, plan or GPU distribution routine.
    ranks=np.load(source(OLD/"host-routegemm-002/raw/ranks.npz"))
    sizes=np.load(source(OLD/"design-layout-001/raw/ranges.npz"))["count"].ravel()
    check=np.load(E39.parent/"gpu/device-001/production.npz")
    assert np.array_equal(check["sizes"],sizes)
    assert all(np.array_equal(check["rank"][16*r:16*(r+1),:,:93].reshape(-1,93),
                              ranks[f"p{r}"][:,:93]) for r in range(2))
    ntrial=0
    for k in SLOTS:
        plan=layout(counts,k)
        assert ints(raw/f"plan{k}.csv")==plan
        delta=[]
        extra=[]
        for r in (0,1):
            path=ROOT/f"build/e054-subslots/{run.name}/k{k}/commands{r}.bin"
            assert expected_digest(plan,r,path)==sha(path)==metadata["sq"][str(path)]
            pairs=0
            for b,n in enumerate(counts):
                chosen=ranks[f"p{r}"][64*b:64*b+64]
                heads=np.concatenate((chosen[:,:93],chosen[:,:38]+H),axis=1)
                own=np.bincount(heads.ravel(),minlength=2*H)
                idx=np.flatnonzero((own>0)&(sizes>0))
                lens=(sizes[idx]+3)//4
                lo=lens.cumsum()-lens
                assert int(lens.sum())==n
                rows=[q for q in plan if q["batch"]==b]
                extra.append(2*(len(rows)-2))
                delta.append(projected(trials,k,r,b,len(rows)))
                for q in rows:
                    for t in range(-1,6):
                        assert trials[k,r,b,q["group"],t][0]==q["pages"]
                        ntrial+=1
                    a=q["within"]
                    z=a+q["pages"]
                    valid=lambda p: np.minimum(sizes[idx],4*np.maximum(0,p-lo))
                    part=int(np.dot(own[idx],valid(z)-valid(a)))
                    assert part>0
                    pairs+=part
            assert pairs==49_491_635
        print(f"k={k} {len(plan)} groups/pass, {pairs} weighted query-row pairs, "
              f"estimated incremental controls us/batch mean {mean(delta):.6f} max {max(delta):.6f}, "
              f"surcharge floor mean {mean(extra):.6f}, exceeds floor {sum(a>b for a,b in zip(delta,extra))}/32")
    assert ntrial==len(trials) and len(metadata["sq"])==2*len(SLOTS)
    print("PASS",ntrial,"control samples with warmups,",2*N*len(SLOTS),
          "physical addresses, placements and epochs. Control fixture bytes",metadata["bytes_used"])


if __name__=="__main__":
    assert __debug__
    commands(E/"results"/(sys.argv[1] if len(sys.argv)>1 else "gpu-001"),keys_and_pages())
