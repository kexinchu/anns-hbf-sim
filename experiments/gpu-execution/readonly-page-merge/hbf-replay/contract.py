"""Focused replay checks for cache-set dependencies, QD, and non-overlappable GPU work."""
import subprocess
import sys

from sweep import paired_breakdown


def trace(warps, gate=0, tail=0):
    total = gate + tail + max(t + sum(gaps for _, gaps in fills) for t, fills in warps)
    image = 1+max(page for _, fills in warps for page, _ in fills)
    rows = [f"{image} {len(warps)} {gate} {tail} {total}"]
    for t, fills in warps:
        pairs = " ".join(f"{page} {gap}" for page, gap in fills)
        rows.append(f"{len(fills)} {t} {pairs}")
    return "\n".join(rows)+"\n"


def run(data, qd, sense="2720000", valid=True):
    r = subprocess.run([sys.argv[1],sense,str(qd)], input=data, text=True, capture_output=True)
    if not valid:
        assert r.returncode, "invalid trace accepted"
        return
    r.check_returncode()
    return tuple(map(int,r.stdout.split()))


two = [(0,[(0,0)]), (0,[(1,0)])]
a = run(trace(two),1)
b = run(trace(two),2)
assert a[1:]==(2,1,128,2) and b[1:]==(2,2,128,2) and a[0]>b[0]
assert run(trace(two,gate=4321000,tail=1234000),2)[0] == b[0]+5555000
one = [(1300,[(0,7000),(2,4000),(0,2000)]), (10,[])]
assert run(trace(one,gate=100,tail=220),2,"instant")[0]==14620
assert run(trace(one),1)==run(trace(one),2)
assert run(trace(one),2)[1:4]==(3,1,192)
wrong = trace(two).replace("1 0 1 0","1 0 0 0")
run(wrong,2,valid=False)
print("PASS instant baseline; sort/tail gates; concurrent independent sets; one outstanding per set; repeated fills")

def unique(data, policy):
    return subprocess.run([sys.argv[1],"2720000","2",policy],input=data,
                          text=True,capture_output=True)

reassigned = trace([(0,[(1,0)]),(0,[(0,0)])])
run(reassigned,2,valid=False)
for policy in ("unique-fifo","unique-bank","unique-longest"):
    result = unique(reassigned,policy)
    result.check_returncode()
    assert tuple(map(int,result.stdout.split()))[1:] == (2,2,128,2)
    assert unique(wrong,policy).returncode

# A saved fill can still lose when the GPU overhead exceeds exposed media savings.
base = dict(sense_ps=200000,qd=5,batch=4)
rows = [dict(base,policy="candidate",fills=2009,gpu_only_ps=57344001,
             sort_ps=0,e2e_ps=291090438),
        dict(base,policy="grouped",fills=1784,gpu_only_ps=78847997,
             sort_ps=18432001,e2e_ps=292673937)]
point, = paired_breakdown(rows)
assert point["pages_saved"] == 225 and point["gpu_extra_ps"] == 21503996
assert point["exposed_hbf_wait_saved_ps"] == 19920497
assert point["net_saved_ps"] == -1583499 and point["break_even_sort_ps"] == 16848502
