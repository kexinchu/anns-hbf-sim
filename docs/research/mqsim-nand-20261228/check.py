"""Offline arithmetic only. Read recorded E039/E040 service clocks and E037 comparisons."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments"
TO_LIST = EXP / "E039_gpu-ftl-sg3/results/order-clock-001"
TO_LIMITS = EXP / "E040_sg3-sustain/results/limits-001"
PAGE = 4096
LOCK_PS = 2_000_000 + 32_000 + 2_000
assert __debug__


def recorded(run, suffix, filename="stats.json"):
    manifest = json.loads((run / "run.json").read_text())
    assert manifest["status"] == "completed" and manifest["exit_code"] == 0
    path = run / "raw" / suffix / filename
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == manifest["raw_sha256"][str(path.relative_to(ROOT))]
    return json.loads(data)


def pair(run, tag, width):
    stats = [recorded(run, tag + str(r)) for r in range(2)]
    for r, s in enumerate(stats):
        assert s["rep"] == r and s["tr_us"] == 2 and s["drained"] and not s["prefix"]
        assert s["pages"] == s["delivered"] == s["senses"] == s["cq_retired"] == 11_559_448
        assert not s["cache_hits"] and s["peak_arb"] <= width*256
        assert s.get("parallel", width) == width and s["strict"] == (width == 1)
        if run == TO_LIMITS:
            assert (s["issue_ps"], s["sink_ticks"], s["loss_permille"]) == (1000,4096,1000)
            rec = recorded(run, tag + str(r), "receipt.json")
            cmd = rec["command"]
            assert rec["returncode"] == 0
            assert cmd[1:-1] == ["--limits",str(width),"1000","4096","1000",
                "--gpu-sq",str(original_input),str(r),"2",str(int(width == 1))]
        assert s["core_busy_ps"] == 32000*s["senses"]
    seconds = sum(s["wall_ticks"] for s in stats)/3e12
    total_reads = sum(s["senses"] for s in stats)
    qps = 2048/seconds
    byte_per_query = total_reads*PAGE/2048
    # Lock spans sense, queueing for the Core link, transfer and propagation.
    mean_busy = (total_reads*LOCK_PS + sum(s["core_wait_ps"] for s in stats))/(seconds*1e12)
    peak = max(s["peak_arb"] for s in stats)
    assert mean_busy <= peak
    print(f"{tag} {qps:.2f} QPS, {byte_per_query:.0f} B/query, "
          f"{byte_per_query*qps/1e12:.6f} TB/s, mean locks {mean_busy:.2f}, peak {peak}")
    return byte_per_query


stable = TO_LIST.parent / "stable-001"
manifest = json.loads((stable / "run.json").read_text())
original_input = Path(manifest["working_directory"]) / stable.relative_to(ROOT) / "raw/input"
inputs = recorded(TO_LIMITS, "", "inputs.json")["inputs"]
assert set(inputs) == {str((stable/"raw/input"/name).relative_to(ROOT))
                       for name in ("commands0.bin","commands1.bin","fees.csv")}
for path, digest in inputs.items():
    assert manifest["raw_sha256"][path] == digest
    with (ROOT/path).open("rb") as fp:
        assert hashlib.file_digest(fp, "sha256").hexdigest() == digest
b = pair(TO_LIST, "list_gemm/r", 8)
for name, width in (("base",8),("half",4),("pair",2),("bank",1)):
    assert pair(TO_LIMITS, name+"-r", width) == b
cap = 256*PAGE*1e12/LOCK_PS
print(f"strict no-hit ceiling {cap/1e12:.6f} TB/s, {cap/b:.2f} QPS")
for rate in (38_000*b, 3e12):
    print(f"{rate/1e12:.6f} TB/s needs at least {rate*LOCK_PS/1e12/PAGE:.3f} mean busy locks")
with (EXP/"E037_hbf-sg3-validation/analysis/verified/service.csv").open() as fp:
    rows = list(csv.DictReader(fp))
assert len(rows) == 8
errors = [float(x["ours_us"])/float(x["mqsim_us"])-1 for x in rows]
assert all(abs(float(x['delta_us'])-float(x['mq_delta_us'])) < 1e-5 for x in rows)
print(f"E037 maximum absolute relative difference to published MQSim windows {max(map(abs,errors)):.3%}")
old = json.loads((ROOT/"calibration/slug-hbf-anns/summary.json").read_text())
for key in ("ivf","graph"):
    for w in ("1","64"):
        s = old[key]["totals"]["2720"][w]
        print(f"earlier SIFT {key} W{w}: {s['hbf_ps']/1e9:.6f} ms local, {s['native_ns']/1e6:.6f} ms Slug")
