"""Replay frozen per-warp fill streams, and pair policies within each BIGANN batch."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import statistics as st
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def output_csv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired_breakdown(rows):
    # Subtract the measured GPU-only envelope before attributing time to HBF.
    cells = {}
    for row in rows:
        key = (row["sense_ps"], row["qd"], row["batch"])
        policies = cells.setdefault(key, {})
        if row["policy"] in policies:
            raise ValueError(f"duplicate policy for {key}")
        policies[row["policy"]] = row
    paired = []
    for (sense, qd, batch), cell in sorted(cells.items()):
        a, g = cell["candidate"], cell["grouped"]
        pages = a["fills"] - g["fills"]
        extra_gpu = g["gpu_only_ps"] - a["gpu_only_ps"]
        wait_a = a["e2e_ps"] - a["gpu_only_ps"]
        wait_g = g["e2e_ps"] - g["gpu_only_ps"]
        saved_wait = wait_a - wait_g
        net = saved_wait - extra_gpu
        paired.append(dict(sense_ps=sense, qd=qd, batch=batch, pages_saved=pages,
                           gpu_extra_ps=extra_gpu, exposed_hbf_wait_saved_ps=saved_wait,
                           net_saved_ps=net, break_even_sort_ps=g["sort_ps"]+net,
                           break_even_wait_ns_per_saved_page=extra_gpu/(pages*1000) if pages>0 else ""))
    return paired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--trace-dir", type=Path, default=ROOT/"traces")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True, help="build directory for restartable raw receipts")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--sense-us", nargs="+", default=["0.1","2.72","8"])
    p.add_argument("--qd", type=int, nargs="+", default=[1,4,8,16,64])
    a = p.parse_args()
    binary = a.binary.resolve()
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    traces = sorted(a.trace_dir.glob("*.txt.gz"))
    ref = json.loads((ROOT.parent/"bigann-4060.json").read_text())["measured"]["device"]
    if len(traces) != 16 or a.jobs < 1 or any(q < 1 or q > 64 for q in a.qd):
        raise ValueError("expected 16 frozen traces, positive worker count and QD 1..64")
    senses = [int(Decimal(v)*1_000_000) for v in a.sense_us]
    if min(senses) < 1 or len(set(senses)) != len(senses) or len(set(a.qd)) != len(a.qd):
        raise ValueError("expected distinct grid values and positive sense time")
    a.out.mkdir(parents=True, exist_ok=True)
    a.cache.mkdir(parents=True, exist_ok=True)

    def one(path, sense, qd):
        mode, b = path.name.split(".")[0].split("-")
        batch = int(b)
        data = gzip.decompress(path.read_bytes())
        key = hashlib.sha256(data).hexdigest()
        cache = a.cache/f"{digest}-{key}-{sense}-{qd}.txt"
        cached = cache.exists()
        if cached:
            receipt = cache.read_text()
        else:
            r = subprocess.run([binary,str(sense or "instant"),str(qd)],input=data,
                               stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            if r.returncode:
                raise RuntimeError(f"{path.name} {sense=} {qd=}: {r.stderr.decode()}")
            receipt = r.stdout.decode()
        e2e, fills, peak, commands, nsense = map(int,receipt.split())
        _, _, sort, _, gpu_only = map(int,data.splitlines()[0].split())
        count = ref["checks"][batch]["policies"][mode]["fills"]
        samples = [t for t in ref["samples_us"] if t["batch"]==batch]
        measured_gpu = round(st.median(t[mode] for t in samples)*1e6)
        measured_sort = round(st.median(t["sort_only"] for t in samples)*1e6) if mode=="grouped" else 0
        if gpu_only != measured_gpu or sort != measured_sort:
            raise RuntimeError("trace differs from archived GPU calibration")
        if not (fills==count and 1<=peak<=qd and 0<=nsense<=commands and
                ((sense and commands==64*fills and e2e>=gpu_only) or
                 (not sense and commands==0 and e2e==gpu_only))):
            raise RuntimeError("receipt disagrees with captured workload")
        if not cached:
            with tempfile.NamedTemporaryFile(mode="w",dir=a.cache,delete=False) as f:
                f.write(receipt)
            Path(f.name).replace(cache)
        return dict(sense_ps=sense,qd=qd,batch=batch,policy=mode,fills=fills,peak_qd=peak,
                    responses_64B=commands,senses=nsense,gpu_only_ps=gpu_only,
                    sort_ps=sort,e2e_ps=e2e)

    rows = []
    # Instant media tests the exact uncoupled, uninstrumented GPU timing identity.
    for path in traces:
        one(path,0,64)
    print("PASS all 16 zero-delay GPU-envelope controls",flush=True)
    ordered = sorted(traces,key=lambda p:(p.name.split("-")[1],p.name))
    work = [(t,s,q) for s in senses for q in a.qd for t in ordered]
    bycell = {}
    with ThreadPoolExecutor(a.jobs) as pool:
        futures = [pool.submit(one,*v) for v in work]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            key = row["sense_ps"],row["qd"]
            cell = bycell.setdefault(key,[])
            cell.append(row)
            if len(cell)==16:
                print("complete",key,"cells",sum(len(v)==16 for v in bycell.values()),flush=True)
    rows.sort(key=lambda r:(r["sense_ps"],r["qd"],r["batch"],r["policy"]))
    output_csv(a.out/"batches.csv",rows)
    output_csv(a.out/"paired.csv",paired_breakdown(rows))
    summary = []
    for (s,q), cell in sorted(bycell.items()):
        paired = {(r["batch"],r["policy"]):r for r in cell}
        A = [paired[b,"candidate"]["e2e_ps"]/1e6 for b in range(8)]
        B = [paired[b,"grouped"]["e2e_ps"]/1e6 for b in range(8)]
        savings = [x-y for x,y in zip(A,B)]
        sort_budget = [d + paired[b,"grouped"]["sort_ps"]/1e6 for b,d in enumerate(savings)]
        summary.append(dict(sense_us=s/1e6,qd=q,candidate_median_us=st.median(A),
                            grouped_median_us=st.median(B),paired_net_us=st.median(savings),
                            paired_pct=st.median(d*100/x for d,x in zip(savings,A)),
                            wins=sum(d>0 for d in savings),min_net_us=min(savings),max_net_us=max(savings),
                            median_break_even_sort_us=st.median(sort_budget)))
    output_csv(a.out/"summary.csv",summary)


if __name__ == "__main__":
    main()
