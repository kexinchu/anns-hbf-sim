"""Export measured service, screened candidates, and independently accepted operating points."""
import csv
import json
from pathlib import Path
from statistics import mean

OUT = Path("build/strongdram")
DEST = Path(__file__).parent / "results.csv"

def main():
    rows = []
    for size in (1,10):
        result = json.loads((OUT/f"{size}m.summary.json").read_text())
        for test, entries in [
            ("screen",result["contenders"]), ("confirmation",result["confirmation"]),
            ("matched external 80 MB/s",[dict(method=result["best"]["method"],b=1,
                workers=json.loads((OUT/f"{size}m.{result['best']['method']}.1.json").read_text())["workers"],
                rate=result["matched80"]["target_qps"],trials=result["matched80"]["trials"],passed=all(
                    t["lat_ms"]<=10 for t in result["matched80"]["trials"]))]),
        ]:
            for entry in entries:
                sample=json.loads((OUT/f"{size}m.{entry['method']}.{entry['b']}.json").read_text())
                done=mean(t["completed_qps"] for t in entry["trials"])
                rows.append(dict(millions=size,test=test,method=entry["method"],batch=entry["b"],
                    workers=entry["workers"],passed=entry["passed"],offered_qps=entry["rate"],
                    completed_qps=done,mean_ms=mean(t["lat_ms"] for t in entry["trials"]),
                    max_seed_mean_ms=max(t["lat_ms"] for t in entry["trials"]),
                    recall=sample["recall"],peak_gib=result["peak"],useful_GBps=done*256*1024/1e9,
                    raw_host_to_gpu_GBps=0 if entry["method"]=="cpu" else done*256*1024/1e9))
    with DEST.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

if __name__=="__main__":main()
