"""Build synthetic fees for the diagnostic case where all replaceable kernel fees vanish."""
import csv
import sys
from pathlib import Path

bill, out = map(Path, sys.argv[1:])
with bill.open() as source:
    entries = [r for r in csv.DictReader(source) if r["scenario"]=="projected"]
assert len(entries)==32 and len({r["batch"] for r in entries})==32
with (out/"synthetic.csv").open("x", newline="") as target:
    writer=csv.DictWriter(target,fieldnames=["batch","path","delta_us"])
    writer.writeheader()
    for row in entries:
        # Both sensitivity rates saturate the audited old-cost cap.
        delta = -2.001*float(row["credit_limit_us"])/float(row["factor"])
        writer.writerow(dict(batch=row["batch"],path="span",delta_us=delta))
