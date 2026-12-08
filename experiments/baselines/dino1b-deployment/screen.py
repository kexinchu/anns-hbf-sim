"""Fixed-page service ceilings. Inputs come from RaBitQ-SSD Fig. 9 and §5.1."""
import csv
from pathlib import Path

pages = 544.2
single_disk_iops = 1_630_000
rows = []
for disks in (1, 2, 4, 8):
    rows.append(("SSD ideal striping", disks, "", single_disk_iops * disks / pages))
for banks in (64, 128, 256, 512):
    for sense_us in (5, 12, 20):
        rows.append(("HBF ideal service", banks, sense_us, banks * 1e6 / sense_us / pages))
with Path(__file__).with_name("ceilings.csv").open("w") as out:
    writer = csv.writer(out)
    writer.writerow(("scenario", "disks_or_total_independent_banks", "sense_us", "fixed_page_qps_reference_or_conditional_ceiling"))
    writer.writerows(rows)
assert 75e9 < 2*512*2**30 - 10**9*1024 < 76e9
