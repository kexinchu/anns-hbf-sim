"""F137–139. Arithmetic constraints from archived E009, with no GPU calls or timing runs."""
from pathlib import Path
import hashlib
import json
import numpy as np

src=Path("experiments/E009_aligned-replica/results/paired-001/raw/batches.npz")
record=json.loads((src.parents[1]/"run.json").read_text())
assert hashlib.sha256(src.read_bytes()).hexdigest()==record["raw_sha256"][str(src)]
b=dict(np.load(src))
x=dict(zip(b["columns"],b["data"].T))
assert np.array_equal(np.sort(x["trace_index"]),np.arange(512))
assert np.array_equal(b["ids"][:,0],b["ids"][:,1])
bpcie=16*8*128/130/8
bgddr=8001e-3*2*128/8
print("E009 trace SHA256",record["raw_sha256"][str(src)])
print("GB/s, Gen4x8 and GDDR assumption",bpcie,bgddr)
print("Peak 3072 GB/s needs pages/s, subreads/s, BDP pages",3072e9/4096,3072e9/64,3072e9*20e-6/4096)
print("16B SQ, 8B CQ per page at peak (GB/s)",3072*16/4096,3072*8/4096)
print("page QD, ideal bound GB/s",[(qd,min(3072,qd*4096/20000)) for qd in (512,4096,20000)])
print("16 x 16k command credits, child count for 4 KiB and resident pages",
      [(size,4096//size,16*16384//(4096//size)) for size in (64,256,512,4096)])
print("scope", "aligned", "single")
p=np.column_stack([x["old_pages"],x["tuple_pages"]])
host=p*4096
media=np.column_stack([x["old_wait_ms"],x["tuple_wait_ms"]])
compute=np.column_stack([x["old_ms"],x["issue_ms"]+x["indirect_ms"]])+x["route_ms"][:,None]
def fmt(a):
    return " ".join(f"{v:.6f}" for v in a)
def qps(ms):
    return 4000/ms.mean(0)
def show(tag,ms):
    q=qps(ms)
    print(tag,"ms",fmt(ms.mean(0)),"QPS",fmt(q),"ratio",round(q[1]/q[0],6))
print("batch MB",fmt(host.mean(0)/1e6))
print("active GB/s",fmt(host.sum(0)/media.sum(0)/1e6))
print("service GB/s",fmt(host.sum(0)/(compute+media).sum(0)/1e6))
show("Legacy E009",compute+media)
floor=host/bgddr/1e6
print("ideal 256.032 GB/s once ms",fmt(floor.mean(0)))
print("additional contiguous D2D minimum ms (GDDR read and write)",fmt(2*floor.mean(0)))
print("hypothetical PCIe Gen4x8 one-way minimum ms (non-HBF)",fmt((host/bpcie/1e6).mean(0)))
for bw in (256.032,512,1024,1536,3072):
    # Optimistic one-way landing. No throughput or retention guarantee.
    # Full-page writes start no earlier than the first complete response.
    sink_ms=host/bw/1e6
    first_ms=0.020+4096/192/1e6
    ms=compute+np.maximum(media,first_ms+sink_ms)
    show("paired ceilings at "+str(bw),ms)
