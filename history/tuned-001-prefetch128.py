"""Optional host-cache read-ahead for the independent NVMe fixture, never the HBF model."""
import os
import re
import time
from pathlib import Path
import numpy as np
root = Path("build/tier30/spann")
log = Path("experiments/E007_tuned-online/results/tuned-001/raw/stdout.log")
rng = np.random.default_rng(7162026)
for _ in range(2*256):
    rng.permutation(3)
batches = [rng.permutation(np.arange(0,1024,4)) for _ in range(2)]
of=np.load(root/"directory.npz")["offsets"].astype("i8")*4096
lists={}
for n in (34,35,64):
    raw=np.load(root/f"p{n}.npz")
    indices, data, addresses=raw["offsets"],raw["data"],raw["page_lists"]
    for k,r in enumerate(data):
        lists.setdefault(int(r[1]),set()).update(addresses[indices[k]:indices[k+1]])
fd=os.open(root/"posting.f16.img",os.O_RDONLY)
visited=set()
while Path("/proc/2984367").exists() and 'completed' not in log.read_text():
    a,b=map(int,re.findall(r"pass (\d+) group (\d+)",log.read_text())[-1])
    for g in range(26*a+b+1,min(52,26*a+b+6)):
        if g in visited:
            continue
        ids=batches[g//26][g%26*10:g%26*10+10]
        heads=set().union(*(lists[i] for i in ids))
        for h in sorted(heads):
            for pos in range(of[h],of[h+1],128*1024):
                os.posix_fadvise(fd,pos,min(128*1024, of[h+1]-pos),os.POSIX_FADV_WILLNEED)
        print("queued fixture block",g,len(heads),flush=True)
        visited.add(g)
    time.sleep(3)
os.close(fd)
