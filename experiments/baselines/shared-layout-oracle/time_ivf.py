"""Shared physical placement certificates for the existing cold rerank simulator."""
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
GATE = ROOT / "hbf-anns-gate1-2026-11-12"
spec = importlib.util.spec_from_file_location("io_model", ROOT / "hbf-anns-strict-2026-11-02/simulate.py")
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)
ids = np.load(GATE / "candidates-rabitq7-p1024-test.npz")["ids"][:, :16]
pairing = np.load(OUT / "ivf_pairing.npz")
vpage = dict(zip(map(int, pairing["vectors"]), map(int, pairing["page"])))
baseline = [set(map(int, q // 2)) for q in ids]
packed = [{vpage[int(v)] for v in q} for q in ids]
results = {}
for name,batch,layouts in (("bank_only",1,baseline),("1",1,packed),("bank_only_128",128,baseline),("128",128,packed)):
    current=layouts
    if name == "128":
        data=np.load(OUT / "ivf_batch128_balanced.npz")
        mapping=dict(zip(map(int,data["vectors"]),map(int,data["page"])))
        current=[{mapping[int(v)] for v in q} for q in ids]
    batches = [set.union(*current[i:i+batch]) for i in range(0,len(ids),batch)]
    windows = defaultdict(list)
    for wi, pages in enumerate(batches):
        for p in pages:
            windows[p].append(wi)
    # First place pages that serve multiple windows. Balance bank and channel work.
    bank_load = np.zeros((len(batches),256),dtype=int)
    channel_load = np.zeros((len(batches),16),dtype=int)
    physical = {}
    slots = Counter()
    for p in sorted(windows,key=lambda p:(-len(windows[p]),p)):
        wis = windows[p]
        bc = bank_load[wis].max(axis=0)
        cc = channel_load[wis].max(axis=0)
        score = 1024 * bc + np.tile(cc,16)
        candidates = np.flatnonzero(score == score.min())
        bank = min(map(int,candidates),key=lambda b:(slots[b],b))
        physical[p] = 256*slots[bank]+bank
        slots[bank] += 1
        bank_load[wis,bank] += 1
        channel_load[wis,bank%16] += 1
    assert len(set(physical.values()))==len(physical)
    # Every used bank has room in the full two-million-vector corpus.
    assert max(slots.values()) < 1_000_000 // 256
    old_by_window, new_by_window, lower = [], [], []
    tR, tau = 12., 4096/24000
    for i in range(0,len(ids),batch):
        def elapsed(q):
            return model.simulate(q,banks=256,channels=16,tr=tR,cbw=24000.,
                                  slots=2,full=True,outstanding=32)["service_us"]
        old_by_window.append(elapsed([{p:4096 for p in q} for q in baseline[i:i+batch]]))
        new_by_window.append(elapsed([{physical[p]:4096 for p in q} for q in current[i:i+batch]]))
        # At least ceil(distinct vectors / 2) pages; initial sense before any transfer.
        pages = len(set.union(*baseline[i:i+batch])) if "bank_only" in name else (len(np.unique(ids[i:i+batch]))+1)//2
        lower.append(max(k*tR+((pages-(k-1)*256+15)//16)*tau
                         for k in range(1,(pages+255)//256+1)))
    for old,new,lb in zip(old_by_window,new_by_window,lower):
        assert old+1e-8>=new and new+1e-8>=lb
    results[name] = dict(mean_old_us=np.mean(old_by_window),mean_feasible_us=np.mean(new_by_window),
                          mean_lower_us=np.mean(lower),N=len(lower),max_loaded_slots=max(slots.values()),
                          baseline_us=old_by_window if batch>1 else None,
                          feasible_us=new_by_window if batch>1 else None)
(OUT/"time_ivf.json").write_text(json.dumps(results,indent=2)+"\n")
print(results)
