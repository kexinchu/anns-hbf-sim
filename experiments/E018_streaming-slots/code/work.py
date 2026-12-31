"""T044. CPU preparation of per-query work for consecutive E016 page slots.

Run from the repository root: python -B work.py FRESH_RAW_DIR
load(raw, "geometric")[(original_trace_row, chunk_mib)] returns int32[segments,b].
No CUDA or device I/O. Logical duplicate records are charged individually.
"""
from hashlib import sha256
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
GRID = EXP/"configs/grid.json"
SOURCE = EXP.parent/"E016_batch-flow/results"
ORIGIN = EXP.parent/"E004_single-copy-layout/results/layout-001/raw/input-sha256.json"
BASE = ROOT/"build/tier30/spann"
GT = ROOT/"build/laion-ivf/scale/data/30m.gt.npy"
GROUPS = {"geometric":"gpu-001", "boundary":"edge-001"}
N = 30_000_000


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(raw, group):
    """Return a mapping keyed by the original E016 row index and chunk MiB."""
    name = {v:k for k,v in GROUPS.items()}.get(group,group)
    check(name in GROUPS, f"unknown trace group {group}")
    with np.load(Path(raw)/f"work-{name}.npz", allow_pickle=False) as f:
        index = f["index"]
        values = f["counts"]
        check(f["group"].item()==name and values.dtype==np.int32, "wrong work archive")
    out = {}
    cursor = 0
    for row,mib,n,b,offset,total in index.tolist():
        check(offset == cursor and n>0 and b>0 and (row,mib) not in out, "bad index")
        cursor += n*b
        x = values[offset:cursor].reshape(n,b)
        check(x.sum()==total and (x>=0).all(),"invalid work matrix")
        x.setflags(write=False)
        out[row,mib] = x
    check(cursor==len(values),"unreferenced data")
    return out


def physical_index(ids, offsets, digest):
    # Same three-owner stable layout as E016. Unassigned owners sort last.
    sig = np.full(N,(1<<51)-1,dtype="u8")
    for h in range(len(offsets)-2,-1,-1):
        rows = ids[offsets[h]:offsets[h+1]]
        sig[rows] = (sig[rows] >> 17) | (h << 34)
    perm = np.argsort(sig,kind="stable").astype("i4")
    del sig
    slot = np.empty(N,"i4")
    slot[perm] = np.arange(N,dtype="i4")
    check(sha256(slot).hexdigest()==digest, "E004 tuple mapping changed")
    return slot


def query_work(postings, winners, heads):
    """Sorted physical slots for every active posting, and archived winners' locations."""
    p = np.sort(postings)
    left = p.searchsorted(winners)
    count = p.searchsorted(winners,side="right")-left
    check(np.all((count>0) | heads), "archived winner absent from candidate set")
    check(len(winners)==len(np.unique(winners))==10, "invalid ordered answer")
    check(count.max()<=3, "posting multiplicity exceeds tuple width")
    return p,left,count,heads


def segment_work(query, boundaries):
    """Count by lower bounds. Repeated slots always land in the same segment.

    If the same ID can occur repeatedly, keeping ten *records* then deduplicating
    can lose a winner. For rank j every better candidate is in the archived
    Top-10. Its multiplicity is known, so this test is exact without rescoring.
    Test a second ordering with 64-record tiles in physical slot order.
    """
    p,left,count,heads = query
    cuts = np.empty(len(boundaries)+2,dtype="i4")
    cuts[0],cuts[-1] = 0,len(p)
    cuts[1:-1] = p.searchsorted(boundaries)
    sizes = np.diff(cuts)
    chunk = cuts[1:-1].searchsorted(left,side="right")
    better = {}   # number of strictly better records per segment
    tiles = {}    # likewise within sorted-slot tiles
    lost_chunk,lost_tile = [],[]
    for j,(s,k,pos,head) in enumerate(zip(chunk.tolist(),count.tolist(),left.tolist(),heads.tolist())):
        if k==0:
            continue
        if better.get(s,0)>=10 and not head:
            lost_chunk.append(j)
        better[s] = better.get(s,0)+k
        start = pos-int(cuts[s])
        lanes = [(s,t//64) for t in range(start,start+k)]
        if not head and all(tiles.get(t,0)>=10 for t in lanes):
            lost_tile.append(j)
        for tile in lanes:
            tiles[tile] = tiles.get(tile,0)+1
    return sizes,lost_chunk,lost_tile


def prepare_queries(ids,off,slot,directory,trace):
    # A physical slot has a single ID and a single ranking key for a given query.
    # Signed zeros / ties are handled by using the original ordered IDs.
    queries = []
    for rank,mask,ans in zip(trace["selected_heads"],trace["active"],trace["answers"]):
        active = rank[mask].astype(int)
        posting = np.concatenate([ids[off[h]:off[h+1]] for h in active])
        heads = np.isin(ans,directory["heads"][rank[:10]])
        queries.append(query_work(slot[posting],slot[ans],heads))
    check(len(queries)==2048,"p35 trace changed")
    return queries


def check_hash(path, manifest, known=None):
    name = str(path.relative_to(ROOT))
    with path.open("rb") as f:
        value = hashlib.file_digest(f,"sha256").hexdigest()
    if known is not None:
        check(value==known[name],f"input changed: {name}")
    manifest[name]=value


def process(raw, group, cfg, queries, trace, gt, manifest):
    source = SOURCE/GROUPS[group]
    meta = json.loads((source/"run.json").read_text())
    check(meta["status"]=="completed" and meta["exit_code"]==0, "incomplete E016 run")
    folder = source/"raw"
    for name in ("trace.npz","pages.i32"):
        check_hash(folder/name,manifest,meta["raw_sha256"])
    with np.load(folder/"trace.npz") as f:
        d = {k:v.astype("i8") for k,v in zip(f["columns"],f["data"].T)}
        ans = f["answer"]
    starts = np.cumsum(d["b"])-d["b"]
    nominal = d.get("nominal",d["b"])
    pages = np.memmap(folder/"pages.i32","<i4","r")
    check(len(pages)==d["n"].sum() and len(ans)==d["b"].sum(),"length mismatch")
    check(np.array_equal(d["offset"],np.cumsum(d["n"])-d["n"]),"page offset mismatch")
    keys,arrays,stats = [],[],{}
    cursor = 0
    for target in cfg[group]:
        rows = np.flatnonzero((nominal==target)&(d["split"]==0))
        rows = rows[np.lexsort((d["lo"][rows],d["rep"][rows]))]
        seen = np.zeros(2048,"i4")
        hits = 0
        agg = {m:dict(segments=0,records=0,query_count=0,queries_with_duplicates=0,
                      duplicate_records=0,loss_queries_chunk=0,loss_ids_chunk=0,
                      loss_queries_tile64=0,loss_ids_tile64=0) for m in cfg["chunks_mib"]}
        for row in rows.tolist():
            rep,lo,b,n,offset = (int(d[k][row]) for k in ("rep","lo","b","n","offset"))
            check(b==min(target,1024-lo) and lo%target==0 and rep in (0,1),"tail batch mismatch")
            begin = 1024*rep+lo
            span = slice(begin,begin+b)
            seen[span] += 1
            result = ans[starts[row]:starts[row]+b]
            check(np.array_equal(result,trace["answers"][span]), "ordered p35 answers changed")
            nhit = (result[:,:,None]==gt[lo:lo+b,None,:]).any(axis=-1).sum()
            check(nhit==d["hits"][row], "recall mismatch")
            hits += int(nhit)
            work = queries[span]
            union = np.unique(np.concatenate([q[0] for q in work]))
            pg = pages[offset:offset+n]
            # Compare the exact page sequence, not just its length or address range.
            check(len(union)==d["distinct"][row] and np.array_equal(np.unique(union//4),pg),
                  f"physical page union mismatch in {group} row {row}")
            repeat = [int(np.count_nonzero(np.diff(q[0])==0)) for q in work]
            for mib,item in agg.items():
                width = mib*256
                boundaries = pg[width::width]*4
                x = np.empty((len(boundaries)+1,b),dtype="i4")
                for lane,q in enumerate(work):
                    x[:,lane],lose,lose64 = segment_work(q,boundaries)
                    item["loss_queries_chunk"] += bool(lose)
                    item["loss_ids_chunk"] += len(lose)
                    item["loss_queries_tile64"] += bool(lose64)
                    item["loss_ids_tile64"] += len(lose64)
                    if lose and "first_loss_chunk" not in item:
                        item["first_loss_chunk"] = dict(row=row,query=lo+lane,rep=rep,ranks=[i+1 for i in lose])
                    if lose64 and "first_loss_tile64" not in item:
                        item["first_loss_tile64"] = dict(row=row,query=lo+lane,rep=rep,ranks=[i+1 for i in lose64])
                check(x.sum()==d["records"][row] and x.shape==((n+width-1)//width,b),"record mismatch")
                check(np.array_equal(x.sum(axis=0),[len(q[0]) for q in work]),"query totals changed")
                item["segments"] += len(x)
                item["records"] += int(x.sum())
                item["query_count"] += b
                item["queries_with_duplicates"] += sum(k>0 for k in repeat)
                item["duplicate_records"] += sum(repeat)
                keys.append([row,mib,len(x),b,cursor,int(x.sum())])
                arrays.append(x.ravel())
                cursor += x.size
        check(np.all(seen==1) and hits==19470,"coverage or hits changed")
        stats[target] = dict(batches=len(rows),hits=hits,denominator=20480,by_mib=agg)
        print(group,target,"batches",len(rows),"hits",hits,"duplicate records",next(iter(agg.values()))["duplicate_records"],
              "lost queries chunk/tile64",[(m,a["loss_queries_chunk"],a["loss_queries_tile64"]) for m,a in agg.items()],flush=True)
    with (raw/f"work-{group}.npz").open("xb") as f:
        np.savez_compressed(f,group=group,index=np.asarray(keys,dtype="i8"),counts=np.concatenate(arrays),
                            fields=["row","mib","segments","b","offset","records"])
    reread = load(raw,group)
    for (row,mib,n,b,_,_),x in zip(keys,arrays):
        check(np.array_equal(reread[row,mib],x.reshape(n,b)), "roundtrip mismatch")
    return stats


def main(raw):
    raw.mkdir(parents=True,exist_ok=True)
    check(not any((raw/f"work-{n}").exists() for n in ["geometric.npz","boundary.npz","audit.json"]),
          "choose a fresh run directory")
    cfg = json.loads(GRID.read_text())
    manifest = {}
    known = json.loads(ORIGIN.read_text())
    for path in (GRID,Path(__file__).resolve(),ORIGIN):
        check_hash(path,manifest)
    for path in (BASE/"directory.npz",BASE/"posting_ids.i32",BASE/"staged/p35.npz",GT):
        check_hash(path,manifest,known)
    directory = dict(np.load(BASE/"directory.npz"))
    trace = dict(np.load(BASE/"staged/p35.npz"))
    gt = np.load(GT)[256:1280]
    ids = np.memmap(BASE/"posting_ids.i32","<i4","r")
    off = directory["record_offsets"]
    check(len(ids)==off[-1] and np.array_equal(np.diff(off),directory["counts"]), "bad posting directory")
    slot = physical_index(ids,off,known["tuple-slot"])
    print("tuple-slot",known["tuple-slot"],flush=True)
    queries = prepare_queries(ids,off,slot,directory,trace)
    del slot,ids
    stats = {group:process(raw,group,cfg,queries,trace,gt,manifest) for group in GROUPS}
    with (raw/"work-audit.json").open("x") as f:
        json.dump(dict(inputs=manifest,tuple_slot=known["tuple-slot"],numpy=np.__version__,python=sys.version,
                       groups=stats),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    main(parser.parse_args().raw)
