"""T048 CPU input preparation. CLI: refs.py FRESH_RAW_DIRECTORY.

Names are {nominal_batch}_{original_E016_row}. Within a batch each list has
its own slice ending at ends[j] (exclusive). pos is local page rank * 4 + lane.
count is the number of logical reads of that page, including SPANN replicas.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

EXP = Path(__file__).resolve().parents[1]
E18 = EXP.parent/"E018_streaming-slots"
WORK = E18/"results/work-001/raw"
sys.path.insert(0,str(E18/"code"))
import work

SOURCES = {48: "boundary", 64: "geometric"}
check = work.check


def pack(ordered_lists, pages, local_rank):
    """Map per-list physical positions to an ascending, unsegmented page trace."""
    check(len(pages)>0 and (np.diff(pages)>0).all() and 0<=pages[0]<=pages[-1]<len(local_rank),
          "physical page list is not increasing or out of bounds")
    local_rank[pages] = np.arange(len(pages),dtype="i4")
    ends = np.cumsum([len(a) for a in ordered_lists],dtype="<i4")
    physical = np.concatenate(ordered_lists)
    rank = local_rank[physical >> 2]
    # local_rank may contain old entries outside this batch. Verify the inverse.
    check(rank.min()>=0 and rank.max()<len(pages) and np.array_equal(pages[rank],physical>>2),
          "missing physical reference")
    pos = ((rank << 2) | (physical & 3)).astype("<i4",copy=False)
    lanes = np.bincount(pos,minlength=4*len(pages)).reshape(-1,4)
    count = lanes.sum(axis=1,dtype="<i4")
    check(count.min()>0 and len(pos)==ends[-1]==count.sum(), "orphan page or record count mismatch")
    return pos,ends,count,int(np.count_nonzero(lanes))


def validate_chunks(pos,ends,count,mask,row,matrices):
    """Rebuild the per-query and per-segment E018 work ledger from compact ranks."""
    n,b = len(count),len(mask)
    ends_q = ends[mask.sum(axis=1).cumsum()-1]
    offsets = np.r_[0,ends_q]
    width = 128*256
    base = np.empty(((n+width-1)//width,b),"i4")
    for lane,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
        base[:,lane] = np.bincount(pos[lo:hi]//(4*width),minlength=len(base))
    check(np.array_equal(base.sum(1),np.add.reduceat(count,np.arange(0,n,width))),"count/bin mismatch")
    for mib in (128,256,512,1024,1536,2048):
        x = np.add.reduceat(base,np.arange(0,len(base),mib//128),axis=0)
        check(np.array_equal(x,matrices[row,mib]),f"E018 per-query counts differ at row {row}, {mib} MiB")


def one_group(out,B,group,fixed,gt,heads_by_id,slot,ordered,local_rank,manifest,known):
    src = work.SOURCE/work.GROUPS[group]/"raw"
    for p in (src/"trace.npz",src/"pages.i32"):
        work.check_hash(p,manifest,known)
    archive = json.loads((WORK.parent/"run.json").read_text())
    work.check_hash(WORK/f"work-{group}.npz",manifest,archive["raw_sha256"])
    matrices = work.load(WORK,group)
    pages = np.memmap(src/"pages.i32","<i4","r")
    with np.load(src/"trace.npz",allow_pickle=False) as z:
        d = {k:x.astype("i8") for k,x in zip(z["columns"],z["data"].T)}
        ids = z["answer"]
    nominal = d.get("nominal",d["b"])
    rows = np.flatnonzero((d["split"]==0) & (nominal==B))
    rows = rows[np.lexsort((d["lo"][rows],d["rep"][rows]))]
    start = np.cumsum(d["b"])-d["b"]
    check(start[-1]+d["b"][-1]==len(ids) and d["n"].sum()==len(pages),"truncated E016 input")
    seen = np.zeros(2048,"i4")
    batches = []
    for i in rows.tolist():
        rep,lo,b,n,a = (int(d[k][i]) for k in ("rep","lo","b","n","offset"))
        check(lo%B==0 and b==min(B,1024-lo) and n==d["first"][i],"invalid full or tail batch")
        pg = pages[a:a+n]
        idx = slice(1024*rep+lo,1024*rep+lo+b)
        seen[idx] += 1
        active = fixed["active"][idx]
        rank = fixed["selected_heads"][idx]
        selected = rank[active].astype(int)
        check((active.sum(1)>0).all() and len(selected)==d["lists"][i],"active head count mismatch")
        lists = [ordered[int(h)] for h in selected]
        pos,ends,count,distinct = pack(lists,pg,local_rank)
        check(len(pos)==d["records"][i] and distinct==d["distinct"][i],"logical or distinct records changed")
        validate_chunks(pos,ends,count,active,i,matrices)
        ans = ids[start[i]:start[i]+b]
        check(np.array_equal(ans,fixed["answers"][idx]) and (np.diff(np.sort(ans,axis=1),axis=1)>0).all(),
              "ordered p35 IDs changed")
        hits = int((ans[:,:,None]==gt[lo:lo+b,None,:]).any(-1).sum())
        check(hits==d["hits"][i],"ground truth count mismatch")
        # Heads are scored separately. Every remaining winning ID must occur
        # within one of that query's own lists, not just elsewhere in its batch.
        for r,m,winners in zip(rank,active,ans):
            found = np.isin(winners,heads_by_id[r[:10]])
            needed = slot[winners]
            for head in r[m]:
                x = ordered[int(head)]
                j = np.minimum(x.searchsorted(needed),len(x)-1)
                found |= x[j]==needed
                if found.all():
                    break
            check(found.all(),"winner absent from active lists and head candidates")
        stem = f"{B}_{i}"
        with (out/(stem+".npz")).open("xb") as f:
            np.savez(f,pos=pos,ends=ends,count=count)
        with (out/(stem+".i32")).open("xb") as f:
            count.tofile(f)
        batches.append(dict(i=i,rep=rep,lo=lo,b=b,n=n,lists=len(ends),records=len(pos),distinct=distinct,
                            hits=hits,max_count=int(count.max()),one_ref_pages=int((count==1).sum()),
                            page_sha256=sha256(pg).hexdigest(),count_sha256=sha256(count).hexdigest()))
    check(np.all(seen==1),"query coverage changed")
    sums = {k:sum(batch[k] for batch in batches) for k in ("hits","b","n","records","distinct","one_ref_pages")}
    check(sums["hits"]==19470 and sums["b"]==2048,"frozen recall not reproduced")
    print("B",B,"batches",len(batches),sums,flush=True)
    return dict(group=group,window=2,recall=sums["hits"]/20480,totals=sums,batches=batches)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    check(not any(out.glob("*.i32")) and not any(out.glob("*.npz")) and not (out/"summary.json").exists(),
          "use a fresh run directory")
    archive = json.loads((WORK.parent/"run.json").read_text())
    check(archive["status"]=="completed" and archive["exit_code"]==0,"E018 work run incomplete")
    manifest = {}
    work.check_hash(WORK/"work-audit.json",manifest,archive["raw_sha256"])
    audit = json.loads((WORK/"work-audit.json").read_text())
    known = audit["inputs"]
    for p in (Path(work.__file__),work.BASE/"directory.npz",work.BASE/"staged/p35.npz",
              work.BASE/"posting_ids.i32",work.GT):
        work.check_hash(p,manifest,known)
    work.check_hash(Path(__file__).resolve(),manifest)
    directory = dict(np.load(work.BASE/"directory.npz"))
    fixed = dict(np.load(work.BASE/"staged/p35.npz"))
    gt = np.load(work.GT)[256:1280]
    ids = np.memmap(work.BASE/"posting_ids.i32","<i4","r")
    off = directory["record_offsets"]
    check(len(ids)==off[-1] and np.array_equal(np.diff(off),directory["counts"]),"corrupt directory")
    slot = work.physical_index(ids,off,audit["tuple_slot"])
    print("tuple-slot",audit["tuple_slot"],flush=True)
    ordered = {}
    for h in np.unique(fixed["selected_heads"][fixed["active"]]).astype(int):
        values = np.sort(slot[ids[off[h]:off[h+1]]])
        check(len(values)>0 and np.all(np.diff(values)>0),f"empty or duplicate ID in active list {h}")
        ordered[int(h)] = values
    # Dense physical page inverse is reused across batches, never across workers.
    local_rank = np.full(work.N//4,-1,dtype="i4")
    groups = {b:one_group(out,b,name,fixed,gt,directory["heads"],slot,ordered,local_rank,manifest,known)
              for b,name in SOURCES.items()}
    with (out/"summary.json").open("x") as f:
        json.dump(dict(inputs=manifest,numpy=np.__version__,python=sys.version,tuple_slot=audit["tuple_slot"],
                       lists_checked=len(ordered),groups=groups),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)
