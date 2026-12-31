"""Build immutable HBF images; queries 1024..2047 only train co-access/frequency."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench

PAGE = 4096
SHIFT = 27
FORMATS = ("fp32", "fp16", "u8", "mixed")


def tree_order(coords, method):
    # Equal-sized leaves. Only the base vectors decide splits and their orientation.
    def split(ids):
        if len(ids) <= 8:
            return ids
        x = coords[ids]
        axis = np.argmax(x.var(axis=0))
        key = x[:, axis]
        if method in ("pca", "two_means"):
            centered = x - x.mean(0)
            cov = centered.T @ centered
            direction = np.linalg.eigh(cov)[1][:, -1]
            key = centered @ direction
            if method == "two_means":
                for _ in range(3):
                    side = key <= np.median(key)
                    if side.all() or not side.any():
                        break
                    key = x @ (x[~side].mean(0) - x[side].mean(0))
        order = ids[np.lexsort((ids,key))]
        mid = len(order)//2
        return np.concatenate((split(order[:mid]),split(order[mid:])))
    return split(np.arange(len(coords), dtype=np.int32))


def coaccess_order(seed, training, width=32):
    # Greedily place frequently co-requested records, filling gaps from the base-only order.
    lists = [[] for _ in range(len(seed))]
    for q, ids in enumerate(training):
        for v in ids:
            lists[v].append(q)
    rank = np.empty_like(seed)
    rank[seed] = np.arange(len(seed))
    free = np.ones(len(seed), bool)
    out = []
    for v in seed:
        if not free[v]:
            continue
        page = [v]
        free[v] = False
        neighbors = training[lists[v]].ravel()
        if len(neighbors):
            ns, count = np.unique(neighbors[free[neighbors]], return_counts=True)
            priority = np.lexsort((rank[ns],np.abs(rank[ns]-rank[v]),-count))
            for u in ns[priority[:width-1]]:
                page.append(u)
                free[u] = False
        out.extend(page)
    return np.asarray(out, dtype=np.int32)


def morton(coords):
    quant = np.clip(coords*15/np.maximum(coords.max(0),1),0,15).astype(np.uint64)
    code = np.zeros(len(coords),np.uint64)
    for bit in range(4):
        for dim in range(16):
            code |= ((quant[:,dim] >> bit) & 1) << (bit*16+dim)
    return np.argsort(code, kind="stable").astype(np.int32)


def records(base, fmt):
    if fmt != "mixed":
        dtype = {"fp32":"<f4","fp16":"<f2","u8":"u1"}[fmt]
        raw = base.astype(dtype).view(np.uint8).reshape(len(base),-1)
        return [memoryview(r) for r in raw], np.full(len(raw),FORMATS.index(fmt),np.int32)
    data, kinds = [], []
    for v in base:
        kind, raw = 2, v.tobytes()
        if v.max()<128:
            bits = (v[:,None] >> np.arange(7,dtype=np.uint8)) & 1
            raw, kind = np.packbits(bits.ravel(),bitorder="little").tobytes(), 3
        nz = v != 0
        sparse = np.packbits(nz,bitorder="little").tobytes()+v[nz].tobytes()
        if len(sparse)<len(raw):
            raw,kind=sparse,4
        data.append(raw + bytes((-len(raw))%4))
        kinds.append(kind)
    return data,np.asarray(kinds,np.int32)


def pack(order, sizes, kinds):
    pos = 0
    mapping = np.empty(len(order),np.int32)
    for v in order:
        size = int(sizes[v])
        if pos%PAGE+size>PAGE:
            pos += PAGE-pos%PAGE
        mapping[v] = (int(kinds[v])<<SHIFT) | pos
        pos += size
    return mapping, (pos+PAGE-1)//PAGE


def page_ids(mapping):
    return (mapping & ((1<<SHIFT)-1))//PAGE


def stripe(mapping, training, pages):
    # Balance training demand among the 32 physical banks, exactly one copy/page.
    ids = page_ids(mapping)[training]
    freq = np.bincount(ids.ravel(), minlength=pages)
    bins = [[] for _ in range(32)]
    loads = np.zeros(32)
    for p in np.argsort(-freq,kind="stable"):
        bank = int(np.argmin(loads))
        bins[bank].append(p)
        loads[bank] += max(1,freq[p])
        if bank+32*len(bins[bank])>=pages:
            loads[bank] = np.inf
    perm = np.empty(pages,np.int32)
    for b, bucket in enumerate(bins):
        perm[bucket] = b + 32*np.arange(len(bucket))
    return (mapping & ~(((1<<SHIFT)-1) ^ 4095)) | (perm[page_ids(mapping)]<<12)


def screen(work, base, train, tune):
    proj=base.reshape(-1,16,8).sum(2).astype(np.float32)
    freq=np.bincount(train.ravel(),minlength=len(base))
    orders={"identity":np.arange(len(base),dtype=np.int32),"hot":np.argsort(-freq,kind="stable"),
            "morton":morton(proj)}
    for name in ("kd","pca","two_means"):
        orders[name] = tree_order(proj,name)
    orders["coaccess"]=coaccess_order(orders["two_means"],train)
    # Rank a small prefix by offline popularity, then cluster the remainder.
    hot = np.argsort(-freq,kind="stable")[:1024]
    hot_set = np.zeros(len(base),bool)
    hot_set[hot] = True
    orders["hot_tree"]=np.r_[hot,orders["two_means"][~hot_set[orders["two_means"]]]]
    candidates=[]
    for fmt in FORMATS:
        rec,kinds=records(base,fmt)
        sizes = np.array([len(r) for r in rec])
        for name,order in orders.items():
            mapping,pages=pack(order,sizes,kinds)
            for distribute in (False,True):
                mp=stripe(mapping,train,pages) if distribute else mapping
                key=f"{fmt}-{name}"+("-stripe" if distribute else "")
                if not np.array_equal(np.sort(np.unique(page_ids(mp))),np.arange(pages)):
                    raise ValueError("invalid page permutation")
                np.save(work/(key+".npy"),mp)
                batches=page_ids(mp)[tune].reshape(-1,2048)
                counts=[np.unique(ids) for ids in batches]
                candidates.append(dict(key=key,pages=pages,mean_fills=float(np.mean([len(x) for x in counts])),
                    mean_max_bank=float(np.mean([np.bincount(x%32,minlength=32).max() for x in counts])),
                    mean_max_owner=float(np.mean([np.bincount(x%64,minlength=64).max() for x in counts]))))
    return candidates


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--queries",type=Path,required=True)
    a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True)
    x=bench.read_u8bin(a.base,65536)
    q=bench.read_u8bin(a.queries,2048)
    print("Generating fixed candidate splits",flush=True)
    ids=bench.candidates(x,q,64)
    archive=json.loads((Path(__file__).resolve().parents[1]/"bigann-4060.json").read_text())
    for array,key in ((x,"base_u8_prefix_sha256"), (q[:256],"queries_u8_sha256"),
                      (ids[:256],"all_candidates_sha256")):
        if bench.digest(array)!=archive[key]:
            raise ValueError(f"original BIGANN input changed: {key}")
    np.savez(a.work/"inputs.npz",base=x,queries=q,ids=ids)
    result=screen(a.work,x,ids[1024:2048],ids[256:384])
    (a.work/"layouts.json").write_text(json.dumps(result,indent=2)+"\n")
    for fmt in FORMATS:
        rows=[r for r in result if r["key"].startswith(fmt+"-")]
        print(fmt,min(rows,key=lambda r:(r["mean_fills"],r["mean_max_bank"])),flush=True)


if __name__=="__main__":
    main()
