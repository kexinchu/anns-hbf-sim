"""CPU reconstruction through the per-batch dense page table and per-list bins."""
from t045_common import *
import sys
sys.path.insert(0,str(OLD.parent/"verification"))
from check_gpu import reconstruct  # T036 verifier's independent forward owner encoder

def winners(trace,off,post):
    selected=trace["selected_heads"]
    active=trace["active"]
    rank=trace["answers"]
    head=np.load(SP/"heads.npy")
    truth=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    assert (rank[:,:,None]==np.tile(truth,(2,1))[:,None,:]).any(2).sum()==19470
    assert (np.diff(np.sort(rank,axis=1))>0).all()
    count=np.zeros(rank.shape,np.int32)
    u=duplicates=0
    for n,(a,m,top) in enumerate(zip(selected,active,rank)):
        hits=np.concatenate([post[off[h]:off[h+1]] for h in a[m]])
        order=np.sort(hits)
        count[n]=np.searchsorted(order,top,side="right")-np.searchsorted(order,top)
        assert np.all((count[n]>0)^np.isin(top,head[a[:10]]))
        extra=np.count_nonzero(order[1:]==order[:-1])
        u+=bool(extra)
        duplicates+=extra
    assert np.array_equal(count[0],[3,2,2,3,2,3,2,1,3,0])
    print("winner multiplicities",np.bincount(count.ravel()),"queries with duplicates",u,
          "duplicate logical records",duplicates,flush=True)
    return u,duplicates

def test():
    provenance(["work-001","slabs-001","whole-001","gpu-smoke","gpu-001"])
    costs=gpu_cost()
    z=np.load(raw("gpu-001")/"answers.npz")
    answers=z["answers"]
    cases=z["cases"]
    assert len(costs)==len(cases) and int(z["peak"])<=7*GIB
    freeze=dict(np.load(SP/"staged/p35.npz"))
    pos,off=reconstruct()
    occ=winners(freeze,off,np.memmap(SP/"posting_ids.i32","i4",mode="r"))
    gt=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    stats=json.loads((raw("work-001")/"work-audit.json").read_text())["groups"]
    cursor=0
    coverage=defaultdict(list)
    for rep,start,b,k,mib,n,hits in cases:
        a=answers[cursor:cursor+k]
        cursor+=k
        assert k==min(b,1024-start)
        assert np.array_equal(a,freeze["answers"][rep*1024+start:rep*1024+start+k])
        assert (a[:,:,None]==gt[start:start+k,None,:]).any(2).sum()==hits
        coverage[b,mib].append((rep,start,k,hits))
        cost=costs[rep,start,b,mib]
        assert len(cost)==n and [x["j"] for x in cost]==list(range(n))
        assert all(x["hits"]==hits and x["b"]==k for x in cost)
    assert cursor==len(answers)
    for b in (48,64):
        for m in MIB:
            obs=sorted(coverage[b,m])
            assert [(r,k) for r,k,_,_ in obs]==[(r,k) for r in range(2) for k in range(0,1024,b)]
            assert sum(x[3] for x in obs)==19470
    print("GPU ordered",cursor,"cases",len(cases),"peak GiB",int(z["peak"])/GIB,flush=True)
    dense=np.empty(7500000,"i4")
    seen=set()
    peak_tiles=0
    for g,src in RUNS.items():
        d,ix,base=group_data(g)
        claims=work(g)
        allpages=np.memmap(OLD/src/"raw/pages.i32","i4",mode="r")
        for b,select in ix.items():
            counted=0
            for i in select.ravel():
                rep,lo,nq=d[i,:3]
                q=slice(1024*rep+lo,1024*rep+lo+nq)
                offset,n=d[i,20],d[i,13]
                pg=allpages[offset:offset+n]
                assert np.all(np.diff(pg)>0)
                dense[pg]=np.arange(n,dtype="i4")
                act=freeze["active"][q]
                h=freeze["selected_heads"][q][act]
                assert len(h)==d[i,14]
                starts=np.r_[0,act.sum(1).cumsum()[:-1]]
                nlist=off[h+1]-off[h]
                indices=np.concatenate([pos[off[j]:off[j+1]] for j in h])
                # Each record is charged separately. A single 128 MiB pass
                # over list keys suffices for all aligned larger partitions.
                compressed=dense[indices>>2]
                assert np.array_equal(pg[compressed],indices>>2)
                assert len(indices)==d[i,15]
                assert np.unique(indices).size==d[i,21]
                assert len(np.unique(compressed))==n
                code=(compressed>>15)*len(h)+np.repeat(np.arange(len(h),dtype="i4"),nlist)
                matrix=np.bincount(code,minlength=((n+32767)//32768)*len(h)).reshape(-1,len(h))
                assert np.array_equal(matrix.sum(0),nlist)
                for m in MIB:
                    lists=np.add.reduceat(matrix,np.arange(0,len(matrix),m//128),axis=0)
                    byquery=np.add.reduceat(lists,starts,axis=1)
                    tiles=((lists+63)//64).sum(1)
                    peak_tiles=max(peak_tiles,int(tiles.max()))
                    assert len(tiles)<=32 and 0<tiles.min() and tiles.max()<=100000
                    if m!=4096:
                        assert np.array_equal(claims.pop((i,m)),byquery),(g,b,i,m)
                        counted+=len(tiles)
                    key=(rep,lo,b,m)
                    if key in costs:
                        seen.add(key)
                        bill=costs[key]
                        assert np.array_equal([x["tiles"] for x in bill],tiles)
                        assert np.array_equal([x["records"] for x in bill],lists.sum(1))
                        assert np.array_equal([x["chunk_pages"] for x in bill],np.minimum(m*256,n-np.arange(0,n,m*256)))
                        assert all(x["lists"]==len(h) and x["pages"]==n for x in bill)
            audit=stats[g][str(b)]["by_mib"]
            assert all((x["queries_with_duplicates"],x["duplicate_records"])==occ for x in audit.values())
            assert counted==sum(x["segments"] for x in audit.values())
            print(g,b,len(select.ravel()),"batches",counted,"segments",int(d[select,15].sum()),"logical records",flush=True)
        assert not claims
    assert seen==set(costs)
    # em, en, totals, tmp, lists, state, flag plus input int4 descriptors,
    # query offsets, seed and the host-return tile count if mirrored.
    work_bytes=32*64*35*20+32*4+100000*80+64*35*80+2*64*80+4+64*35*16+64*4+64*80+32*4
    assert work_bytes<12*2**20
    print("PASS GPU cases",len(costs),"peak tiles",peak_tiles,"scratch B",work_bytes,flush=True)

if __name__=="__main__":test()
