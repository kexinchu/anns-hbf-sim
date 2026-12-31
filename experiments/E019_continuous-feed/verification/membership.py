"""Reconstruct individual list physical positions, tiles and dynamic membership."""
from grid_check import *
from pathlib import Path
sys.path.insert(0,str(IN.parent/"verification"))
from check_gpu import reconstruct

def read_gpu(run):
    archive=raw(run)
    z=dict(np.load(archive/"answers.npz"))
    fixed=np.load("build/tier30/spann/staged/p35.npz")["answers"]
    gt=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    cursor=0
    gpu={}
    observations=defaultdict(list)
    for r in csvrows(archive/"dispatch.csv"):
        observations[int(r["B"]),int(r["row"]),int(r["mib"])].append(r)
    for B,b,rep,lo,i,m,n,hits in z["cases"]:
        key=B,i,m
        assert key not in gpu
        gpu[key]=z["answers"][cursor:cursor+b]
        cursor+=b
        assert len(observations[key])==n and np.array_equal(gpu[key],fixed[rep*1024+lo:rep*1024+lo+b])
        assert (gpu[key][:,:,None]==gt[lo:lo+b,None,:]).any(-1).sum()==hits
        assert (np.diff(np.sort(gpu[key],axis=1),axis=1)>0).all()
    assert set(observations)==set(gpu) and cursor==len(z["answers"])
    assert int(z["peak"])<=7*GIB
    print(run,len(gpu),"cases",cursor,"ordered Top-10 outputs","peak",int(z["peak"]),flush=True)
    return observations,gpu

def inverse(permutation,n):
    assert len(permutation)==n and permutation.min()==0 and permutation.max()==n-1
    tmp=np.full(n,-1,"i4")
    tmp[permutation]=np.arange(n,dtype="i4")
    assert tmp.min()==0
    return tmp

def tiled(code,ends,nsegments):
    # Ordered input within a posting is preserved by stable per-group compaction.
    lens=np.diff(np.r_[0,ends])
    codes=code*len(ends)+np.repeat(np.arange(len(ends),dtype="i4"),lens)
    return np.bincount(codes,minlength=nsegments*len(ends)).reshape(nsegments,-1)

def compare_counts(x,segments,records):
    assert np.array_equal(x.sum(1),[int(r["records"]) for r in records])
    assert np.array_equal(((x+63)//64).sum(1),[int(r["tiles"]) for r in records])
    assert np.array_equal(segments,[int(r["pages"]) for r in records])

def verify_ownership(dynamic):
    state,scores=read_gpu("gpu-001")
    if dynamic:
        replay,checked=read_gpu("verify-001")
    members={(int(r["B"]),int(r["row"])):r for r in csvrows(raw("verify-001")/"membership.csv")}
    cut={int(z["b"]):int(z["grain_mib"]) for z in csvrows(raw("audit-001")/"grid.csv")}
    freeze=dict(np.load("build/tier30/spann/staged/p35.npz"))
    pos,off=reconstruct()
    sorted_pos={int(h):np.sort(pos[off[h]:off[h+1]]) for h in np.unique(freeze["selected_heads"][freeze["active"]])}
    del pos
    fixed_coverage=set()
    live_coverage=set()
    for B in (48,64):
        path,d,ix=inputs(B)
        page_stream=np.memmap(path/"pages.i32","i4","r")
        changed=changed_pages=changed_records=queries=physical=cross=0
        for i in ix.ravel():
            rep,lo,b=d[i,:3]
            pg=page_stream[d[i,20]:d[i,20]+d[i,13]]
            assert np.all(pg[1:]>pg[:-1])
            z=dict(np.load(raw("refs-001")/f"{B}_{i}.npz"))
            packed,ends,refs=(z[k] for k in ("pos","ends","count"))
            entry=pg[packed>>2]*4+(packed&3)
            idx=slice(rep*1024+lo,rep*1024+lo+b)
            heads=freeze["selected_heads"][idx][freeze["active"][idx]]
            original=[sorted_pos[h] for h in heads]
            assert np.array_equal(np.cumsum(list(map(len,original))),ends)
            assert np.array_equal(np.concatenate(original),entry)
            assert np.array_equal(np.bincount(packed>>2),refs)
            assert np.array_equal(np.fromfile(raw("refs-001")/f"{B}_{i}.i32","i4"),refs)
            assert refs.sum()==d[i,15] and np.unique(packed).size==d[i,21]
            n=len(pg)
            physical+=n
            first=inverse(np.fromfile(raw("order-001")/f"{B}_{i}.i32","i4"),n)
            second=inverse(np.fromfile(raw("audit-001")/f"{B}_{i}.i32","i4"),n)
            # Only the groups matter to the GPU list scan, not the ordering within them.
            m=cut[B]
            diff=first//(m*256)!=second//(m*256)
            n_diff=int(diff.sum())
            ref_diff=int(refs[diff].sum())
            should_check=bool(n_diff) or lo==0
            assert np.array_equal([int(members[B,i][j]) for j in ("rep","lo","pages","grain_mib","reassigned","records_changed","rescored")],
                                  [rep,lo,n,m,n_diff,ref_diff,should_check])
            changed+=int(n_diff>0)
            changed_pages+=n_diff
            changed_records+=ref_diff
            actual=tiled((second[packed>>2]//(m*256)),ends,(n+m*256-1)//(m*256))
            if should_check:
                live_coverage.add((B,i,m))
                if dynamic:
                    compare_counts(actual,np.minimum(m*256,n-np.arange(0,n,m*256)),replay[B,i,m])
                    assert np.array_equal(checked[B,i,m],scores[B,i,m])
                queries+=b
            else:
                assert not diff.any()
                cross+=b
            tiny=tiled(first[packed>>2]//32768,ends,(n+32767)//32768)
            for mib in (128,256,512,1024,1536,2048,4096):
                sc=np.add.reduceat(tiny,np.arange(0,len(tiny),mib//128),axis=0)
                compare_counts(sc,np.minimum(mib*256,n-np.arange(0,n,mib*256)),state[B,i,mib])
                if mib==m and not should_check:assert np.array_equal(sc,actual)
                fixed_coverage.add((B,i,mib))
        assert queries+cross==2048
        print("B",B,"physical pages",physical,"reassigned",changed_pages,"affected batches",changed,
              "affected logical records",changed_records,"rerank queries",queries,"unchanged reused",cross,flush=True)
    assert fixed_coverage==set(scores)
    assert len(live_coverage)==sum(int(x["rescored"]) for x in members.values())
    if dynamic:assert live_coverage==set(checked)
    print("PASS mass and ownership",len(live_coverage),"dynamic cases. Checked dynamic GPU archive",dynamic,flush=True)
def postcheck():
    # This fast half assumes that verify_ownership(False) certified the immutable
    # mapping, all 76 batch identities and membership.csv while the GPU ran.
    _,scores=read_gpu("gpu-001")
    replay,checked=read_gpu("verify-001")
    members={(int(r["B"]),int(r["row"]),int(r["grain_mib"])):r for r in csvrows(raw("verify-001")/"membership.csv")}
    assert len(members)==76 and set(replay)=={k for k,v in members.items() if int(v["rescored"])}
    movement={(int(r["b"]),int(r["row"])):r for r in csvrows(E/"analysis/ordering.csv")}
    assert len(movement)==len(members)
    for (B,i,m),v in members.items():
        n=int(v["pages"])
        g=m*256
        second=inverse(np.fromfile(raw("audit-001")/f"{B}_{i}.i32","i4"),n)
        refs=np.fromfile(raw("refs-001")/f"{B}_{i}.i32","i4")
        shift=second//g-np.arange(n,dtype="i4")//g
        assert np.max(np.abs(shift))<=1 and shift.sum()==0
        compare(dict(rep=int(v["rep"]),lo=int(v["lo"]),grain_pages=g,pages=n,records=refs.sum(),
                     earlier=(shift<0).sum(),later=(shift>0).sum(),crossed=(shift!=0).sum(),
                     crossed_records=refs[shift!=0].sum(),vs_isolated=int(v["reassigned"])),movement[B,i],(B,i))
        if not int(v["rescored"]):continue
        with np.load(raw("refs-001")/f"{B}_{i}.npz") as z:
            packed,ends=z["pos"],z["ends"]
        actual=tiled(second[packed>>2]//g,ends,(n+g-1)//g)
        compare_counts(actual,np.minimum(g,n-np.arange(0,n,g)),replay[B,i,m])
        assert np.array_equal(checked[B,i,m],scores[B,i,m])
    print("PASS all 76 ordering rows and",len(replay),"reruns with exact ordered answers")

if __name__=="__main__":
    if "--post" in sys.argv:postcheck()
    else:verify_ownership("--pre" not in sys.argv)
