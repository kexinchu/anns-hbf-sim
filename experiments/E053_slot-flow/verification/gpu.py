"""Independent check of the GPU command digests and control calibration."""
import hashlib
from statistics import median, mean
import numpy as np
from inputs import E, ROOT, E39, G, N, H, STORE, OLD, load, sha, source, ints, keys_and_pages
from audit import receipt

def verify_gpu(run, sizes):
    rec=receipt(run)
    assert rec["environment"]["lock"]==str(ROOT/"build/laion-ivf/scale/data/30m.gpu.lock") and not rec['environment']['processes']
    check=load(run/'raw/checks.json')
    assert check['source']==sha(E39.parents[0]/'gpu/device-001/production.npz')
    for p,h in check['hashes'].items():
        assert sha(p)==h
    assert check["device_bytes"]<7*2**30
    raw=ints(run/"raw/timings.csv")
    cuts=sorted({r['cut'] for r in raw})
    terms=['front_ns','publish_ns','drain_ns','slot_ns']
    samples={}
    for x in raw:
        cut,rep,t,b,j=(x[k] for k in ['cut','rep','trial','batch','group'])
        assert 0<x['pages']==(cut if j==0 else sizes[b]-cut)<=G
        assert (x[terms[0]]==0)==bool(j) and min(x[f] for f in terms[1:])>0
        samples[cut,rep,t,b,j]=[x[f] for f in terms]
    assert len(raw)==len(samples)==len(cuts)*2*16*2*9
    ranks=np.load(source(OLD/'host-routegemm-002/raw/ranks.npz'))
    counts=np.load(source(OLD/'design-layout-001/raw/ranges.npz'))['count'].ravel().astype(np.int64)
    for cut in cuts:
        diff,skew=[],[]
        for rep in range(2):
            commands=np.memmap(STORE/f'list_fp32/commands{rep}.bin','<u4','r').reshape(-1,4)
            digest=hashlib.sha256()
            off=0
            for b,n in enumerate(sizes):
                # Rebuild both destination spans and epochs using expected physical page IDs.
                v=commands[off:off+n].copy()
                v[:,1]=np.r_[np.arange(cut),G+np.arange(n-cut)]
                v[:,3]=2*b+1+(np.arange(n)>=cut)
                digest.update(v)
                off+=n
                rank=ranks[f'p{rep}'][b*64:b*64+64]
                idx=np.bincount(np.concatenate((rank[:,:93],rank[:,:38]+H),axis=1).ravel(),minlength=2*H)
                use=np.flatnonzero((counts>0)&(idx>0))
                length=(counts[use]+3)//4
                end=length.cumsum()
                start=end-length
                pairs=[np.dot(np.minimum(counts[use],4*(np.minimum(end,z)-start).clip(min=0)),idx[use]) for z in (cut,G)]
                skew.append((pairs[0]/pairs[1])/(cut/G)-1)
                # Compare batch totals with the baseline, keeping the same pass and trial index.
                for j in (0,1): assert (cut,rep,-1,b,j) in samples
                trials=[]
                for t in range(8):
                    trials.append(sum(sum(samples[cut,rep,t,b,j])-sum(samples[G,rep,t,b,j]) for j in (0,1)))
                diff.append(median(trials)*14.56128/67/1000)
            assert check["gpu"][f'{cut}_{rep}']==dict(sha256=digest.hexdigest(),pages=N,pairs=49491635)
        print(cut,"paired delta projected control us/whole batch (mean, min, max)",*(f"{v:.5f}" for v in (mean(diff),min(diff),max(diff))),
              "pair-share error vs page projection (mean, min, max) %",*(f"{100*v:.4f}" for v in (mean(skew),min(skew),max(skew))))
    print(f"PASS {len(raw)} GPU samples (including one warm-up per group), {len(cuts)*2*N} commands verified by digest")

if __name__=="__main__":
    assert __debug__
    verify_gpu(E/'results/gpu-cut-001',keys_and_pages())
