"""Nominal batches near the 10 ms boundary. No padding or repeated queries."""
from bench import Bench, ranks, active, cp, cuvs, np, os, gc, sys, Path, HERE, CFG, rng, json

def main(out):
    print('versions',cp.__version__,np.__version__,cuvs.__version__,cp.cuda.runtime.runtimeGetVersion(),flush=True)
    grid=json.loads((HERE.parent/'configs/border.json').read_text())
    sizes_all=grid['batch']
    parts={min(x,1024-j) for x in sizes_all for j in range(0,1024,x)}
    CFG['batch']=sorted(parts|{x//2 for x in parts})
    ref=np.load(HERE.parent/'results/gpu-001/raw/trace.npz')['data']
    first=ref[ref[:,2]==1]
    bound=first[np.lexsort((first[:,1],first[:,0])),13].reshape(2,1024)
    assert max(bound[:,j:j+x].sum(1).max() for x in sizes_all for j in range(0,1024,x))<=CFG['slot_limit']
    b=Bench()
    carry=[{},{}]
    warmed=set()
    trace=[];ans=[];heads=[];masks=[]
    with (out/'pages.i32').open('xb') as pages:
        for base in range(0,1024,64):
            sizes=list(map(int,rng.permutation(sizes_all)))
            for rep in range(2):
                b.prepare(base,rep)
                b.images.update(carry[rep])
                carry[rep]={k:v for k,v in b.images.items() if k>=base+16}
                for target in sizes[::(-1 if rep else 1)]:
                    for lo in range(0,1024,target):
                        if not base<min(1024,lo+target)<=base+64: continue
                        size=min(target,1024-lo)
                        for split in [0,1][::(-1 if (lo//target+rep)%2 else 1)]:
                            if (size,split) not in warmed:
                                b.run(lo,size,rep,split)
                                warmed.add((size,split))
                            row,p,z,g,m=b.run(lo,size,rep,split)
                            if not split:
                                canon=p
                                ix=slice(rep*1024+lo,rep*1024+lo+size)
                                ids=np.unique(np.concatenate([b.pp[b.off[k]:b.off[k+1]] for k in np.unique(ranks[ix][active[ix]])]))
                                assert np.array_equal(np.unique(ids//4),p)
                                distinct=len(ids)
                            else: alt=p
                            trace.append(row+[pages.tell()//4,0,target])
                            p.tofile(pages)
                            ans.append(z);heads.append(g);masks.append(m)
                        assert np.array_equal(np.sort(alt),canon)
                        for j in (1,2): trace[-j][21]=distinct
            print('group',base//64+1,'of 16 observations',len(trace),'peak',max(a[18] for a in trace),flush=True)
    np.savez_compressed(out/'trace.npz',data=trace,answer=np.concatenate(ans),live_heads=np.concatenate(heads),live_active=np.concatenate(masks),
        columns='rep lo b split route1 map1 sq1 route2 map2 sq2 cq score first n lists records hits diff peak epoch offset distinct nominal'.split(),
        fixed_buffers=[b.landed.nbytes,b.device.nbytes,b.written.nbytes,b.cold.nbytes])
    os.close(b.fd)
    del b
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
if __name__=='__main__': main(Path(sys.argv[1]))
