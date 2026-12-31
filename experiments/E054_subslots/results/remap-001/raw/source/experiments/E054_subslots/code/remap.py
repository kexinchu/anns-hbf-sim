import sys, hashlib
import numpy as np
import cupy as cp
from common import *
def main(out):
    U=np.uint32
    stream=cp.cuda.Stream.null
    kernel=cp.RawKernel((E/'code/remap.cu').read_text(),'probe',options=('-std=c++17',))
    kernel.compile()
    costs=[];timeline=[]
    signed=json.loads(pinned(E/'results/gpu-001','checks.json').read_text())['sq']
    for name in ('k8l2','k4l3'):
        d=E/'results/lead-001'
        cfg=json.loads(pinned(d,name+'/config.json').read_text())
        k=cfg['slots'];limit=cfg['lead'];grain=TOTAL//k;size=grain*limit
        pool=cp.zeros(size*1024,'u4');err=cp.zeros(1,'u4')
        for r in (0,1):
            oldfile=BIG/'gpu-001'/f'k{k}'/f'commands{r}.bin'
            assert sha(oldfile)==signed[str(oldfile)]
            original=np.memmap(oldfile,mode='r',dtype='<u4').reshape(-1,4)
            sq=cp.asarray(original)
            groups=[{x:int(y) for x,y in a.items()} for a in rows(pinned(d,f'{name}/r{r}/groups.csv'))]
            events=sorted([(g['first'],0,g['epoch']) for g in groups]+[(g['end'],-1,g['epoch']) for g in groups])
            live=set();peak=0
            for tick,op,e in events:
                g=groups[e-1];a=g['offset'];n=g['pages'];src=g['dest'];dst=(e-1)%limit*grain
                assert g['epoch']==e and src==(e-1)%k*grain and n<=grain and dst+n<=size
                if op:live.remove(dst)
                else:
                    assert dst not in live
                    live.add(dst);peak=max(peak,len(live))
                kernel(((n+255)//256,),(256,),(sq[a:],pool,U(n),U(a),U(e),U(src),U(dst),U(size),U(-op),err))
                timeline.append(dict(case=name,rep=r,tick=tick,epoch=e,release=-op,src=src,dest=dst,pages=n,occupied=len(live)))
            stream.synchronize()
            assert not live and peak==limit and int(err.get()[0])==0 and not int(cp.count_nonzero(pool[::1024]))
            copy=sq.get()
            for g in groups:
                a=g['offset'];z=a+g['pages']
                dst=(g['epoch']-1)%limit*grain
                assert np.array_equal(copy[a:z,1],np.arange(g['pages'],dtype='u4')+dst)
            for j in (0,2,3):assert np.array_equal(copy[:,j],original[:,j])
            free,total=cp.cuda.runtime.memGetInfo()
            assert total-free<7*2**30
            costs.append(dict(case=name,rep=r,pages=N,pool_bytes=pool.nbytes,peak_slots=peak,
                              allocated_bytes=total-free,input_sha=sha(oldfile),mapped_sha=hashlib.sha256(copy).hexdigest()))
            print(costs[-1],flush=True)
            del sq,copy
        del pool
        cp.get_default_memory_pool().free_all_blocks()
    save(out/'checks.csv',costs);save(out/'events.csv',timeline)
if __name__=='__main__':main(Path(sys.argv[1]))
