"""GPU command emitter with a fixed contiguous split, no additional kernel launches."""
import csv, json, sys, hashlib
from pathlib import Path
import numpy as np
import cupy as cp
from record import ROOT, sha
GROOT=ROOT/'experiments/E039_gpu-ftl-sg3'
sys.path.insert(0,str(GROOT/'gpu'))
from bench import Fixture, LIMIT
from device import Front, G, I, blocks, ACTIVE
from reference import directory

class CutFront(Front):
    def __init__(self,cut,external=False):
        super().__init__(cp,GROOT/'gpu/device-001/production.npz',external_slots=external)
        assert 0<cut<=G
        self.cut=cut
        self.interval=cp.RawKernel(r"""
        extern "C" __global__ void interval(const int4* src, const uint2* count,
                int part, int4* ranges, unsigned* offsets, unsigned* hdr, unsigned* err) {
            int i=blockIdx.x*blockDim.x+threadIdx.x;
            if (*err || i>=count->x || i>=8384) return;
            const int split=CUT, base=part*split;
            int4 r=src[i];
            int a=max(r.w,base), z=min(r.w+r.y,part?int(count->y):split);
            ranges[i]=a<z?make_int4(r.x+a-r.w,z-a,r.z,part*524288+a-base):make_int4(0,0,0,0);
            offsets[i]=a<z?a-base:0;
            if (!i) {
                if (count->y<=split || count->y>split+524288) atomicOr(err,1u);
                hdr[0]=part?count->y-split:split; hdr[1]=count->x;
            }
        }""".replace('CUT',str(cut)),'interval')
        self.interval.compile()
    def plan(self,b,frozen=False,staged=False):
        assert not frozen and not staged
        self.owner.fill(0)
        self.launch('mark', blocks(64*93), self.rank[b], self.owner, self.err)
        self.launch('count_heads', blocks(2*111727), self.owner, self.sizes, self.local, self.blocks)
        self.launch('sum_heads', 1, self.blocks, self.summary, self.err, threads=1024)
        self.launch('compact', blocks(2*111727), self.owner, self.start, self.sizes,
                    self.local, self.blocks, self.src, self.err)
        for j in (0,1):
            self.interval((blocks(ACTIVE),),(256,),(self.src,self.summary,I(j),self.ranges[j],
                          self.offsets[j],self.header[j],self.err))

def run(out,cuts):
    path=GROOT/'gpu/device-001/production.npz'
    source=json.loads((GROOT/'results/order-gpu-001/raw/checks.json').read_text())
    assert sha(path)==source['input_sha']
    data=np.load(path)
    stream=cp.cuda.Stream(non_blocking=True)
    rec=dict(source=source['input_sha'],gpu={},hashes={str(f):sha(f) for f in
            [GROOT/'gpu'/p for p in ['device.py','bench.py','reference.py']]},cupy=cp.__version__)
    with stream, (out/'timings.csv').open('x') as fp:
        w=csv.writer(fp)
        w.writerow('cut,rep,trial,batch,group,pages,front_ns,publish_ns,drain_ns,slot_ns'.split(','))
        objs={c:Fixture(CutFront(c)) for c in cuts}
        for rep in (0,1):
            src=Path('/data/anns-hbf-e039-order/order-gpu-001')/f'commands{rep}.bin'
            assert sha(src)==source['outputs'][str(src)]
            old=np.memmap(src,mode='r',dtype='<u4').reshape(-1,4)
            lengths={}
            graphs={}
            for c,fx in objs.items():
                offset=pairs=0; fx.reset()
                digest=hashlib.sha256()
                for k in range(16):
                    b=16*rep+k
                    desc,owner,_,p=directory(data['rank'][b],data['start'],data['sizes'])
                    n=int(desc[:,1].sum()); pairs+=p
                    lengths[k]=n
                    fx.batch(b,False,False)
                    np.testing.assert_array_equal(fx.f.owner.get(),owner)
                    np.testing.assert_array_equal(fx.f.src[:len(desc)].get(),desc)
                    for j,count in enumerate([c,n-c]):
                        a=old[offset:offset+count].copy()
                        a[:,1]=np.arange(count)+j*G
                        a[:,3]=2*k+j+1
                        cmd=fx.f.sq[j][:count].get()
                        np.testing.assert_array_equal(cmd,a)
                        assert int(fx.f.header[j].get()[0])==count
                        bell=fx.f.door[j][:(count+255)//256].get()
                        assert (bell[:,1]==2*k+j+1).all() and (fx.landed[j,:count].get()==2*k+j+1).all()
                        np.testing.assert_array_equal(bell[:,0],np.minimum(np.arange(1,len(bell)+1)*256,count))
                        digest.update(cmd.tobytes())
                        offset+=count
                    fx.check(offset)
                assert offset==len(old)==11_559_448 and pairs==49_491_635
                rec['gpu'][f'{c}_{rep}']=dict(sha256=digest.hexdigest(),pages=offset,pairs=pairs)
                print('commands',c,rep,digest.hexdigest(),flush=True)
                fx.reset();stream.synchronize()
                stream.begin_capture()
                for k in range(16):fx.batch(k+16*rep,False,False)
                graphs[c]=stream.end_capture()
            for trial in range(-1,8):
                order=cuts[(rep+trial)%len(cuts):]+cuts[:(rep+trial)%len(cuts)]
                for c in order:
                    fx=objs[c]
                    fx.reset();graphs[c].launch(stream);stream.synchronize();fx.check(offset)
                    for k,m in enumerate(fx.marks.get().astype('i8')):
                        for j,g in enumerate(m):
                            n=c if j==0 else lengths[k]-c
                            span=(n+LIMIT-1)//LIMIT
                            cq=g[4:4+2*span:2]-g[3:3+2*span:2]
                            assert (cq>0).all() and g[2]>g[1]
                            w.writerow([c,rep,trial,k,j,n,0 if j else g[1]-g[0],g[2]-g[1],cq.sum(),g[-1]-g[-2]])
    free,total=cp.cuda.runtime.memGetInfo()
    rec['device_bytes']=total-free
    assert total-free<7*2**30
    (out/'checks.json').write_text(json.dumps(rec,indent=2))
if __name__=='__main__':
    run(Path(sys.argv[1]),[int(c) for c in sys.argv[2:]])
