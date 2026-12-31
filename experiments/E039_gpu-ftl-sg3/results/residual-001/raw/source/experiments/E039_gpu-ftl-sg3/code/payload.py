"""CUDA Graph for end-to-end functional closure, with real 4 KiB returns."""
import hashlib, json
from pathlib import Path
import numpy as np
import cupy as cp
from record import E,ROOT,sha
from score import data,F,G

class Payload:
    def __init__(self,rep,ctrl,starts,sq,f,mod,out):
        self.rep,self.ctrl,self.starts,self.sq,self.f=rep,ctrl,starts,sq,f
        self.wait=mod.get_function('wait_data')
        self.done=mod.get_function('result_done')
        score=cp.RawModule(code=(E/'code/score.cu').read_text(),options=('-std=c++17',))
        self.flags,self.metadata,self.linear=[score.get_function(k) for k in ('flags','metadata','linear_guard')]
        for k in (self.wait,self.done,self.flags,self.metadata,self.linear):k.compile()
        files=[data(x) for x in ('design-layout-001/raw/rows.i32','design-layout-001/raw/ranges.npz',
                                  'host-routegemm-002/raw/ranks.npz','host-rangescore-001/raw/answers.npz')]
        files.extend([ROOT/'build/laion-ivf/graph-v1/query.npy',ROOT/'build/laion-ivf/scale/data/30m.gt.npy',
                      Path('/data/anns-hbf-e036/image-001/complete.json')])
        self.img=json.loads(files[-1].read_text())
        assert self.img['rows_sha256']==sha(files[0]) and self.img['ranges_sha256']==sha(files[1])
        assert Path(self.img['path']).stat().st_size==self.img['bytes']
        (out/'media.json').write_text(json.dumps(dict(image=self.img,inputs={str(p):sha(p) for p in files}),indent=2))
        self.rows=cp.asarray(np.fromfile(files[0],'<i4'))
        idx=np.full(9375000,-1,'i4')
        with np.load(files[1]) as z:
            for h,(st,n) in enumerate(zip(z['start_slot'].ravel(),z['count'].ravel())):
                idx[st//4:st//4+(n+3)//4]=h
        self.heads=cp.asarray(idx)
        with np.load(files[2]) as z:self.answers=cp.asarray(z[f'p{rep}_seed'].reshape(16,64,10))
        with np.load(files[3]) as z:self.reference=np.array([z[f'plain{16*rep+b:02}'] for b in range(16)])
        self.query=cp.asarray(np.load(files[4])[:1024].reshape(16,64,512))
        self.truth=np.load(files[5])[256:1280]
        self.half=self.query.astype('f2')
        self.mask=cp.zeros(223454,'u8')
        self.ids=cp.empty(4*G,'u4')
        self.own=cp.zeros(4*G,'u8')
        self.mark=cp.zeros(4,'u8')
        self.slots=cp.empty((2,4*G,512),'f2')
        self.reserve=cp.empty(1800*2**20,'u1')
        self.reserve.fill(0)
        self.peak=0
        self.measure()

    def measure(self):
        free,total=cp.cuda.runtime.memGetInfo()
        self.peak=max(self.peak,total-free)
        assert self.peak<=7*2**30

    def score(self,i):
        # This graph owns only the preceding batch's scoring mask. The next
        # directory lookup cannot invalidate it even if its slot is released.
        k,j=divmod(i,2)
        epoch=np.uint32(i+1)
        self.wait((1,),(1,),(self.ctrl,epoch,self.f.err))
        if not j:
            self.mask.fill(0)
            self.flags((64,),(128,),(self.f.rank[16*self.rep+k],self.mask))
        self.own.fill(0)
        self.metadata((G//256,),(256,),(self.sq[j],self.heads,self.rows,self.mask,self.starts,epoch,
                                       self.ids,self.own,self.f.err))
        self.linear((4*G//8,),(256,),(self.own,self.ids,self.slots[j],self.query[k],self.half[k],
                                      np.int32(0),np.int32(4*G),self.answers[k],self.mark))
        self.done((1,),(1,),(self.ctrl,epoch,self.f.err))

    def check(self,out):
        self.measure()
        keys=self.answers.get()
        np.save(out/'keys.npy',keys)
        np.testing.assert_array_equal(keys,self.reference)
        hits=int((keys.reshape(-1,10).astype('u4')[:,:,None]==self.truth[:,None,:]).any(2).sum())
        assert hits==9742
        return dict(hits=hits,ordered_keys=keys.size,ordered_sha256=hashlib.sha256(keys).hexdigest(),
                    slots_bytes=self.slots.nbytes,reserved_bytes=self.reserve.nbytes,peak_bytes=self.peak,
                    payload_bytes=11559448*4096,host_ring_bytes=20000*4096)
