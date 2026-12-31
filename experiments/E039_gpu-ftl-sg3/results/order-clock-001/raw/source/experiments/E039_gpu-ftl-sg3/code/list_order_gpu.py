"""Paired E039 GPU controls. The ordinary arm omits tile construction and sorting."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from record import E, ROOT, sha
sys.path.insert(0, str(E / 'gpu'))
from bench import Fixture
from device import Front, G, H, ACTIVE, I, blocks
from reference import directory, expand


class ListOrder(Front):
    """Each active list has a fixed index. Only the slot boundary can split a list."""
    def __init__(self, cp, path):
        super().__init__(cp, path)
        self.interval = cp.RawKernel(r'''
        extern "C" __global__ void interval(const int4* src, const uint2* count,
                int part, int4* ranges, unsigned* offsets, uint2* hdr, unsigned* err) {
            int i=blockIdx.x*blockDim.x+threadIdx.x;
            if (*err || i>=count->x || i>=8384) return;
            const int base=part*524288;
            int4 r=src[i];
            int a=max(r.w,base), z=min(r.w+r.y,base+524288);
            // expand_sq does no stores for the empty intersection.
            ranges[i]=a<z?make_int4(r.x+a-r.w,z-a,r.z,a):make_int4(0,0,0,0);
            offsets[i]=a<z?a-base:0;
            if (!i) *hdr=make_uint2(min(524288u,count->y-base),count->x);
        }''', 'interval')
        self.interval.compile()

    def plan(self, b, frozen=False, staged=False):
        assert not frozen and not staged and self.ties is None
        self.owner.fill(0)
        self.launch('mark', blocks(64*93), self.rank[b], self.owner, self.err)
        self.launch('count_heads', blocks(2*H), self.owner, self.sizes, self.local, self.blocks)
        self.launch('sum_heads', 1, self.blocks, self.summary, self.err, threads=1024)
        self.launch('compact', blocks(2*H), self.owner, self.start, self.sizes,
                    self.local, self.blocks, self.src, self.err)
        for j in range(2):
            self.interval((blocks(ACTIVE),), (256,), (self.src, self.summary, I(j),
                          self.ranges[j], self.offsets[j], self.header[j], self.err))


def run(out):
    import cupy as cp
    assert __debug__
    source = E/'gpu/device-001/production.npz'
    ref = E/'gpu/stable-001'
    meta = json.loads((ref/'summary.json').read_text())
    assert meta['status'] == 'completed' and meta['inputs_sha'] == sha(source)
    assert all(sha(ROOT / k) == v for k,v in meta['code'].items() if '/' in k)
    with np.load(source) as data:
        assert set(data.files) == {'rank','start','sizes'}
        rank, start, sizes = (data[k] for k in ('rank','start','sizes'))
    big = Path('/data/anns-hbf-e039-order') / out.parent.name
    big.mkdir(parents=True, exist_ok=False)
    log = dict(cupy=cp.__version__, cuda=cp.cuda.runtime.runtimeGetVersion(), numpy=np.__version__,
               input_sha=sha(source), stable_sha=sha(ref/'summary.json'), outputs={}, checks=[])
    stream = cp.cuda.Stream(non_blocking=True)
    with stream, (out/'timings.csv').open('x') as table:
        write = csv.writer(table)
        write.writerow('rep trial position mode batch group front_ns publish_ns'.split())
        fixtures = {'list': Fixture(ListOrder(cp,source)), 'tile': Fixture(Front(cp,source))}
        for rep in (0,1):
            name = f'commands{rep}.bin'
            assert sha(ref/name) == meta['outputs'][name]
            archived = np.memmap(ref/name, mode='r', dtype='<u4').reshape(-1,4)
            for fx in fixtures.values():
                fx.reset()
            count = pairs = spans = 0
            with (big/name).open('xb') as fp:
                for k in range(16):
                    b = rep*16+k
                    src, owner, _, n_pairs = directory(rank[b],start,sizes)
                    pairs += n_pairs
                    for fx in fixtures.values():
                        fx.batch(b, False, False)
                        np.testing.assert_array_equal(fx.f.owner.get(), owner)
                        np.testing.assert_array_equal(fx.f.src[:len(src)].get(), src)
                    for j in range(2):
                        epoch = 2*k+j+1
                        n = min(G, int(src[:,1].sum())-j*G)
                        expected = expand(src,epoch)[j*G:j*G+n]
                        actual = archived[count:count+n]
                        # Check the entire command including address, destination, width and epoch.
                        np.testing.assert_array_equal(actual[np.argsort(actual[:,1])], expected)
                        for mode,fx in fixtures.items():
                            f = fx.f
                            assert int(f.header[j].get()[0]) == n
                            cmd = f.sq[j][:n].get()
                            np.testing.assert_array_equal(cmd, expected if mode=='list' else actual)
                            door = f.door[j][:(n+255)//256].get()
                            np.testing.assert_array_equal(door[:,0],np.minimum(np.arange(1,len(door)+1)*256,n))
                            assert (door[:,1]==epoch).all() and (fx.landed[j,:n].get()==epoch).all()
                            if mode=='list':
                                spans += int(np.count_nonzero(f.ranges[j][:len(src),1].get()))
                                cmd.tofile(fp)
                        count += n
                    for fx in fixtures.values():
                        fx.check(count)
            assert count == len(archived) == 11559448 and pairs == 49491635
            log['outputs'][str(big/name)] = sha(big/name)
            log['checks'].append(dict(rep=rep, pages=count, pairs=pairs, nonempty_lists_per_slot_sum=spans))
            graphs = {}
            for mode,fx in fixtures.items():
                fx.reset()
                stream.synchronize()
                stream.begin_capture()
                for k in range(16):
                    fx.batch(rep*16+k,False,False)
                graphs[mode] = stream.end_capture()
            for trial in range(-1,6):
                for pos, mode in enumerate(('list','tile') if (trial+rep)%2==0 else ('tile','list')):
                    fx = fixtures[mode]
                    fx.reset()
                    graphs[mode].launch(stream)
                    stream.synchronize()
                    fx.check(count)
                    for k,m in enumerate(fx.marks.get().astype('i8')):
                        for j,g in enumerate(m):
                            front = int(g[1]-g[0]) if not j else 0
                            publish = int(g[2]-g[1])
                            assert (front>0 or j) and publish>0
                            write.writerow([rep,trial,pos,mode,k,j,front,publish])
            table.flush()
        assert len(set(log['outputs'].values())) == 1
        free,total = cp.cuda.runtime.memGetInfo()
        log['device_bytes_after_timing'] = total-free
        assert total-free < 7*2**30
    (out/'checks.json').write_text(json.dumps(log,indent=2)+'\n')
    print(log)

if __name__ == '__main__':
    run(Path(sys.argv[1]))
