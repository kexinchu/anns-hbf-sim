"""Measure the E021 page-to-SQ interval on its frozen two-pass SPANN 30M workload."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import cupy as cp
import numpy as np

from submit import EXPERIMENTS, FusedSubmit, N_META, SOURCE_PATHS, module

ROOT = EXPERIMENTS.parent
sys.path.insert(0, str(EXPERIMENTS/'E016_batch-flow/code'))
from bench import BASE, active, physical_index, ranks

CONFIG = json.loads((EXPERIMENTS/'E030_spann-fused-submit/configs/paired.json').read_text())
CAP = 1 << 20
N_PAGES = 7_500_000
ORACLES = EXPERIMENTS/'E025_shared-page/results/gpu-001/raw'
CHECK = EXPERIMENTS/'E020_return-path/results/owners-001/raw/summary.json'
RAW = ROOT/'build/laion-ivf/scale/data/30m.f16'
MASKS = np.arange(16)
WIDTH = np.array([0] + [z.bit_length()-(z & -z).bit_length()+1 for z in range(1,16)], 'i4')
FIRST = np.array([0] + [(z & -z).bit_length()-1 for z in range(1,16)], 'i4')


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()


class Original:
    def __init__(self, kernels):
        self.bits = cp.empty(234375, 'u4')
        self.local = cp.empty(234375, 'i4')
        self.sums = cp.empty(917, 'i4')
        self.size = self.sums[916:]
        self.device_bytes = self.bits.nbytes + self.local.nbytes + self.sums.nbytes
        for name in ('mark_pages','count_words','scan_blocks','emit_pages','mask_rows',
                     'submit_range','publish'):
            setattr(self, name, kernels.get_function(name))

    def enqueue(self, meta, pos, pages, slot, side, sq, bell, epoch, span=True):
        self.bits.fill(0)
        self.mark_pages((N_META,), (256,), (meta,pos,self.bits))
        self.count_words((916,), (256,), (self.bits,self.local,self.sums))
        self.scan_blocks((1,), (1024,), (self.sums,))
        self.emit_pages((916,), (256,), (self.bits,self.local,self.sums,pages,slot))
        if span:
            side.fill(0)
            self.mask_rows((N_META,), (256,), (meta,pos,slot,side))
        self.submit_range((CAP//256,), (256,), (pages,self.size,side,sq,epoch,np.int32(span)))
        self.publish((1,), (1,), (self.size,bell,epoch))


class Paired:
    def __init__(self, positions, offsets, indexed):
        mod = module()
        self.original = Original(mod)
        self.fused = FusedSubmit(mod)
        self.receive = mod.get_function('check_landing')
        self.index = None
        if indexed:
            from word_index import build
            self.index = build(positions, offsets)
        self.pos = cp.asarray(positions)
        self.meta = cp.zeros((N_META,4),'i4')
        self.pages = cp.empty(CAP,'i4')
        self.slot = cp.empty(N_PAGES,'i4')
        self.masks = cp.empty(CAP,'u4')
        self.sq = cp.empty((CAP,4),'i4')
        self.bell = cp.zeros(4,'i4')
        self.epoch = cp.ones(1,'i4')
        self.outputs = (self.pages,self.slot,self.masks,self.sq,self.bell,self.epoch)
        self.cold = cp.empty(64<<20,'u1')
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.events = (cp.cuda.Event(), cp.cuda.Event())
        self.graphs = {}

    def enqueue(self, mode):
        family, path = mode.split('_')
        span = path == 'span'
        if family == 'indexed':
            self.fused.bits.fill(0)
            self.index.mark(self.meta,self.fused.bits)
            self.fused.finish(*self.outputs,span=span)
        else:
            planner = self.original if family == 'old' else self.fused
            planner.enqueue(self.meta,self.pos,*self.outputs,span=span)

    def capture(self, modes):
        # Compile/initialize all kernels and CuPy fill implementations outside capture.
        cp.cuda.Stream.null.synchronize()
        with self.stream:
            for mode in modes:
                self.enqueue(mode)
            self.stream.synchronize()
            for mode in modes:
                self.stream.begin_capture()
                self.enqueue(mode)
                self.graphs[mode] = self.stream.end_capture()

    def time(self, mode, cold):
        before, after = self.events
        with self.stream:
            if cold:
                self.cold.fill(37)
            self.stream.synchronize()
            start = perf_counter_ns()
            before.record()
            self.graphs[mode].launch(stream=self.stream)
            after.record()
            after.synchronize()
            wall = (perf_counter_ns()-start)/1000
            gpu = cp.cuda.get_elapsed_time(before,after)*1000
        return gpu, wall

    def audit(self, mode, pages, masks, sampled, payload, epoch):
        n = len(pages)
        span = mode.endswith('_span')
        marker = -1640531527
        for buf in (self.slot,self.sq,self.pages,self.bell):
            buf.fill(marker)
        self.masks.fill(0)
        self.epoch.fill(epoch)
        cp.cuda.Stream.null.synchronize()
        self.graphs[mode].launch(stream=self.stream)
        self.stream.synchronize()
        bell = self.bell.get()
        np.testing.assert_array_equal(bell,[epoch,n,n,0])
        got_pages = self.pages[:n].get()
        mask = self.masks[:n].get().astype('u1') if span else np.full(n,15,'u1')
        if span:
            np.testing.assert_array_equal(self.masks[:n].get(),masks)
        np.testing.assert_array_equal(got_pages,pages)
        seq = np.arange(n,dtype='i4')
        slots = self.slot.get()
        valid = slots[pages]
        np.testing.assert_array_equal(valid,seq)
        if np.count_nonzero(slots != marker) != n:
            raise ValueError("unrequested page slot was modified")
        sq = self.sq[:n].get()
        address = ((pages<<5) | (FIRST[mask]<<3) | WIDTH[mask]) if span else pages
        np.testing.assert_array_equal(sq[:,0],address)
        np.testing.assert_array_equal(sq[:,1],seq)
        np.testing.assert_array_equal(sq[:,2],1)
        np.testing.assert_array_equal(sq[:,3],epoch)
        source = cp.asarray(payload)
        dest = cp.full_like(source,0xA7)
        self.receive((len(sampled),),(128,),(
            self.sq,self.bell,cp.asarray(sampled),cp.asarray(pages[sampled]),
            source,dest,np.int32(len(sampled)),np.int32(span)))
        data = dest.get().reshape(-1,4,1024)
        region = np.arange(4) >= FIRST[mask[sampled],None]
        region &= np.arange(4) < (FIRST[mask[sampled]] + WIDTH[mask[sampled]])[:,None]
        ref = payload.reshape(data.shape)
        np.testing.assert_array_equal(data[region],ref[region])
        np.testing.assert_array_equal(data[~region],0xA7)
        return dict(page_sha=digest(got_pages),mask_sha=digest(mask),slot_sha=digest(valid),
                    slot_full_sha=digest(slots),slot_sentinel=marker,sq_sha=digest(sq),
                    bell_sha=digest(bell),landed_sha=digest(data),sample_slots_sha=digest(sampled),
                    sample_payload_sha=digest(payload),sample_pages=len(sampled),
                    sample_return_bytes=int(region.sum())*1024)


def benchmark(args):
    refs = json.loads(CHECK.read_text())['batches']
    assert len(refs)==32 and all((r['rep'],r['lo'])==divmod(j*64,1024) for j,r in enumerate(refs))
    cuts = np.cumsum([0]+[r['n'] for r in refs])
    assert max(r['n'] for r in refs) <= CAP
    oracle_pages = np.memmap(ORACLES/'old.pages.i32','<i4','r')
    oracle_masks = np.memmap(ORACLES/'masks.u8','u1','r',shape=(6,int(cuts[-1])))
    assert len(oracle_pages)==cuts[-1]
    source = np.memmap(RAW,'<f2','r',shape=(N_PAGES*4,512))
    with np.load(BASE/'directory.npz') as f:
        off = f['record_offsets'].astype('i4')
        counts = f['counts']
    np.testing.assert_array_equal(counts,np.diff(off))
    positions, inverse = physical_index(off)
    if args.layout == 'sorted':
        for a,z in zip(off,off[1:]):
            positions[a:z].sort()
    pos_hash = digest(positions)
    paired = Paired(positions,off,args.indexed)
    del positions
    families = ['old','fused'] + (['indexed'] if args.indexed else [])
    paths = ['span','full'] if args.full else ['span']
    modes = [f+'_'+p for p in paths for f in families]
    paired.capture(modes)
    nreps = (1 if args.smoke else CONFIG['gpu_repeats']) if args.repeats is None else args.repeats
    warm = 1 if args.smoke else CONFIG['warmup']
    max_bytes = 0
    selected = [0,16] if args.smoke else range(32)
    print('graphs ready',modes,'offsets',paired.fused.offsets.nbytes,
          'indexed bytes',paired.index.device_bytes if paired.index else 0,flush=True)
    rng = np.random.default_rng(300098 + int(args.reverse))
    with (args.out/'timing.csv').open('x',newline='') as tf, (args.out/'checks.csv').open('x',newline='') as cf:
        writer = csv.writer(tf)
        writer.writerow('j i rep lo trial order mode path device_us wall_us pages records epoch'.split())
        checks = None
        for j in selected:
            r = refs[j]
            page = oracle_pages[cuts[j]:cuts[j+1]]
            masks = oracle_masks[0,cuts[j]:cuts[j+1]]
            assert digest(page)==r['page_sha256'] and (masks>0).all() and (masks<=15).all()
            np.testing.assert_array_equal(np.bincount(masks,minlength=16), r['mask_hist'])
            ix = slice(j*64,(j+1)*64)
            on = active[ix]
            heads = ranks[ix][on]
            meta = np.zeros((N_META,4),'i4')
            meta[:len(heads)] = np.column_stack((np.zeros(len(heads),'i4'),counts[heads],
                                                 np.nonzero(on)[0],off[heads]))
            assert len(heads)==r['lists'] and int(meta[:,1].sum())==r['records']
            paired.meta.set(meta)
            # Exercise each mask geometry that occurs and the first/last descriptor.
            _,first = np.unique(masks,return_index=True)
            sampled = np.unique(np.r_[0,first,len(page)-1]).astype('i4')
            ids = inverse[page[sampled,None]*4+np.arange(4)]
            payload = np.ascontiguousarray(source[ids]).view('u1').reshape(-1,4096)
            epoch = (j+1)*1000
            for mode in modes:
                audit = paired.audit(mode,page,masks,sampled,payload,epoch)
                rec = dict(j=j,i=r['i'],rep=r['rep'],lo=r['lo'],mode=mode,path=mode.split('_')[1],
                           epoch=epoch,n=r['n'],records=r['records'],rows=r['distinct'],
                           span_rows=int(WIDTH[masks].sum()) if mode.endswith('_span') else 4*len(page),
                           lists=len(heads),meta_sha=digest(meta),**audit)
                if checks is None:
                    checks=csv.DictWriter(cf,rec.keys())
                    checks.writeheader()
                checks.writerow(rec)
            for trial in range(-warm,nreps):
                order = rng.permutation(modes)
                if args.reverse:
                    order = order[::-1]
                epoch = (j+1)*1000 + trial + warm + 1
                paired.epoch.fill(epoch)
                cp.cuda.Stream.null.synchronize()
                for k,mode in enumerate(order):
                    gpu, wall = paired.time(mode, cold=not args.warm_cache)
                    np.testing.assert_array_equal(paired.bell.get(),[epoch,len(page),len(page),0])
                    if trial>=0:
                        writer.writerow([j,r['i'],r['rep'],r['lo'],trial,k,mode,mode.split('_')[1],
                                         gpu,wall,len(page),r['records'],epoch])
            free, total = cp.cuda.runtime.memGetInfo()
            max_bytes = max(max_bytes,total-free)
            if max_bytes > 7<<30:
                raise RuntimeError(f'GPU cap exceeded: {max_bytes}')
            cf.flush()
            tf.flush()
            print('batch',j,'pages',len(page),'GPU bytes',max_bytes,flush=True)
    static = {}
    if paired.index:
        static = {k:getattr(paired.index,k).nbytes for k in (
            'entries','packed_offsets','source_offsets','buckets')}
    info = dict(modes=modes,layout=args.layout,repeats=nreps,warmups=warm,reverse=args.reverse,
                batches=len(selected),peak_bytes=max_bytes,position_sha256=pos_hash,
                old_scratch_bytes=paired.original.device_bytes,fused_scratch_bytes=paired.fused.device_bytes,
                index_bytes=sum(static.values()),index_components=static,
                sorted_post_positions_shared=paired.pos.nbytes,eviction_bytes=0 if args.warm_cache else paired.cold.nbytes,
                cuda=cp.cuda.runtime.runtimeGetVersion(),cupy=cp.__version__,numpy=np.__version__,
                device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                page_abi='E021 submit_range/publish int4(s); epoch comes from previous route stage',
                sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in SOURCE_PATHS})
    (args.out/'summary.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--smoke',action='store_true',help='one batch from each pass')
    parser.add_argument('--indexed',action='store_true',help='measure static posting-word index alongside fused')
    parser.add_argument('--reverse',action='store_true',help='independent confirmation order')
    parser.add_argument('--full',action='store_true',help='include full-page descriptors as a separate path')
    parser.add_argument('--warm-cache',action='store_true',help='skip the common 64-MiB prelaunch cache flush')
    parser.add_argument('--layout',choices=('original','sorted'),default='sorted')
    parser.add_argument('--repeats',type=int)
    args=parser.parse_args()
    if args.repeats is not None and not 1<=args.repeats<=100:
        parser.error('--repeats must be in 1..100')
    args.out.mkdir(parents=True,exist_ok=True)
    if any((args.out/s).exists() for s in ('timing.csv','checks.csv','summary.json')):
        raise FileExistsError(f'refusing to replace files under {args.out}')
    benchmark(args)
