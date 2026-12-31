"""Time every visible GPU SPANN SQ prefix and the same builder without clock instrumentation."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter_ns

import cupy as cp
import numpy as np

from segmented import E030, HERE, SegmentedSubmit, module
from word_index import build

# E030 owns the frozen route/physical layout loader and exact E025 page references.
spec = importlib.util.spec_from_file_location('e030_paired',E030/'gpu.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
CFG = json.loads((HERE.parent/'configs/paired.json').read_text())
GRAINS = (0,65536,131072,262144,524288)
CAP = 1 << 20


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view('u1')).hexdigest()


def allocate(cap):
    return (cp.empty(cap,'i4'),cp.empty(prior.N_PAGES,'i4'),cp.empty(cap,'u4'),
            cp.empty((cap,4),'i4'),cp.zeros(4,'i4'),cp.ones(1,'i4'))


def boundary(kernels):
    p=np.array([0,4,8,12,16,20,24,28,32,36],'i4')
    off=np.array([0,4,9,10],'i4')
    ix=build(p,off)
    outputs=allocate(9)
    pages,slot,side,sq,bell,epoch=outputs
    cq=cp.empty((9,2),'i4')
    cases=[([0,1],9),([0],4),([],0),([0,1,2],-10),([1],5)]
    recorded=[]
    for g in (0,4):
        planner=SegmentedSubmit(ix,9,g,kernels)
        for k,(heads,n) in enumerate(cases):
            cpu=np.zeros((2240,4),'i4')
            cpu[:len(heads),1]=np.diff(off)[heads]
            cpu[:len(heads),3]=off[heads]
            meta=cp.asarray(cpu)
            tag=100+k
            epoch.fill(tag)
            sq.fill(-1)
            pages.fill(-1)
            cq.fill(-1)
            def consume(s,ranges,sq,epoch):
                planner.consume_sq(s,sq,epoch,cq)
            planner.enqueue(meta,*outputs,on_release=consume)
            np.testing.assert_array_equal(bell.get(),[tag,n,n,0])
            commands=sq.get()
            got=cq.get()
            if n>0:
                np.testing.assert_array_equal(commands[:n,3],tag)
                np.testing.assert_array_equal(got[:n,0],tag)
                np.testing.assert_array_equal(got[:n,1],1)
            np.testing.assert_array_equal(commands[max(n,0):],-1)
            np.testing.assert_array_equal(got[max(n,0):],-1)
            if g:
                rows=planner.ranges.get()
                num=(max(n,0)+g-1)//g
                assert (rows[:num,0]==tag).all() and not (rows[num:,0]==tag).any()
            recorded.append(dict(grain=g,epoch=tag,expected=n,cq=int((got[:,1]==1).sum())))
    return recorded


class Benchmark:
    def __init__(self,ix,kernels,grains=GRAINS,expected_wire=None):
        self.expected_wire=expected_wire
        self.outputs=allocate(CAP)
        self.meta=cp.zeros((2240,4),'i4')
        self.runs={g:SegmentedSubmit(ix,CAP,g,kernels) for g in grains}
        self.cold=cp.empty(64<<20,'u1')
        self.stream=cp.cuda.Stream(non_blocking=True)
        self.before=cp.cuda.Event()
        self.after=cp.cuda.Event()
        self.graphs={}
        self.tag=1000
        self.witness=kernels.get_function('prefix_witness')
        self.cq=cp.empty((CAP,2),'i4')
        self.errors=cp.zeros(4,'i4')
        cp.cuda.Stream.null.synchronize()
        with self.stream:
            for g,plan in self.runs.items():
                for timed in (False,True):
                    plan.enqueue(self.meta,*self.outputs,instrument=timed)
                    self.stream.synchronize()
                    self.stream.begin_capture()
                    plan.enqueue(self.meta,*self.outputs,instrument=timed)
                    self.graphs[g,timed]=self.stream.end_capture()

    def new_epoch(self):
        self.tag+=1
        self.outputs[-1].fill(self.tag)
        cp.cuda.Stream.null.synchronize()
        return self.tag

    def measure(self,grain,timed,n,batch,trial):
        epoch=self.new_epoch()
        plan=self.runs[grain]
        if timed:
            plan.stamps.fill(0)
            cp.cuda.Stream.null.synchronize()
        with self.stream:
            self.cold.fill(73)
            self.stream.synchronize()
            tick=perf_counter_ns()
            self.before.record()
            self.graphs[grain,timed].launch(stream=self.stream)
            self.after.record()
            self.after.synchronize()
            wall=(perf_counter_ns()-tick)/1000
            elapsed=1000*cp.cuda.get_elapsed_time(self.before,self.after)
        np.testing.assert_array_equal(self.outputs[-2].get(),[epoch,n,n,0])
        num=(n+grain-1)//grain if grain else 1
        ledger=plan.ranges.get()
        end=np.minimum(np.arange(1,num+1)*(grain or n),n)
        np.testing.assert_array_equal(ledger[:num,0],epoch)
        np.testing.assert_array_equal(ledger[:num,1],end)
        np.testing.assert_array_equal(ledger[:num,2],n)
        np.testing.assert_array_equal(ledger[:num,3],0)
        if (ledger[num:,0]==epoch).any():
            raise RuntimeError('published an inactive range')
        ready=[]
        graph_end=0.0
        if timed:
            all_stamps=plan.stamps.get().astype('i8')
            stamps=all_stamps[:num+1]
            graph_end=(int(all_stamps[-1])-int(stamps[0]))/1000
            if (not stamps[0] or all_stamps[-1] < stamps[-1] or (np.diff(stamps)<=0).any()):
                raise RuntimeError(f'timestamp sequence, batch={batch} trial={trial} grain={grain} '
                                   f'n={n} epoch={epoch}, event_us={elapsed}, raw_ns={all_stamps.tolist()}')
            ready=((stamps[1:]-stamps[0])/1000).tolist()
            if graph_end>elapsed+4:
                raise RuntimeError(f'GPU clock disagreement, batch={batch} trial={trial} grain={grain}, ' 
                                   f'graph_end_us={graph_end} event_us={elapsed} raw_ns={all_stamps.tolist()}')
        return dict(epoch=epoch,wall_us=wall,event_us=elapsed,graph_end_us=graph_end,ready=ready,end=end.tolist(),
                    raw_ns=all_stamps.tolist() if timed else [])

    def audit(self,g,pages,masks):
        plan=self.runs[g]
        epoch=self.new_epoch()
        n=len(pages)
        pg,slot,side,sq,bell,ep=self.outputs
        for a in (pg,slot,sq,self.cq):
            a.fill(-1)
        side.fill(0)
        self.errors.fill(0)
        r=cp.asarray(pages)
        m=cp.asarray(masks)
        def observe(s,ledger,commands,tag):
            self.witness(((CAP+255)//256,),(256,),(
                r,m,np.int32(n),np.int32(CAP),np.int32(g),np.int32(s),np.int32(plan.segments),
                ledger,tag,pg,slot,side,sq,self.errors))
            plan.consume_sq(s,commands,tag,self.cq)
        plan.enqueue(self.meta,*self.outputs,on_release=observe)
        err=self.errors.get()
        if err.any():
            raise RuntimeError(f'prefix verification failed, G={g}, errors={err.tolist()}')
        bell_cpu=bell.get()
        np.testing.assert_array_equal(bell_cpu,[epoch,n,n,0])
        table=slot.get()
        seq=np.arange(n,dtype='i4')
        np.testing.assert_array_equal(table[pages],seq)
        assert np.count_nonzero(table!=-1)==n
        actual_pages=pg[:n].get()
        np.testing.assert_array_equal(actual_pages,pages)
        actual_masks=side[:n].get().astype('u1')
        np.testing.assert_array_equal(actual_masks,masks)
        cmds=sq.get()
        addr=(pages<<5)|(prior.FIRST[masks]<<3)|prior.WIDTH[masks]
        control=1
        if self.expected_wire is not None:
            addr,control=self.expected_wire(pages,prior.FIRST[masks],prior.WIDTH[masks])
        np.testing.assert_array_equal(cmds[:n,0],addr)
        np.testing.assert_array_equal(cmds[:n,1],seq)
        np.testing.assert_array_equal(cmds[:n,2],control)
        np.testing.assert_array_equal(cmds[:n,3],epoch)
        np.testing.assert_array_equal(cmds[n:],-1)
        completions=self.cq.get()
        np.testing.assert_array_equal(completions[:n,0],epoch)
        np.testing.assert_array_equal(completions[:n,1],1)
        np.testing.assert_array_equal(completions[n:],-1)
        num=(n+g-1)//g if g else 1
        ledger=plan.ranges[:num].get()
        return dict(epoch=epoch,n=n,ranges=num,completions=n,prefix_errors=int(err.sum()),
                    page_sha=digest(actual_pages),mask_sha=digest(actual_masks),
                    slot_full_sha=digest(table),slot_sentinel=-1,sq_sha=digest(cmds[:n]),
                    sq_address_sha=digest(cmds[:n,0]),bell_sha=digest(bell_cpu),
                    ranges_sha=digest(ledger),cq_sha=digest(completions[:n]))


def benchmark(args, grains=GRAINS, prologue="", expected_wire=None):
    kernels=module(prologue)
    edges=boundary(kernels)
    (args.out/'boundaries.json').write_text(json.dumps(edges,indent=2)+'\n')
    if args.boundary_only:
        return
    refs=json.loads(prior.CHECK.read_text())['batches']
    cuts=np.cumsum([0]+[r['n'] for r in refs])
    oracle_pages=np.memmap(prior.ORACLES/'old.pages.i32','<i4','r')
    oracle_masks=np.memmap(prior.ORACLES/'masks.u8','u1','r',shape=(6,int(cuts[-1])))
    with np.load(prior.BASE/'directory.npz') as f:
        off=f['record_offsets'].astype('i4')
        counts=f['counts']
    np.testing.assert_array_equal(counts,np.diff(off))
    pos,inv=prior.physical_index(off)
    del inv
    for a,z in zip(off,off[1:]):
        pos[a:z].sort()
    pos_hash=digest(pos)
    ix=build(pos,off)
    # Original position mapping is still required by the production scorer.
    resident_pos=cp.asarray(pos)
    del pos
    test=Benchmark(ix,kernels,grains,expected_wire)
    repeats=1 if args.smoke else 7
    warm=1 if args.smoke else 2
    selected=(0,16) if args.smoke else range(32)
    rng=np.random.default_rng(310101+int(args.reverse))
    peak=0
    print('graphs ready',grains,'index bytes',ix.device_bytes,flush=True)
    with (args.out/'timing.csv').open('x',newline='') as tf, (args.out/'releases.csv').open('x',newline='') as rf, (args.out/'checks.csv').open('x',newline='') as cf:
        timing=csv.writer(tf)
        timing.writerow('batch,trial,grain,first_us,total_us,event_us,wall_us,production_event_us,last_ready_us,graph_end_us,production_wall_us,order,clock_first,epoch,rep,lo,n,start_ns,last_ready_ns,graph_end_ns,graph_end_same_tick'.split(','))
        releases=csv.writer(rf)
        releases.writerow('batch,trial,grain,ordinal,start_page,end_page,ready_us,epoch,stamp_ns'.split(','))
        checks=None
        for j in selected:
            r=refs[j]
            n=r['n']
            assert (r['rep'],r['lo'])==divmod(j*64,1024) and 0<n<=CAP
            pages=oracle_pages[cuts[j]:cuts[j+1]]
            masks=oracle_masks[0,cuts[j]:cuts[j+1]]
            assert digest(pages)==r['page_sha256']
            ixq=slice(j*64,(j+1)*64)
            keep=prior.active[ixq]
            heads=prior.ranks[ixq][keep]
            meta=np.zeros((2240,4),'i4')
            meta[:len(heads),1:]=np.column_stack((counts[heads],np.nonzero(keep)[0],off[heads]))
            assert len(heads)==r['lists'] and meta[:,1].sum()==r['records']
            test.meta.set(meta)
            for g in grains:
                rec=dict(batch=j,grain=g,i=r['i'],rep=r['rep'],lo=r['lo'],records=r['records'],
                         rows=r['distinct'],span_rows=int(prior.WIDTH[masks].sum()),
                         meta_sha=digest(meta),**test.audit(g,pages,masks))
                if checks is None:
                    checks=csv.DictWriter(cf,rec.keys())
                    checks.writeheader()
                checks.writerow(rec)
            for trial in range(-warm,repeats):
                order=rng.permutation(grains)
                if args.reverse:
                    order=order[::-1]
                for k,grain in enumerate(order):
                    g=int(grain)
                    clock_first=bool((j+k+trial+int(args.reverse))%2)
                    result={}
                    for timed in (clock_first,not clock_first):
                        result[timed]=test.measure(g,timed,n,j,trial)
                    if trial<0:
                        continue
                    clocked,prod=result[True],result[False]
                    ready=clocked['ready']
                    ns=clocked['raw_ns']
                    timing.writerow([j,trial,g,ready[0],clocked['event_us'],clocked['event_us'],
                                     clocked['wall_us'],prod['event_us'],ready[-1],clocked['graph_end_us'],prod['wall_us'],
                                     k,int(clock_first),clocked['epoch'],r['rep'],r['lo'],n,
                                     ns[0],ns[len(ready)],ns[-1],int(ns[-1]==ns[len(ready)])])
                    begin=0
                    for s,(end,t) in enumerate(zip(clocked['end'],ready)):
                        releases.writerow([j,trial,g,s,begin,end,t,clocked['epoch'],ns[s+1]])
                        begin=end
                    assert begin==n
            free,total=cp.cuda.runtime.memGetInfo()
            peak=max(peak,total-free)
            if peak>7<<30:
                raise RuntimeError(f'VRAM cap exceeded: {peak}')
            for f in (tf,rf,cf):
                f.flush()
            print('batch',j,'n',n,'peak',peak,flush=True)
    info=dict(grains=grains,queries_per_batch=64,batches=len(selected),repeats=repeats,warmups=warm,
              reverse=args.reverse,peak_bytes=peak,index_bytes=ix.device_bytes,
              indexed_scratch_bytes=test.runs[0].base.device_bytes,pos_bytes=resident_pos.nbytes,
              position_sha256=pos_hash,eviction_bytes=test.cold.nbytes,
              extra_production_bytes={g:p.extra_production_bytes for g,p in test.runs.items()},
              measurement_stamp_bytes={g:p.stamps.nbytes for g,p in test.runs.items()},
              clock='PTX globaltimer nanoseconds, post-publication fence; CUDA event microseconds',
              cuda=cp.cuda.runtime.runtimeGetVersion(),cupy=cp.__version__,numpy=np.__version__,
              device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    (args.out/'summary.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--reverse',action='store_true')
    parser.add_argument('--boundary-only',action='store_true')
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if any((a.out/x).exists() for x in ('timing.csv','releases.csv','checks.csv','boundaries.json','summary.json')):
        raise FileExistsError(a.out)
    benchmark(a)
