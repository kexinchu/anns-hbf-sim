"""Stream-ordered segmented SPANN submission with per-range, epoch-tagged device visibility."""
from pathlib import Path
import sys

import cupy as cp
import numpy as np

HERE = Path(__file__).resolve().parent
E030 = HERE.parents[1]/'E030_spann-fused-submit/code'
sys.path.insert(0,str(E030))
from submit import FusedSubmit, ROW_BLOCKS, SOURCE_PATHS


def module(prologue=""):
    return cp.RawModule(code=prologue+'\n'+'\n'.join(p.read_text() for p in (*SOURCE_PATHS,HERE/'segment.cu')),
                        options=('-std=c++17',))


class SegmentedSubmit:
    """One producer per active batch. Reuse after consumers finish, with a fresh epoch.

    .ranges[s] is (ready_epoch, end_exclusive, total_pages, 0); begin is s*grain.
    grain=0 delegates to the original whole-queue path; .ranges[0] aliases final bell.
    Consumers acquire the expected epoch and read only [begin,end). Invalid capacity
    publishes negative size at the final bell; empty/rejected inputs have no live range.
    """
    def __init__(self,index,capacity,grain,kernels=None):
        if not 1 <= capacity <= 7_500_000 or not 0 <= grain <= 7_500_000:
            raise ValueError('invalid page capacity or segment size')
        self.index, self.capacity, self.grain = index, capacity, grain
        self.segments = (capacity+grain-1)//grain if grain else 1
        self.kernels = module() if kernels is None else kernels
        self.base = FusedSubmit(self.kernels)
        self.size = self.base.size
        self.bounds = cp.empty(self.segments+1,'i4') if grain else None
        self.ranges = cp.zeros((self.segments,4),'i4') if grain else None
        self.stamps = cp.empty(self.segments+2,'u8')
        self.extra_production_bytes = self.segments*16 + (self.segments+1)*4 if grain else 0
        for name in ('clock_start','clock_end','publish_whole_clock','locate_ranges','emit_segment',
                     'publish_segment','consume_range_sq'):
            setattr(self,'_'+name,self.kernels.get_function(name))
        # Device-computed bounds give the first/last active physical tile. At small
        # grains CTAs stride if local page density is lower than the corpus average.
        self.blocks = max(1,min(ROW_BLOCKS,(ROW_BLOCKS*grain+capacity-1)//capacity))

    def enqueue(self,meta,pages,slot,masks,sq,bell,epoch,instrument=False,on_release=None):
        if min(len(pages),len(masks),len(sq)) < self.capacity:
            raise ValueError('output buffers below the configured capacity')
        if instrument:
            self._clock_start((1,),(1,),(self.stamps,))
        b=self.base
        b.bits.fill(0)
        self.index.mark(meta,b.bits)
        b._count((ROW_BLOCKS,),(256,),(b.bits,b.offsets))
        b._scan((1,),(1024,),(b.offsets,np.int32(self.capacity)))
        if not self.grain:
            self.ranges = bell.reshape(1,4)
            b._emit((ROW_BLOCKS,),(256,),(b.bits,b.offsets,pages,slot,masks,sq,epoch,np.int32(1)))
            if instrument:
                self._publish_whole_clock((1,),(1,),(b.size,bell,epoch,self.stamps))
            else:
                b._publish((1,),(1,),(b.size,bell,epoch))
            if on_release is not None:
                on_release(0,self.ranges,sq,epoch)
            if instrument:
                self._clock_end((1,),(1,),(self.stamps,np.int32(self.segments+1)))
            return
        grain = np.int32(self.grain)
        self._locate_ranges(((self.segments+128)//128,),(128,),(
            b.offsets,grain,np.int32(self.segments),self.bounds))
        for j in range(self.segments):
            s=np.int32(j)
            self._emit_segment((self.blocks,),(256,),(
                b.bits,b.offsets,self.bounds,s,grain,pages,slot,masks,sq,epoch))
            self._publish_segment((1,),(1,),(
                b.size,self.ranges,bell,epoch,s,grain,self.stamps,np.int32(instrument)))
            if on_release is not None:
                on_release(j,self.ranges,sq,epoch)
        if instrument:
            self._clock_end((1,),(1,),(self.stamps,np.int32(self.segments+1)))

    def consume_sq(self,ordinal,sq,epoch,cq):
        """Queue a CQ consumer for this ordinal, accepting only the published epoch."""
        if not 0 <= ordinal < self.segments or len(cq)<self.capacity:
            raise ValueError('invalid ordinal or CQ capacity')
        width = min(self.grain or self.capacity,self.capacity-ordinal*self.grain)
        self._consume_range_sq(((width+255)//256,),(256,),(
            sq,self.ranges,np.int32(ordinal),np.int32(self.grain),epoch,cq))
