"""Source-only fixed-index filter-strength screen; execute only on authorized remote GPU.

All arms retain the complete PQ8x6 corpus, eight-subspace LUT, Rmax staging,
and one maximum-N arena. Partial scores are empirical proxies, NOT certificates.
This module deliberately does not load data, choose queries, or launch a run.
"""
import time
import numpy as np
import cupy as cp
from bounded_select import BoundedWorkspace
from adaptive_native_producer import FULL

SUBSETS = {4: (0, 1, 4, 5), 6: (0, 1, 2, 4, 5, 6), 8: tuple(range(8))}
R_VALUES = (20000, 50000, 100000)
RMAX = 100000

PARTIAL_SOURCE = r'''
extern "C" __global__ void partial_full(
 const unsigned char*f0,const unsigned char*f1,const unsigned*m,
 const int*prefix,const float*table,float*out){
 __shared__ int r,before;
 if(threadIdx.x==0){int lo=0,hi=317;while(lo<hi){int mid=(lo+hi)/2;
 if(prefix[mid]<=blockIdx.x)lo=mid+1;else hi=mid;}r=lo;before=r?prefix[r-1]:0;}
 __syncthreads();int local=(blockIdx.x-before)*256+threadIdx.x;
 if(local>=m[r*4])return;
 unsigned long long pos=(unsigned long long)m[r*4+1]+local;
 const unsigned char*p=(m[r*4+2]?f1:f0)+pos*6;
 float s=0;
 for(int sub=0;sub<8;sub++){
  if(!(ACTIVE_MASK&(1<<sub)))continue;
  int bit=sub*6,byte=bit/8,shift=bit%8;
  int v=p[byte]>>shift;if(shift+6>8)v|=p[byte+1]<<(8-shift);
  s+=table[(r*8+sub)*64+(v&63)];
 }
 out[m[r*4+3]+local]=s;
}'''
PARTIAL_FULL = {depth: cp.RawKernel(
    '#define ACTIVE_MASK '+str(sum(1 << s for s in SUBSETS[depth]))+'\n'+PARTIAL_SOURCE,
    'partial_full') for depth in (4, 6)}


class Fixed6Arena:
    """One full-score arena across ALL nine configurations; no resize or tiling."""
    def __init__(self, producer):
        p = producer
        assert p.bits == 6 and p.ks == 64 and p.max_r == RMAX
        assert p.raw_records.shape == (RMAX, 132)
        assert p.raw_distances.size == RMAX and p.raw_indices.size == RMAX
        max_n = p.max_n  # Global 317-cell bound, never sized from the measured 64 queries.
        assert RMAX <= max_n
        for kernel in PARTIAL_FULL.values():
            kernel.compile()
        self.p = p
        self.max_n = int(max_n)
        required = 4*self.max_n + 8*((self.max_n+255)//256) + 4*RMAX + 1036
        assert required <= p.available(), 'fixed full arena unavailable; stop, no fallback'
        self.scores = cp.empty(self.max_n, 'f4')
        self.w = BoundedWorkspace(self.max_n, RMAX)
        self.events = [cp.cuda.Event() for _ in range(4)]
        cp.cuda.Device().synchronize()
        self.allocation_bytes = self.scores.nbytes + self.w.bytes
        assert self.allocation_bytes == required
        p.snap('partial_adc_fixed_max_arena')

    def configure(self, cells, query, depth, r):
        assert depth in SUBSETS and r in R_VALUES
        self.p.prepare(cells, query)
        assert RMAX <= self.p.n <= self.max_n, 'membership cannot be resampled'
        self.depth, self.r = depth, r
        self.mask = sum(1 << s for s in SUBSETS[depth])
        self.w.n = self.p.n
        self.w.nb = (self.p.n+255)//256
        self.w.k = r

    def adc(self):
        p = self.p
        args = (p.dev[0], p.dev[1], p.meta, p.prefix, p.table, self.scores)
        if self.depth == 8:
            FULL((p.nblocks,), (256,), args+(np.int32(6), np.int32(64)))
        else:
            PARTIAL_FULL[self.depth]((p.nblocks,), (256,), args)

    def select(self):
        self.w(self.scores[:self.p.n])

    def measure_wall(self, cells, query, depth, r):
        """No phase events; includes prepare/packing, setup, ADC, selection, sync."""
        t = time.perf_counter()
        self.configure(cells, query, depth, r)
        with self.p.stream:
            self.p.setup()
            self.adc()
            self.select()
        self.p.stream.synchronize()
        return (time.perf_counter()-t)*1000

    def diagnose_events(self, cells, query, depth, r):
        """Separate instrumented diagnostic, never substituted for whole wall."""
        self.configure(cells, query, depth, r)
        with self.p.stream:
            self.events[0].record()
            self.p.setup()
            self.events[1].record()
            self.adc()
            self.events[2].record()
            self.select()
            self.events[3].record()
        self.events[-1].synchronize()
        return dict(zip(('setup_lut_ms', 'adc_ms', 'selection_ms'),
                        (float(cp.cuda.get_elapsed_time(self.events[i], self.events[i+1]))
                         for i in range(3))))

    def diagnostic_copy_and_check(self):
        """Untimed actual-output check against total-order GPU scores; host stays remote."""
        scores = cp.asnumpy(self.scores[:self.p.n], stream=self.p.stream)
        positions = np.sort(cp.asnumpy(self.w.out[:self.r], stream=self.p.stream))
        assert np.isfinite(scores).all() and (scores >= 0).all()
        assert len(np.unique(positions)) == self.r
        ref = exact_partition_topk(scores, self.r)
        assert np.array_equal(positions, ref), 'actual selection differs from native-score topR'
        return scores, positions


def exact_partition_topk(scores, k):
    """Exact score/index top-k without full sorting; bounded tie temporaries."""
    assert scores.dtype == np.float32 and scores.ndim == 1 and 0 < k <= len(scores)
    assert np.isfinite(scores).all() and (scores >= 0).all()
    partition = scores.copy()
    partition.partition(k-1)
    threshold = partition[k-1]
    del partition
    smaller, equal, remaining = [], [], k
    for lo in range(0, len(scores), 65536):
        a = np.flatnonzero(scores[lo:lo+65536] < threshold).astype('i4')+lo
        smaller.append(a)
        remaining -= len(a)
    assert remaining >= 0
    for lo in range(0, len(scores), 65536):
        if not remaining:
            break
        a = np.flatnonzero(scores[lo:lo+65536] == threshold)[:remaining].astype('i4')+lo
        equal.append(a)
        remaining -= len(a)
    assert remaining == 0
    return np.sort(np.concatenate(smaller+equal))


def sequential_partial_reference(lut, packed_codes, depth):
    """Independent CPU reference for one cell; LUT must have native-verified bits."""
    assert lut.shape == (8, 64) and lut.dtype == np.float32
    assert packed_codes.ndim == 2 and packed_codes.shape[1] == 6
    assert packed_codes.dtype == np.uint8
    out = np.zeros(len(packed_codes), dtype=np.float32)
    for sub in SUBSETS[depth]:
        bit = sub*6
        byte, shift = divmod(bit, 8)
        code = packed_codes[:, byte].astype(np.uint16) >> shift
        if shift+6 > 8:
            code |= packed_codes[:, byte+1].astype(np.uint16) << (8-shift)
        out += lut[sub, code & 63]
    return out
