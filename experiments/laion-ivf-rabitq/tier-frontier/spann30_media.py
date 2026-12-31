"""Exact single HBF demand for unique, ascending page ranges on an idle controller."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[2] / 'build' / 'tier30' / 'media'
TICKS_PER_MS = 3_000_000


@lru_cache(maxsize=1)
def _library():
    BUILD.mkdir(parents=True,exist_ok=True)
    src = HERE/'spann30_media.cpp'
    dst = BUILD/'single-demand.so'
    if not dst.exists() or dst.stat().st_mtime_ns < src.stat().st_mtime_ns:
        tmp = dst.with_name(f'single-demand.{os.getpid()}.so')
        subprocess.run(['c++','-O3','-std=c++17','-Wall','-Wextra','-Werror',
                        '-fPIC','-shared',str(src),'-o',str(tmp)],check=True)
        os.replace(tmp,dst)
    lib = ctypes.CDLL(str(dst))
    lib.demand_ticks.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
    lib.demand_ticks.restype = ctypes.c_int64
    return lib


def demand_ms(starts, ends):
    """Time from publishing sorted nonoverlapping half-open 4 KiB ranges to final return."""
    starts = np.asarray(starts)
    ends = np.asarray(ends)
    if starts.ndim!=1 or starts.shape != ends.shape:
        raise ValueError('Expected two equal-length one-dimensional arrays of page IDs')
    if not len(starts):
        return 0.
    if starts.dtype.kind not in 'ui' or ends.dtype.kind not in 'ui':
        raise TypeError('Page ranges must contain integer page IDs')
    if starts.max() > np.iinfo('i8').max or ends.max() > np.iinfo('i8').max:
        raise ValueError('Physical page IDs exceed the signed 64-bit range')
    starts = np.ascontiguousarray(starts,dtype='i8')
    ends = np.ascontiguousarray(ends,dtype='i8')
    if np.any(starts<0) or np.any(ends<starts) or np.any(starts[1:]<ends[:-1]):
        raise ValueError('Expected sorted, nonoverlapping, nonnegative half-open ranges')
    take = starts != ends
    if not take.all():
        starts, ends = starts[take], ends[take]
    return _library().demand_ticks(starts.ctypes.data,ends.ctypes.data,len(starts))/TICKS_PER_MS


def verify():
    import sys
    import time

    sys.path.insert(0,str(HERE.parent/'scale256'/'stream30'))
    import media

    rng = np.random.default_rng(395735)
    cases = [(np.array([0, 32]),np.array([0, 32]))]
    for pages in (1,19_999,20_000,20_001,90_000,250_000):
        cases.append((np.array([0]),np.array([pages])))
    # Long contention on one bank, on one channel, and mixed real-sized postings.
    for stride, pages in ((20_000,22_000), (16,65_000)):
        a = np.arange(pages, dtype='i8') * stride
        cases.append((a,a+1))
    for count in (20,200,600,900):
        lengths = rng.integers(1,850,size=count)
        starts = np.cumsum(lengths + rng.integers(1,50_000,size=count)) - lengths + 7_500_000
        cases.append((starts,starts+lengths))
    for a,b in cases:
        pages = np.concatenate([np.arange(start,end,dtype='i4') for start,end in zip(a,b)])
        tr = media.prepare([[0.]],[[None]],[[pages]])
        rep = media.isolate(tr,prefetch=False)
        observed = demand_ms(a,b)
        assert abs(rep['service_ms'][0] - observed) < .25 / TICKS_PER_MS
    a = np.arange(0,10_000_000,10_000,dtype='i8')
    t0 = time.perf_counter()
    for _ in range(10):
        result = demand_ms(a,a+1000)
    time_per_million = (time.perf_counter()-t0)/10
    print(f'{len(cases)} traces matched stream30 including >20k QD; '
          f'{time_per_million:.4f} CPU seconds per 1M pages; sample media {result:.6f} ms')


if __name__=='__main__':
    verify()
