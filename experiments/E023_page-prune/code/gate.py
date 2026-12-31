"""B64/W2 E023 slab publication clock. All times are milliseconds.

One pass per call. meta[i] = row,n0,n1,page_offset,front_total,gated,fee,prep,diag,work_offset.
work[work_offset+j] = cq,free,tail,extra_before_core,busy,diag. The two dense retained
streams for a batch are concatenated. Page IDs, refs and 1..4 lane widths share offsets.
Each nonempty slab reserves 524288 page slots until its own release. Gated work starts
after first release and prevents other GPU service until it completes. HBF continues.
The 28-column output has E022 columns plus slab first issue (26) and feedback (27).
Publish (4) is now slab-local. Column 5 is still the first issue of the entire batch.
Column 10 is release, before the feedback charge. Order is GPU execution order.
"""
from pathlib import Path
import ctypes
import subprocess
import numpy as np

GRAIN = 524288


def compile_engine(out_dir):
    out = Path(out_dir)/'gate.so'
    if out.exists():
        raise FileExistsError(out)
    subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-O3', '-fPIC',
                    '-shared', str(Path(__file__).with_suffix('.cpp')), '-o', str(out)], check=True)
    engine = ctypes.CDLL(str(out.resolve())).gate
    engine.argtypes = [ctypes.c_int] + [ctypes.c_void_p]*7
    engine.restype = ctypes.c_int
    return engine


def call(engine, meta, work, pages, refs, lanes):
    arrays = (meta, work, pages, refs, lanes)
    n = len(meta)
    assert [a.dtype for a in arrays] == ['f8','f8','i4','i4','u1']
    assert all(a.flags.c_contiguous for a in arrays)
    assert 1 <= n <= 1024 and meta.shape == (n,10) and work.shape == (n*2,6)
    assert pages.ndim == 1 and pages.shape == refs.shape == lanes.shape
    assert np.isfinite(meta).all() and np.isfinite(work).all()
    for k in (0,1,2,3,5,9):
        assert np.array_equal(meta[:,k], meta[:,k].astype('i4'))
    assert np.unique(meta[:,0]).size == n
    assert (meta[:,1:3] >= 1).all() and (meta[:,1:3] <= GRAIN).all()
    assert (meta[:,3] >= 0).all() and (meta[:,1:4].sum(axis=1) <= len(pages)).all()
    assert np.array_equal(np.sort(meta[:,9]), np.arange(0,2*n,2))
    assert (meta[:,4:8] >= 0).all() and (meta[:,5] <= 1).all()
    assert (meta[meta[:,5] == 0,6] == 0).all()
    assert (work[:,0:5] >= 0).all() and (work[:,1]*3e9 >= 1).all()
    assert 0 <= pages.min() and pages.max() < 7_500_000
    assert 1 <= refs.min() and refs.max() <= 768
    assert 1 <= lanes.min() and lanes.max() <= 4
    log, stats = np.full((2*n,28), np.nan), np.full(10, np.nan)
    pointers = [a.ctypes.data for a in (*arrays,log,stats)]
    assert engine(n,*pointers) == len(log)
    validate(meta,work,pages,refs,lanes,log,stats)
    return log,stats


def validate(meta,work,pages,refs,lanes,log,stats):
    assert np.isfinite(log).all() and np.isfinite(stats).all()
    elapsed,active,blocked,dry,saturated,depth,peak,max_qd,n,transfer = stats
    assert 0 < transfer <= active <= elapsed
    assert abs(blocked+dry+saturated-elapsed) < 1e-9
    assert min(blocked,dry,saturated,depth) >= 0 and depth <= 20000*active+1.e-6
    assert peak in (GRAIN,2*GRAIN) and 0 < max_qd <= 20000
    assert np.isin(log[:,13],[GRAIN,2*GRAIN]).all() and max(log[:,13]) <= peak
    assert np.all((log[:,24] >= 0)&(log[:,24] <= max_qd))
    assert n == log[:,14].sum() == meta[:,1:3].sum()
    assert np.all(np.diff(log[:,[2,3,4,26,6,7,8,9,10]],axis=1) >= 0)
    assert (log[1:,7]+1.e-10 >= log[:-1,10]+log[:-1,27]).all()
    assert log[-1,10] == elapsed
    assert np.all(log[:,12] >= 0) and np.all(log[:,9]-log[:,8] <= log[:,17]+1.e-9)
    np.testing.assert_allclose(log[:,9]-log[:,8],log[:,16]+log[:,12],atol=1.e-10,rtol=0)
    admits,completions=[],[]
    total_lanes=0
    for row in meta:
        idx=int(row[3])
        g=log[log[:,0] == row[0]]
        assert np.array_equal(g[:,1], [0,1]) and np.array_equal(g[:,14],row[1:3])
        assert np.array_equal(g[:,2:4],np.repeat(g[0:1,2:4],2,axis=0))
        assert g[0,26] == g[0,5] == g[1,5]
        assert abs(g[0,4]-g[0,3]-row[4]) <= 2.e-10
        assert abs(g[0,27]-row[6]) <= 2.e-10 and g[1,27] == 0
        assert abs(g[1,4]-(g[0,10]+g[0,27] if row[5] else g[0,4])) <= 1.e-10
        assert g[1,25] == row[1]+row[2]
        for j in range(2):
            end = idx+int(row[j+1])
            total_lanes += int(lanes[idx:end].sum())
            assert g[j,15] == refs[idx:end].sum()
            idx=end
        admits.append(g[0,2])
        completions.append(g[1,10])
    assert round(transfer*3.e9) == 1024*total_lanes
    np.testing.assert_array_equal(admits,np.r_[0.,0.,sorted(completions)][:len(meta)])
    expected = (meta[:,4].sum()+meta[:,6].sum()+work[:,[0,2,3]].sum()
                +log[:,[11,12,16]].sum())
    assert abs(elapsed-expected) < 3e-9 * (len(meta)+len(log))
