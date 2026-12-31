"""Tiny timing/eligibility regression, including an unchanged E027 whole-batch canary."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import replay as r


def main():
    # Graph tails use their own production durations before differencing.
    # Differential tails are clipped at zero; the matched whole always stays at its old gate.
    zero, within, delta = r.lead_with_tail(100,110,np.array([100.]),100,110,100)
    np.testing.assert_array_equal(zero,[0.])
    assert delta==0
    timed, _, delta = r.lead_with_tail(100,100,np.array([50.,70.]),100,100,90)
    np.testing.assert_allclose(timed,[40.,20.]); assert delta==20
    timed, _, delta = r.lead_with_tail(120,120,np.array([60.,114.]),100,100,90)
    np.testing.assert_allclose(timed,[54.,0.]); assert delta==-4
    with TemporaryDirectory(prefix='e031-unit-') as tmp:
        path = Path(tmp)
        lib = r.compile_clock(path)
        original = r.old.compile_engine(r.old.CLOCK/'clock.cpp',path/'original.so')
        # W2 admits both batches at t=0, each has two immutable four-page score slabs.
        pages = np.array([4,20_004,7,19,5,7,20,19]*2,'i4')
        refs = np.ones_like(pages)
        widths = np.array([1,4,3,2,1,4,3,2]*2,'u1')
        meta = np.array([[100,8,8,0,.150,0,0,.020,0,0],[101,8,8,8,.100,0,0,.020,0,2]],dtype='f8')
        work = np.tile([.003,.040,.002,0.,.060,0.],(4,1))
        whole = [[8],[8]]
        times = [[round(t*r.HZ)] for t in meta[:,4]]
        base = r.run_clock(lib,meta,work,pages,refs,widths,whole,times,grain=4,capacity=4)
        old_log, old_stats = r.old.call(original,4,4,2,(meta,work,pages,refs,widths))
        np.testing.assert_array_equal(base[0],old_log)
        np.testing.assert_array_equal(base[1],old_stats)
        # First batch may issue only one row before 90 us; the second batch
        # sees ready prefixes before a prior slab has released the sole slot.
        ends=[[1,4,8],[1,4,8]]
        gates=[np.array(a,'i8')*r.US for a in ([5,90,120],[5,20,75])]
        log,stats,meter,seen,srx,frx = r.run_clock(lib,meta,work,pages,refs,widths,ends,gates,grain=4,capacity=4)
        assert seen[0,1]==5*r.US and seen[1,1]==90*r.US
        assert seen[2,1]>seen[2,0] and seen[3,1]>seen[3,0]
        np.testing.assert_array_equal(log[:,[0,1,14,15,16,17]],base[0][:,[0,1,14,15,16,17]])
        assert meter[0]==16 and meter[-1]==1024*widths.sum() and stats[6]==4
        assert frx.sum()+srx.sum()<=meter[-1]
    print('PASS archived whole clock, prefix threshold, deferred credit/slot issue, scoring, receive byte and time accounting')


def archive():
    # Optional full 30M regression, run only under the CPU reservation.
    cuts,pages,refs,spans,_,_=r.old.data()
    with np.load(r.ANCHOR/'timeline.npz') as z, TemporaryDirectory(prefix='e031-canary-') as tmp:
        lib=r.compile_clock(Path(tmp))
        meta,work=z['projected_span_meta'],z['projected_span_work']
        for rep in (0,1):
            sl=slice(rep*16,(rep+1)*16)
            slab=slice(rep*32,(rep+1)*32)
            ix=slice(cuts[rep*16],cuts[(rep+1)*16])
            ends=[[int(n)] for n in meta[sl,1]]
            delays=[[int(np.floor(t*r.HZ+.5))] for t in meta[sl,4]]
            result=r.run_clock(lib,meta[sl],work[slab],pages,refs[ix],spans[ix],ends,delays)
            for got,expected in zip(result[:3],(z['projected_span'][slab],z['projected_span_stat'][rep],z['projected_span_meter'][rep])):
                np.testing.assert_array_equal(got,expected)
        print(f"PASS exact E030 whole clock two passes, {2048000/z['projected_span_stat'][:,0].sum():.6f} QPS")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',action='store_true',help='verify the 30M indexed whole-batch baseline')
    args=parser.parse_args()
    main()
    if args.archive:
        archive()
