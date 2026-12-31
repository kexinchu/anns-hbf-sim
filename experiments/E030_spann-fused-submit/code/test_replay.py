"""Small correctness checks, without scheduling the 30M performance workload."""
import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import replay as r


def main():
    # Crediting a local speedup cannot remove work outside the replaced region.
    np.testing.assert_array_equal(r.prices(np.array([-200., 70., -2.]),.5,np.array([30., 30., 30.])),
                                  [-30., 35., -1.])
    with TemporaryDirectory() as d:
        so = Path(d)/'clock.so'
        engine = r.compile_engine(r.CLOCK/'clock.cpp',so)
        lib = ctypes.CDLL(str(so))
        lib.reset_meter.argtypes = [ctypes.c_int]
        lib.read_meter.argtypes = [ctypes.c_void_p]
        # 16 partial, tiny batches; each consumes one segment slot as on the real clock.
        pages = np.array([0,20_000,16]*16,'i4')
        cuts = np.arange(0,len(pages)+1,3)
        refs = np.ones_like(pages)
        widths = np.full_like(pages,3,dtype='u1')
        meta = np.array([[j,3,3,3*j,.100,0,0,0,0,j] for j in range(16)],dtype='f8')
        work = np.tile([.003,.040,.002,0.,.060,0.],(16,1))
        baseline = r.simulate(engine,lib,meta,work,pages,refs,widths,cuts,0)
        for expected, actual in zip(baseline,r.simulate(engine,lib,meta.copy(),work,pages,refs,widths,cuts,0)):
            np.testing.assert_array_equal(expected,actual)
        old_log, old_stats, old_meter = baseline
        m = meta.copy()
        m[0,4] += .050
        log,stats,meter = r.simulate(engine,lib,m,work,pages,refs,widths,cuts,0)
        np.testing.assert_allclose(log[0,4]-old_log[0,4],.050,atol=1e-10,rtol=0)
        assert np.isclose(stats[0]-old_stats[0],.050)
        assert old_meter[0]==meter[0]==48 and old_meter[7]==meter[7]==48*3*1024
        assert np.array_equal(log[:,[14,15,16,17]],old_log[:,[14,15,16,17]])
    print('PASS signed price, historical credit cap, exact zero delta, gate shift, unchanged request and scoring bill')


if __name__=='__main__':
    main()
