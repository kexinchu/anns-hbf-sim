"""Confirm differing current bytes cannot accidentally satisfy a retained-slot hit."""
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

import scores as s


def check(lib):
    expected = np.arange(4*512,dtype='f2').reshape(4,512)
    backing = expected.view('u1').ravel().copy()
    layout = np.arange(4,dtype='i4')
    sq = np.array([[16,3<<4]],'<u4')  # Return lanes 1–3 of page zero.
    source_slots = np.array([-1,1024,-1,3072],'i8')
    held, gaps = s.store_returns(np.array([0]),sq,source_slots,backing,expected.view('u1').reshape(4,1024),layout)
    assert gaps == 1
    np.testing.assert_array_equal(held[0,1:],expected.view('u1').reshape(4,1024)[1:])
    assert np.all(held[0,0] == 255)
    # Fresh batch vectors are deliberately wrong; lookup must use producer bytes.
    fresh = np.zeros(4096,'u1')
    image = np.r_[fresh, held.ravel()]
    slots, miss = s.bind_slots(np.array([-1,-1,2048,-1],'i8'),np.array([0]),np.array([0]),
                               np.array([2]),np.array([1]),len(fresh))
    assert slots.tolist() == [-1,-1,6144,-1] and not miss.any()
    args = dict(lib=lib, page_slot=np.array([0],'i4'), phys=np.array([2],'i4'), ends=np.array([0,1]),
                queries=np.zeros((1,512),'f4'), ext=np.array([4],'i4'), seed=np.array([[0]],'u8'))
    got,_ = s.score_batch(image=image,slots=slots,**args)
    ref,_ = s.score_batch(image=backing,slots=np.array([-1,-1,2048,-1],'i8'),**args)
    np.testing.assert_array_equal(got,ref)
    assert got[0] != 0
    print('PASS retained FP16 data, gap materialization, unrequested lane poison, current-batch hit bytes ignored')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        check(s.fixture.lib_in(Path(tmp)))
