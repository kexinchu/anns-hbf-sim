"""Tiny deterministic SPI-free tests of the SQ-to-NAND-to-score path."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from replay import compile_clock, run_clock, sr


def test(lib):
    # Two of four reads share the same physical bank across blocks; the two
    # others share only a bank number (different die and channel respectively).
    pages = np.array([0, 16*64*256, 16*16, 1], dtype='u4')
    widths = np.array([4,2,1,3], dtype='u1')
    first = np.array([0,1,2,1], dtype='u4')
    commands = np.stack(((pages//16)*64+first*16, pages%16 + 16*widths), axis=1).astype('u4')
    refs = np.ones(4,'i4')
    meta = np.array([[0,4,4,0,.050,0.,0.,0.,0.,0]], dtype='f8')
    work = np.array([[.001,.005,.001,0.,.010,0.]], dtype='f8')
    end,release = [[4]], [[10*sr.US]]
    for mode in ('fifo','parallel'):
        result,banks = run_clock(lib,meta,work,commands,refs,widths,end,release,mode,grain=4,capacity=4)
        log,stats,meter,seen,*_ = result
        np.testing.assert_array_equal(seen,[[10*sr.US]*3])
        assert banks[0,0] == 10*sr.US
        assert stats[8] == 4 and stats[7] == 4 and log[0,15] == 4
        assert meter[2] == (20*sr.US if mode=='fifo' else 0)
        assert meter[3] == (1 if mode=='fifo' else 0)
        # The first completed data transfer is on channel 1, independent of channel 0's busy link.
        assert banks[0,3] == 30*sr.US + 3*(16_000+1_024)
    print('PASS cross-block same-bank collision, independent die and channel, SQ, NAND and ACK ticks, fixed-size scoring')


if __name__ == '__main__':
    with TemporaryDirectory(prefix='e032-bank-test-') as tmp:
        test(compile_clock(Path(tmp)))
