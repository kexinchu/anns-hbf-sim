"""Deterministic two-live-batch tests of slot lifetime, range checks, and ACK fan-out."""
import ctypes as C
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
E032 = HERE.parents[1] / "E032_ocp-bank-submit"
spec = importlib.util.spec_from_file_location("bank_replay", E032 / "code/replay.py")
bank_replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bank_replay)
sr = bank_replay.sr


def run(lib, rows, frontend_us, enabled, grain=None):
    nb = len(rows)
    grain = grain or max(map(len, rows))
    group_offsets=np.r_[0,np.cumsum([(len(r)+grain-1)//grain for r in rows],dtype='i4')]
    total_groups=int(group_offsets[-1])
    n = sum(map(len, rows))
    offsets = np.r_[0, np.cumsum(list(map(len, rows)))].astype('i4')
    commands = np.array([[(p//16)*64+first*16,(p%16)+16*width]
                         for batch in rows for p,first,width in batch], dtype='u4')
    widths = (commands[:,1]>>4).astype('u1')
    refs = np.ones(n, 'i4')
    meta = np.array([[k,len(r),len(r),offsets[k],frontend_us[k]/1000,0,0,0,0,group_offsets[k]]
                     for k,r in enumerate(rows)], dtype='f8')
    work = np.tile(np.array([0,.001,.001,0,.001,0]), (total_groups,1))
    ends = np.diff(offsets).astype('i4')
    gates = np.arange(nb+1, dtype='i4')
    delays = np.full(nb,sr.US,'i8')
    log, stats = np.zeros((total_groups,26),'f8'),np.zeros(10,'f8')
    seen = np.zeros((nb,3),'i8')
    score_rx,front_rx = np.zeros(total_groups,'i8'),np.zeros(nb,'i8')
    banks,usage,hits = (np.zeros((nb,4),'i8'),np.zeros((nb,10),'i8'),np.zeros((n,8),'i8'))
    lib.reset_meter(0)
    data = [meta,work,commands,refs,widths,log,stats,gates,ends,delays,seen,score_rx,front_rx,banks,usage,hits]
    assert lib.reuse_segmented(nb,grain,2*grain,2,int(enabled),*[a.ctypes.data for a in data],n)==total_groups
    count = usage[:,1:3].sum()
    assert n==int(stats[8])+count and stats[8]==usage[:,0].sum()
    assert usage[:,3:5].sum()==widths.sum()*1024
    if not enabled:
        old,old_banks = bank_replay.run_clock(lib,meta,work,commands,refs,widths,
                         [[int(x)] for x in ends],[[sr.US]]*nb,'fifo',grain=grain,capacity=2*grain)
        for left,right in zip((log,stats,seen,score_rx,front_rx,banks),
                              (old[0],old[1],old[3],old[4],old[5],old_banks),strict=True):
            np.testing.assert_array_equal(left,right)
    if count:
        root_rows = hits[:count]
        extended = [max(0,int(r[:,7].max()-r[0,5])) for key in np.unique(root_rows[:,2])
                    for r in [root_rows[root_rows[:,2]==key]]]
        assert sum(extended)==usage[:,6].sum()
        assert max(extended)==usage[:,7].max()
    return usage,hits[:count]


def test(lib):
    # First read completed before the second front opens; second read of batch
    # zero is still sensing in the SAME bank. Crop of returned row 0 is usable.
    source=[(0,0,4),(1024,0,1)]
    resident=[(0,1,2),(1024,1,1)]  # second descriptor is same page, uncovered
    for enabled in (False,True):
        usage,hits=run(lib,[source,resident],[25,2],enabled)
        if enabled:
            np.testing.assert_array_equal(usage[:,0],[2,1])
            np.testing.assert_array_equal(usage[1,1:3],[0,1])
            assert list(hits[0,:3])==[2,0,0] and hits[0,4]<hits[0,3]<hits[0,5]
        else:
            assert not len(hits)
    usage,hits=run(lib,[source,resident],[2,2],True)
    assert list(usage[1,1:3])==[1,0] and hits[0,3]<hits[0,4]
    usage,hits=run(lib,[source,resident],[80,2],True)
    assert not len(hits) and usage[:,0].sum()==4
    # The final row is covered by the actual broad root but not by the previous
    # reader's narrower range. C arrives after A's original release while B pins.
    usage,hits=run(lib,[[(0,0,4)],[(0,1,1),(1024,0,1)],[(0,3,1)]],[2,2,2],True)
    np.testing.assert_array_equal(hits[:,:3],[[1,0,0],[3,1,0]])
    assert hits[1,5]<hits[1,3]<hits[1,6] and usage[:,5].sum()==1
    assert usage[:,8].max()==1
    # Two owner slabs initially exhaust all destination credits. The source
    # reaches its normal release before the next batch can issue.
    two=[(1024*i,0,4) for i in range(4)]
    nxt=[(0,1,1)]
    u_now,h_now=run(lib,[two,nxt],[2,2],1,grain=2)
    u_gate,h_gate=run(lib,[two,nxt],[2,2],2,grain=2)
    assert not len(h_now) and u_now[:,0].sum()==5
    assert len(h_gate)==1 and h_gate[0,3]<h_gate[0,4]<=h_gate[0,5]<h_gate[0,7]
    assert u_gate[:,0].sum()==4 and u_gate[:,1].sum()==1
    extra=np.zeros(10,'i8')
    lib.reuse_extra(extra.ctypes.data)
    assert list(extra[:5])==[1,1,1,0,4] and extra[8]==1
    # A third full owner slab demands the last free physical page before the
    # consumer can take a slab ticket. Revoke the speculative pin, then reread.
    three=two+[(4096,0,4),(5120,0,4)]
    u,h=run(lib,[three,nxt],[2,2],2,grain=2)
    assert len(h)==0 and u[:,0].sum()==7
    lib.reuse_extra(extra.ctypes.data)
    assert list(extra[:5])==[1,1,0,1,4] and extra[6]==1 and extra[7]==u[:,6].sum()
    ev=np.zeros((1,7),'i8')
    lib.reuse_read_evictions(ev.ctypes.data)
    assert list(ev[0,:3])==[6,0,0] and np.all(np.diff(ev[0,3:])>=0)
    assert u[:,5].sum()==1 and u[:,8].max()==1
    print('PASS off equals E032, covered in-flight and resident, partial coverage, eviction, '
          'wider-root chain, two-slab pin transfer, last-reader slot time, early lookup and pressure revocation')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        lib=sr.compile_clock(Path(tmp), HERE/'reuse_clock.cpp')
        lib.reuse_segmented.argtypes=[C.c_int]*5+[C.c_void_p]*16+[C.c_int]
        lib.ocp_segmented.argtypes=[C.c_int]*4+[C.c_void_p]*14
        for f in (lib.reuse_extra,lib.reuse_read_evictions):
            f.argtypes=[C.c_void_p]
            f.restype=None
        test(lib)
