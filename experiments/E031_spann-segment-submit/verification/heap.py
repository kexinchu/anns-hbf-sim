"""Independent E020 heap replay for GPU-published prefixes with E030 slab lifetime."""
import ctypes as ct
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT/'experiments'
HERE = Path(__file__).resolve().parent
H = 3_000_000_000
SLAB = 524288


def ticks(ms):
    return np.rint(np.asarray(ms)*H).astype('i8')


def close_ticks(ms, value, tol=2):
    assert np.max(np.abs(ticks(ms)-value))<=tol


def compile_heap(scratch):
    so = Path(scratch)/'prefix_ref.so'
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(HERE/'prefix_heap.cpp'),'-o',str(so)],check=True)
    fn=ct.CDLL(str(so)).check_prefix
    p=ct.c_void_p
    fn.argtypes=[ct.c_int,p,ct.c_int,p,p,p,p,p,ct.c_int,p,p,p,p,p]
    fn.restype=None
    return fn


def inputs(rep):
    src=EXP/'E025_shared-page/results/gpu-001/raw'
    with np.load(src/'trace.npz') as z:
        cuts=z['cuts'][16*rep:16*rep+17]
    ranges=slice(cuts[0],cuts[-1])
    pg=np.memmap(src/'old.pages.i32','<i4','r')[ranges]
    r=np.memmap(src/'refs.u16','<u2','r')[ranges].astype('i4')
    m=np.memmap(src/'masks.u8','u1','r')[ranges]
    width=np.array([0]+[i.bit_length()-(i&-i).bit_length()+1 for i in range(1,16)],'u1')[m]
    assert np.all((1<=width)&(width<=4))
    return (cuts-cuts[0]).astype('i4'),pg,r,width


def replay_heap(fn, data, meta, log, st, gates, score_rx, front_rx):
    cuts,pg,refs,width=data
    order=np.vstack([log[log[:,0]==i] for i in meta[:,0]])
    assert np.array_equal(order[:,1],np.tile([0,1],16))
    slab_batch=np.arange(32,dtype='i4')//2
    slab_ends=np.empty(33,'i4')
    slab_ends[::2]=cuts
    slab_ends[1::2]=cuts[:-1]+SLAB
    segment_ends=[0]
    events=[]
    ready=[]
    issued=[]
    # 'gates' is in ordinal order: one batch's prefix is published before the
    # next batch's, while outstanding returns and scoring may span batches.
    for slot,rr in enumerate(gates):
        j=int(rr['batch'])%16
        end=int(cuts[j])+int(rr['end_page'])
        assert int(cuts[j])+int(rr['start_page'])==segment_ends[-1]
        segment_ends.append(end)
        gate=int(rr['ready_tick'])
        events.append((gate,0,slot))
        ready.append(gate)
        issued.append([int(rr['first_issue_tick']),int(rr['last_issue_tick'])])
    for b,group in enumerate(order[::2]):
        start=int(ticks(group[3]))
        events.extend([(start,4,b),(start+int(np.floor(meta[b,4]*H+.5)),5,b)])
    for s,g in enumerate(order):
        for kind,col in ((1,8),(2,9),(3,10)):
            events.append((int(ticks(g[col])),kind,s))
    events=np.array(sorted(events),dtype='i8')
    segment_ends=np.asarray(segment_ends,dtype='i4')
    emitted=np.zeros((len(gates),6),'i8')
    score=np.zeros((32,8),'i8')
    stats=np.zeros(10,'i8')
    front=np.zeros((16,2),'i8')
    addr=lambda x:x.ctypes.data
    fn(len(gates),addr(segment_ends),32,addr(slab_ends),addr(slab_batch),addr(pg),addr(refs),addr(width),
       len(events),addr(events),addr(emitted),addr(score),addr(stats),addr(front))
    np.testing.assert_array_equal(emitted[:,:2],issued)
    np.testing.assert_array_equal(emitted[:,4],ready)
    np.testing.assert_array_equal(emitted[:,5],np.diff(segment_ends))
    np.testing.assert_array_equal(score[::2,0],ticks(order[::2,5]))
    np.testing.assert_array_equal(score[:,1],ticks(order[:,6]))
    np.testing.assert_array_equal(score[:,2:6],order[:,[25,13,24,15]].astype('i8'))
    for i,row in enumerate(order):
        where=np.flatnonzero(np.all(log[:,0:2]==row[0:2],axis=1))
        assert len(where)==1 and score_rx[where[0]]==score[i,7]-score[i,6]
    expected_penalty=np.floor(.5+(1-ticks(order[:,16])/ticks(order[:,17]))*(score[:,7]-score[:,6])).astype('i8')
    close_ticks(order[:,12],expected_penalty)
    np.testing.assert_array_equal(front[:,1]-front[:,0],front_rx)
    np.testing.assert_array_equal(stats[6:9],st[6:9])
    time_cols=[0,1,2,3,4,5,9]
    np.testing.assert_allclose(stats[time_cols],st[time_cols]*H,rtol=4e-14,atol=2)
    return dict(pages=int(stats[8]),gates=len(gates),scoring_slabs=32,
                returned_bytes=int(stats[9]),front_overlap_sink_bytes=int(front_rx.sum()))
