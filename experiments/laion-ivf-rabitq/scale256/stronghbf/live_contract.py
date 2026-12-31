"""Check that live GPU-stage callbacks preserve the timestamp replay's ordering and timing."""
import ctypes as C
from pathlib import Path

import numpy as np

from replay import Measures, arrivals, invoke, trace

Callback = C.CFUNCTYPE(C.c_int64,C.c_int,C.c_int,C.c_int,C.c_int)


def check():
    b,workers=4,4
    d=trace(b)
    stamp,rows=arrivals(b,620,7017,.6)
    trim=int(stamp[len(rows)//5-1,-1])
    ready=np.ascontiguousarray(stamp[:,-1])
    f=C.CDLL(str(Path("build/qd30/live.so").resolve())).simulate_live
    f.restype=C.c_int
    f.argtypes=[C.c_void_p]*5+[C.c_int]*5+[C.c_void_p]*3+[C.c_int64,C.POINTER(Measures),Callback]
    stages=d["gpu"]
    reads=[d[k].ctypes.data for k in ("code_pages","code_offsets","raw_pages","raw_offsets")]
    def request(qd,mode,callback):
        out=np.full(len(rows),-1,dtype="int64")
        m=Measures()
        # An actual stage callback does not need an offline service-time array.
        rc=f(None,*reads,len(rows),workers,qd,mode,0,ready.ctypes.data,rows.ctypes.data,
             out.ctypes.data,trim,C.byref(m),callback)
        return rc,out,m
    for qd in (8,256):
        for mode in (0,1,2,3):
            calls=[]
            @Callback
            def replay_time(slot,batch,row,step):
                calls.append((slot,batch,row,step))
                return int(stages[row,step])
            rc,out,m=request(qd,mode,replay_time)
            original,counters=invoke(d,stamp,rows,qd,workers,mode,False,trim)
            assert rc==0 and np.array_equal(out,original) and bytes(m)==bytes(counters)
            assert len(calls)==3*len(rows)
            for i,row in enumerate(rows):
                entries=[e for e in calls if e[1]==i]
                assert [e[3] for e in entries]==[0,1,2]
                assert all(e[2]==row and e[0]==entries[0][0] and 0<=e[0]<workers for e in entries)
    seen=[]
    @Callback
    def abort(slot,batch,row,step):
        seen.append(step)
        return -1 if len(seen)==7 else 10
    assert request(8,0,abort)[0]==3 and len(seen)==7
    assert request(8,0,Callback())[0]==2
    print(f"Eight QD/policy cells matched every completion and resource counter; {len(rows)} batches per cell. Abort and null callback passed.")


if __name__=="__main__":
    check()
