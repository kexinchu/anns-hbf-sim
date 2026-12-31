"""Independent policy scheduler for E016. Uses reviewed T035 clock plus heap spot checks."""
from collections import deque
from heapq import heappush,heappop
from pathlib import Path
import ctypes
import math
import subprocess
import tempfile
import numpy as np
from check_gpu import E,CFG

F=3_000_000_000


def heap_media(pages,cut,delta):
    # A regular binary heap, explicit completion of each landing. Release
    # reservations for the next FIFO page use these completions, never the
    # start of transfer. Bank reservations are in issuance order.
    q=[]
    next_page=0
    memory=[0]*20000
    channels=[0]*16
    sink=0
    def send(t):
        nonlocal next_page
        page=int(pages[next_page])
        if next_page>=cut:
            t=max(t,delta)
        bank=page%20000
        memory[bank]=max(memory[bank],t)+60_000_000
        heappush(q,(memory[bank],page%16))
        next_page+=1
    for _ in range(min(20_000,len(pages))):
        send(0)
    while q:
        t,ch=heappop(q)
        if ch<16:
            channels[ch]=max(t,channels[ch])+64_000
            heappush(q,(channels[ch],16))
        elif ch==16:
            sink=max(t,sink)+4096
            heappush(q,(sink,17))
        elif next_page<len(pages):
            send(t)
    return sink/F


class Clock:
    def __init__(self,pages,data):
        self.p=pages
        self.d=data
        self.cache={}
        self.seen=set()
        self.submit=0
        self.heap_pages=0
        with tempfile.TemporaryDirectory(dir=E/"verification") as folder:
            dst=Path(folder)/"test.so"
            subprocess.run(["g++","-std=c++17","-shared","-O3","-fPIC",str(E/"code/media.cpp"),"-o",str(dst)],check=True)
            self.fn=ctypes.CDLL(str(dst)).replay
            self.fn.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
            self.fn.restype=ctypes.c_double

    def wait(self,i,gap,kind):
        lo,n,cut=(int(self.d[k][i]) for k in ("offset","n","first"))
        ticks=math.floor(gap*F+.5)
        key=(int(i),ticks)
        if key in self.cache:
            return self.cache[key]
        p=self.p[lo:lo+n]
        release=np.zeros(n,dtype=np.float64)
        release[cut:]=ticks/F
        value=self.fn(n,p.ctypes.data,release.ctypes.data)
        assert np.isfinite(value)
        label=(kind,int(self.d["b"][i]))
        if label not in self.seen and kind in ("bulk","early","delay") and label[1] in (1,4,16,32):
            assert heap_media(p,cut,ticks)==value
            self.seen.add(label)
            self.heap_pages+=n
        self.submit+=n
        self.cache[key]=value
        return value


def schedule(index,clock,kind,w):
    d=clock.d
    result=np.zeros((2,index.shape[1],9))
    charge=.01 if w>1 else 0.
    for ix,t in zip(index,result):
        unissued=deque(range(w))
        active=deque()
        gpu=channel=0.
        # At each decision boundary, retire the oldest item when possible.
        # Posting is indivisible on the GPU, even if it triggers two doorbells.
        while unissued or active:
            if active and (not unissued or t[active[0],5]<=gpu):
                j=active.popleft()
                i=ix[j]
                t[j,8]=max(0.,t[j,5]-gpu)
                gpu=max(gpu,t[j,5])
                t[j,6]=gpu
                gpu+=d["cq"][i]+d["score"][i]*(.5 if kind=="half_score" else 1.)
                t[j,7]=gpu
                if j+w<len(t):
                    t[j+w,0]=gpu
                    unissued.append(j+w)
                continue
            j=unissued.popleft()
            i=ix[j]
            active.append(j)
            assert gpu+1.e-9>=t[j,0]
            t[j,1]=gpu
            gpu+=charge
            first=gpu+sum(d[c][i] for c in ("route1","map1","sq1"))
            gpu=first+sum(d[c][i] for c in ("route2","map2","sq2"))
            t[j,2:4]=first,gpu
            if kind=="oracle":
                release=t[j,0]
            elif kind=="early":
                release=first
            else:
                release=gpu
            start=max(release,channel)
            gap=max(0.,gpu-start) if kind=="early" else 0.
            channel=start+clock.wait(i,gap,kind)
            t[j,4:6]=start,channel
        assert np.all(np.diff(t[:,7])>0)
        assert np.array_equal(t[w:,0],t[:-w,7])
        assert np.all(t[1:,4]>=t[:-1,5])
        assert np.all(t[:,6]>=t[:,5]) and np.all(t[:,6]>=t[:,3])
    return result
