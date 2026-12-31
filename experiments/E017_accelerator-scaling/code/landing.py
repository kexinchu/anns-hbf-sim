"""Exact intervals occupied by the 3 TB/s receiver, lazy lookup per scored batch."""
import ctypes as ct
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,subprocess
import numpy as np
from media_cache import SOURCE,CLOCK,LAND,_tick
from scale import CFG,clock_fields

def compile_clock():
    text=SOURCE.read_text()
    for old,new in (
        ('const double* ready_ms) noexcept','const double* ready_ms, Tick* trace) noexcept'),
        ('sink = std::max(sink, now) + landing;','sink = std::max(sink, now) + landing; *trace++ = sink;')):
        assert text.count(old)==1
        text=text.replace(old,new)
    with TemporaryDirectory() as td:
        f=Path(td)/'ticks.cpp'
        f.write_text(text)
        so=f.with_suffix('.so')
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(f),'-o',str(so)],check=True)
        fn=ct.CDLL(str(so)).replay
        fn.restype=ct.c_double
        fn.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
        return fn

class Landings:
    def __init__(self,media):
        self.media=media
        self.run=compile_clock()
        self.nrows=self.npages=0
        self.reset()
    def reset(self):
        self.by_addr={}
        self.by_contents={}
    def get(self,ix,lo,n,gap):
        off=self.media._off[ix]+lo
        first=min(n,self.media._first[ix]) if gap else 0
        key=off,n,first,gap
        if key not in self.by_addr:
            arr=self.media.pages[off:off+n]
            sig=hashlib.sha256(arr).digest(),first,gap
            if sig not in self.by_contents:
                ready=np.zeros(n)
                if gap:ready[first:]=gap/CLOCK
                ticks=np.empty(n,'i8')
                self.nrows+=1
                self.npages+=n
                t=self.run(n,arr.ctypes.data,ready.ctypes.data,ticks.ctypes.data)
                assert np.isfinite(t) and _tick(t)==ticks[-1]
                assert np.all(np.diff(ticks)>=LAND)
                self.by_contents[sig]=ticks
            self.by_addr[key]=self.by_contents[sig]
        return self.by_addr[key]

def occupied(ticks,ms):
    # Full pages plus at most one partial receiver write before the endpoint.
    end=ms*CLOCK
    if end<=0:return 0.
    if end>=ticks[-1]:return len(ticks)*LAND/CLOCK
    n=ticks.searchsorted(end,side='right')
    return (n*LAND+max(0.,end-ticks[n]+LAND))/CLOCK

def exact_end(begin,free,busy,windows,land):
    if free>=busy or not windows or begin>=windows[-1][1]:return begin+free
    finish=begin+free
    for u,v,ix,lo,n,gap in windows:
        if u>=finish:break
        if v<=begin:continue
        ticks=land.get(ix,lo,n,gap)
        assert abs(ticks[-1]/CLOCK-(v-u))<1e-8
        offset=occupied(ticks,begin-u)
        # Finish = free finish + lost work (expressed in free ms).
        # If the root is inside this group, later groups cannot contribute.
        loss=1-free/busy
        limit=finish+loss*(len(ticks)*LAND/CLOCK-offset)
        if limit>=v:
            finish=limit
        else:
            a,b=finish,limit
            for _ in range(34):
                mid=(a+b)*.5
                if mid>=finish+loss*(occupied(ticks,mid-u)-offset):b=mid
                else:a=mid
            finish=(a+b)*.5
            break
    assert begin+free-1e-8<=finish<=begin+busy+1e-8
    return finish

def schedule(ids,projected,media,w,split,mode,land):
    """GPU FIFO with ready results first. HBF FIFO by batch as in E016."""
    n=len(ids)
    times=np.zeros((n,len(clock_fields)))
    windows=[]
    now=media_tail=0.
    send=done=0
    def issue(k):
        nonlocal media_tail
        ix=ids[k]
        t=times[k]
        if mode=='no_media':
            t[4]=t[5]=t[3]
            return
        start=max(media_tail,t[0] if mode=='oracle' else (t[2] if split and mode!='delay' else t[3]))
        gap=max(0.,t[3]-start) if split and mode not in ('oracle','delay') else 0.
        media_tail=start+media.time(ix,gap)
        t[4:6]=start,media_tail
        first,n=media._first[ix],media._n[ix]
        if split and gap>=media.A[ix]:
            windows.extend(((start,start+media.A[ix],ix,0,first,0),(start+gap,media_tail,ix,first,n-first,0)))
            t[11]=media.A[ix]+media.B[ix]
        else:
            windows.append((start,media_tail,ix,0,n,_tick(gap)))
            t[11]=media_tail-start
    if mode=='oracle':
        for k in range(min(w,n)):issue(k)
    while done<n:
        if done<send and (times[done,5]<=now or send==min(n,done+w)):
            t=times[done]
            first,second,post,free,busy=projected[ids[done],:5]
            t[8]=max(0.,t[5]-now)
            t[6]=max(now,t[5])
            # CQ precedes the distance kernel, the merge/return follows it.
            start=t[6]+projected[ids[done],13]
            while windows and windows[0][1]<=start:windows.pop(0)
            end=exact_end(start,free,busy,windows,land)
            t[9]=max(0.,end-start-free)
            t[10]=end-start
            now=end+projected[ids[done],14]
            t[7]=now
            if done+w<n:
                times[done+w,0]=now
                if mode=='oracle':issue(done+w)
            done+=1
        else:
            assert send<min(n,done+w)
            first,second=projected[ids[send],:2]
            t=times[send];t[1]=now
            now+=first+CFG['window_us']*.001*(w>1)
            t[2]=now
            now+=second
            t[3]=now
            if mode!='oracle':issue(send)
            send+=1
    assert (times[:,6]+1e-10>=times[:,5]).all() and (times[:,1]+1e-10>=times[:,0]).all()
    return times
