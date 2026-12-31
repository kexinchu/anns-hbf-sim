"""Differential check of E033's actual controller vs a Python priority queue, small inputs."""
from collections import defaultdict, deque
import ctypes as ct
from heapq import heappop, heappush
from pathlib import Path
import subprocess
import tempfile

from audit import np, E, V

CPP = r"""
#include "controller.hpp"
extern "C" void invoke(int n, int threshold, int hold, int nd,
    int64_t* input, uint32_t *counts, int64_t *carry, int64_t* history,
    int64_t* outputs, int64_t* info) {
    Controller io(counts,threshold,int64_t(hold)*3000000,nd,history,carry);
    int remaining=n;
    int64_t now=0;
    auto drain=[&]{
        now=io.next_time();
        assert(now < INT64_MAX);
        auto tag=io.step();
        if(tag>=0){outputs[tag]=now; remaining--;}
    };
    for(int i=0;i<n;++i){
        int64_t* r=input+3*i;
        while(io.next_time()<=r[0])drain();
        io.submit(r[0],r[1],i,r[2]);
    }
    while(remaining>0)drain();
    io.finish(now,info);
}
"""


def independent(inputs, counts, x, usd, dies, carry):
    # Each sensed physical block is unique to one read unit. Record requests
    # by issue index, and order completion ties by stage and then insertion.
    n = len(inputs)
    heap = []
    release_seq = 0
    def push(t,stage,k):
        nonlocal release_seq
        release_seq += 1
        heappush(heap,(t,stage,k if stage==1 else release_seq,k))
    media = defaultdict(deque)
    tx = defaultdict(deque)
    stalled = defaultdict(deque)
    active = [0]*dies
    closing = defaultdict(list)
    locked = set()
    events = []
    ack = np.zeros(n,'i8')
    carry = list(map(int,carry))
    addr = inputs[:,1].tolist()
    width = inputs[:,2].tolist()
    sink = now = blocked = 0

    for d,until in enumerate(carry):
        if until:
            locked.add(d)
            push(until,1,d)
    def start(t,tag):
        nonlocal blocked
        d = addr[tag]%20000%dies
        if d in locked:
            stalled[d].append(tag)
            blocked += 1
            return
        assert not closing[d]
        active[d] += 1
        push(t+60000000,0,tag)
    for k,t in enumerate(inputs[:,0]):push(int(t),4,k)
    left=n
    while left:
        now,stage,seq,k=heappop(heap)
        if stage==1:
            assert k in locked and not closing[k] and active[k]==0 and now==carry[k]
            locked.remove(k)
            carry[k]=0
            while stalled[k]:start(now,stalled[k].popleft())
            continue
        page=addr[k]; bank=page%20000; d=bank%dies; c=bank%16
        if stage==4:
            if not media[bank]:start(now,k)
            media[bank].append(k)
        elif stage==0:
            assert media[bank].popleft()==k
            active[d]-=1
            block=bank+20000*((page//20000)//256)
            counts[block]+=1
            if x and counts[block]==x:
                counts[block]=0
                locked.add(d)
                closing[d].append(len(events))
                events.append([now,d,block,page,k,active[d]])
            if closing[d] and not active[d]:
                until=now
                for ix in closing[d]:
                    events[ix].extend((until,until+usd*3000000))
                    until+=usd*3000000
                closing[d].clear()
                carry[d]=until
                push(until,1,d)
            if media[bank]:start(now,media[bank][0])
            if not tx[c]:push(now+width[k]*16000,2,k)
            tx[c].append(k)
        elif stage==2:
            assert tx[c].popleft()==k
            if tx[c]:
                tag=tx[c][0]
                push(now+width[tag]*16000,2,tag)
            sink=max(now,sink)+width[k]*1024
            push(sink,3,k)
        else:
            assert stage==3 and not ack[k]
            ack[k]=now
            left-=1
    return ack,np.array(events,'i8').reshape(-1,8),counts,np.maximum(0,np.array(carry)-now),[len(events),n,blocked,now]


def exercise(lib):
    total = dict(cases=0, acks=0, events=0, deferred_heads=0, pending_dies=0, multi_trigger=0)
    rng=np.random.default_rng(75111)
    for trial in range(120):
        x=[0,1,2,3,7][trial%5]
        us=[3,100,1000,52600][trial//5%4]
        nd=[16,64,20000][trial//20%3]
        n=128
        units=np.array([0,1,16,32,64,128,192,256,510,19999],dtype='i8')
        inputs=np.column_stack((
            np.sort(rng.integers(0,201,n))*3000000,
            rng.choice(units,n)+rng.choice([0,1,4,255,256,257],n)*20000,
            rng.integers(1,5,n))).astype('i8')
        inputs[:6,0]=0
        inputs[:6,1]=[0,64,128,16,20000,1]
        counts=rng.integers(0,max(x,1),40000,dtype='u4')
        if x:counts[[0,64,128]]=x-1
        carry=np.zeros(nd,'i8')
        if trial>=60:carry[0]=25*3000000
        history=np.zeros((n,8),'i8');outputs=np.zeros(n,'i8');info=np.zeros(4,'i8')
        expected=independent(inputs,counts.copy(),x,us,nd,carry.copy())
        lib.invoke(n,x,us,nd,*[a.ctypes.data for a in (inputs,counts,carry,history,outputs,info)])
        for got,want in zip((outputs,history[:info[0]],counts,carry,info),expected):
            np.testing.assert_array_equal(got,want)
        total['cases']+=1
        total['acks']+=n
        total['events']+=int(info[0])
        total['deferred_heads']+=int(info[2])
        total['pending_dies']+=np.count_nonzero(carry)
        total['multi_trigger']+=np.count_nonzero(history[:info[0],6]-history[:info[0],0]>=60000000)
    print('PASS independent heap, direct event timestamps, ACKs, counters, residual writes',total)


if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=V,prefix='audit-') as td:
        so=Path(td)/'audit.so'
        subprocess.run(['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-I'+str(E/'code'),'-fPIC','-shared',
                        '-o',str(so),'-x','c++','-'],input=CPP,text=True,check=True)
        lib=ct.CDLL(str(so.resolve()))
        lib.invoke.argtypes=[ct.c_int]*4+[ct.c_void_p]*6
        lib.invoke.restype=None
        exercise(lib)
