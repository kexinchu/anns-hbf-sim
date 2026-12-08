"""Uncalibrated L3/P3 range-level discrete-event model, NOT an AXI/OCP simulator.
Time is integer ps. Payload is supplied separately by the caller after visibility.
A completion says data reached charged GPU destination/staging, not GPU consumed it.
"""
from dataclasses import dataclass, asdict
from collections import deque, Counter
import heapq, json, math, hashlib

PS=10**12
PAGE=4096
@dataclass(frozen=True)
class Config:
    mode:str='P3'
    link_bytes_s:int=3_000_000_000_000
    core_bytes_s:int=3_000_000_000_000
    local_write_bytes_s:int=3_000_000_000_000
    sense_ps:int=3_000_000
    channels:int=16
    dies_per_channel:int=4
    banks_per_die:int=16
    receiver_bytes:int=64*1024**2
    replacement:str='fifo'
    sense_core_overlap:bool=False
    trace_limit:int=100000
    def __post_init__(self):
        if self.mode not in ('L3','P3') or self.replacement not in ('fifo','lru'):raise ValueError('invalid mode/policy')
        for k in ('link_bytes_s','core_bytes_s','local_write_bytes_s','channels','dies_per_channel','banks_per_die','receiver_bytes'):
            if getattr(self,k)<=0:raise ValueError('nonpositive '+k)
        if self.receiver_bytes<PAGE or self.sense_ps<0:raise ValueError('invalid capacity/sense')
    @property
    def banks(self):return self.channels*self.dies_per_channel*self.banks_per_die

def ticks(nbytes, rate):return (nbytes*PS+rate-1)//rate

def decode_page(page,cfg):
    """4KiB channel interleave; channel-local DLU low fields [die][bank].
    This is the explicit EventLab ReferenceAddressLayout/round-robin mapping,
    not arbitrary low *byte* bits or a vendor's physical FTL map.
    """
    channel=page%cfg.channels;local=page//cfg.channels
    bank=local%cfg.banks_per_die;die=(local//cfg.banks_per_die)%cfg.dies_per_channel
    flat=(channel*cfg.dies_per_channel+die)*cfg.banks_per_die+bank
    return channel,die,bank,flat

class HBFModel:
    def __init__(self,config=None,trace_sink=None):
        self.cfg=config or Config();self.now_ps=0;self.events=[];self.serial=0;self.next_id=0
        self.requests={};self.buffers=[[] for _ in range(self.cfg.banks)]
        self.bank_busy=[False]*self.cfg.banks;self.bank_wait=[deque() for _ in range(self.cfg.banks)]
        self.core_wait=[deque() for _ in range(self.cfg.channels)];self.core_busy=[False]*self.cfg.channels
        self.link_wait=deque();self.link_busy=False;self.local_wait=deque();self.local_busy=False
        self.ready=deque();self.rx_used=0;self.max_rx=0;self.counters=Counter();self.trace=[];self.trace_sink=trace_sink
    def _log(self,event,**v):
        row=dict(event=event,t_ps=self.now_ps,**v);self.counters['event_'+event]+=1
        if len(self.trace)<self.cfg.trace_limit:self.trace.append(row)
        else:self.counters['trace_rows_not_in_memory']+=1
        if self.trace_sink:self.trace_sink(row)
    def _schedule(self,t,fn,*args):
        if t<self.now_ps:raise ValueError('event before current clock')
        self.serial+=1;heapq.heappush(self.events,(int(t),self.serial,fn,args))
    def advance_to(self,t):
        if t<self.now_ps:raise ValueError('time reversal')
        while self.events and self.events[0][0]<=t:
            at,_,fn,args=heapq.heappop(self.events);self.now_ps=at;fn(*args)
        self.now_ps=int(t)
    def submit_ranges(self,ranges,at_ps=None,parent_ids=(),known_at_ps=None,parent_barriers=()):
        at=self.now_ps if at_ps is None else int(at_ps)
        if at<self.now_ps:raise ValueError('submission in past')
        known=at if known_at_ps is None else int(known_at_ps)
        if known<0 or known>at:raise ValueError('invalid address knowledge time')
        for p in parent_barriers:
            if int(p['completed_ps'])>known:raise ValueError('barrier parent not visible at knowledge time')
        for parent in parent_ids:
            r=self.requests[parent]
            if r.get('visible_ps',known+1)>known:raise ValueError('parent not visible at knowledge time')
        ids=[]
        for address,nbytes in ranges:
            address=int(address);nbytes=int(nbytes)
            if address<0 or nbytes<=0:raise ValueError('invalid range')
            while nbytes:
                page=address//PAGE;n=min(nbytes,PAGE-address%PAGE)
                lo=address//64*64;hi=((address+n+63)//64)*64;wire=hi-lo
                self.next_id+=1;i=self.next_id
                r=dict(id=i,address=address,bytes=n,aligned_address=lo,wire_bytes=wire,page=page,known_ps=known,submit_ps=at,parent_ids=list(parent_ids),parent_barrier_completion_ps=[int(p['completed_ps']) for p in parent_barriers])
                self.requests[i]=r;ids.append(i);self._schedule(at,self._arrival,i)
                address+=n;nbytes-=n
        return ids
    def _arrival(self,i):
        r=self.requests[i];self.counters['logical_bytes']+=r['bytes'];self.counters['delivery_bytes']+=r['wire_bytes']
        self._log('request',**r)
        if self.cfg.mode=='L3':self.link_wait.append((i,None));self._start_link();return
        ch,die,bank,b=decode_page(r['page'],self.cfg);r.update(channel=ch,die=die,bank=bank,flat_bank=b)
        self.bank_wait[b].append(i);self._dispatch(b)
    def _dispatch(self,b):
        q=self.bank_wait[b]
        while q:
            i=q[0];r=self.requests[i];slot=next((s for s in self.buffers[b] if s['page']==r['page']),None)
            if slot is not None:
                q.popleft();slot['refs']+=1
                if self.cfg.replacement=='lru':slot['used']=self.serial;self.serial+=1
                if slot['ready']:
                    self.counters['buffer_hits']+=1;self._log('buffer_hit',id=i,page=r['page'],flat_bank=b)
                    self.link_wait.append((i,slot));self._start_link()
                else:
                    self.counters['inflight_merges']+=1;slot['waiters'].append(i);self._log('inflight_merge',id=i,page=r['page'],flat_bank=b)
                continue
            if self.bank_busy[b]:return
            free=[s for s in self.buffers[b] if s['ready'] and s['refs']==0]
            if len(self.buffers[b])==2:
                if not free:return
                victim=min(free,key=lambda s:s['used'] if self.cfg.replacement=='lru' else s['born'])
                self.buffers[b].remove(victim);self._log('evict',page=victim['page'],flat_bank=b)
            q.popleft();self.serial+=1
            slot=dict(page=r['page'],flat_bank=b,channel=r['channel'],ready=False,refs=1,waiters=[i],born=self.serial,used=self.serial)
            self.buffers[b].append(slot);self.bank_busy[b]=True
            self.counters['sense_pages']+=1;self.counters['sense_bytes']+=PAGE
            self._log('sense_start',id=i,page=r['page'],flat_bank=b)
            self._schedule(self.now_ps+self.cfg.sense_ps,self._sense_done,slot)
            # Continue only for same-page followers, not another cold sense.
    def _sense_done(self,s):
        self._log('sense_done',page=s['page'],flat_bank=s['flat_bank'])
        if self.cfg.sense_core_overlap:self.bank_busy[s['flat_bank']]=False
        self.core_wait[s['channel']].append(s);self._start_core(s['channel'])
        if self.cfg.sense_core_overlap:self._dispatch(s['flat_bank'])
    def _start_core(self,ch):
        if self.core_busy[ch] or not self.core_wait[ch]:return
        s=self.core_wait[ch].popleft();self.core_busy[ch]=True
        dur=ticks(PAGE*self.cfg.channels,self.cfg.core_bytes_s)
        self._log('core_start',page=s['page'],channel=ch,bytes=PAGE,end_ps=self.now_ps+dur)
        self._schedule(self.now_ps+dur,self._core_done,s)
    def _core_done(self,s):
        ch=s['channel'];self.core_busy[ch]=False;s['ready']=True
        self._log('core_done',page=s['page'],channel=ch)
        if not self.cfg.sense_core_overlap:self.bank_busy[s['flat_bank']]=False
        for i in s['waiters']:self.link_wait.append((i,s))
        s['waiters']=[];self._start_link();self._start_core(ch);self._dispatch(s['flat_bank'])
    def _start_link(self):
        if self.link_busy or not self.link_wait:return
        i,s=self.link_wait[0];r=self.requests[i];n=r['wire_bytes']
        if self.rx_used+n>self.cfg.receiver_bytes:
            self.counters['receiver_block_events']+=1;return
        self.link_wait.popleft();self.rx_used+=n;self.max_rx=max(self.max_rx,self.rx_used);self.link_busy=True
        dur=ticks(n,self.cfg.link_bytes_s);self._log('link_start',id=i,bytes=n,end_ps=self.now_ps+dur,rx_used=self.rx_used)
        self._schedule(self.now_ps+dur,self._link_done,i,s)
    def _link_done(self,i,s):
        self.link_busy=False;self._log('link_done',id=i)
        if s is not None:s['refs']-=1;self._dispatch(s['flat_bank'])
        self.local_wait.append(i);self._start_local();self._start_link()
    def _start_local(self):
        if self.local_busy or not self.local_wait:return
        i=self.local_wait.popleft();self.local_busy=True;r=self.requests[i]
        dur=ticks(r['wire_bytes'],self.cfg.local_write_bytes_s)
        self._log('local_write_start',id=i,bytes=r['wire_bytes'],end_ps=self.now_ps+dur)
        self._schedule(self.now_ps+dur,self._visible,i)
    def _visible(self,i):
        self.local_busy=False;r=self.requests[i];r['visible_ps']=self.now_ps;self.ready.append(i)
        self._log('visible',id=i);self._start_local()
    def next_ready(self):
        while not self.ready:
            if not self.events:raise RuntimeError('no progress: caller must release receiver tokens or submit legal work')
            at,_,fn,args=heapq.heappop(self.events);self.now_ps=at;fn(*args)
        return dict(self.requests[self.ready.popleft()])
    def release(self,token,at_ps=None):
        i=token if isinstance(token,int) else token['id'];r=self.requests[i]
        at=self.now_ps if at_ps is None else int(at_ps)
        if 'visible_ps' not in r or at<r['visible_ps'] or r.get('released'):raise ValueError('release before visible or double release')
        if at<self.now_ps:raise ValueError('release in past')
        self.advance_to(at);r['released']=True;r['release_ps']=at;self.rx_used-=r['wire_bytes']
        self._log('release',id=i,rx_used=self.rx_used);self._start_link()
    def read_ranges(self,ranges,at_ps=None,destination_capacity_bytes=None,parent_ids=(),known_at_ps=None,parent_barriers=(),compact=False):
        """Blocking range barrier. Visible data retained in separately CHARGED destination.
        Receiver slot release means local copy complete, NOT implicit GPU consumption.
        If data cannot all fit destination, caller must tile and compute explicitly.
        """
        if self.rx_used or self.ready or self.events:raise ValueError('barrier requires drained model; use low-level API for concurrency')
        ranges=list(ranges);required=0
        for address,nbytes in ranges:
            address=int(address);nbytes=int(nbytes)
            if address<0 or nbytes<=0:raise ValueError('invalid range')
            # Alignment does not cross 4 KiB because 4096 is divisible by 64.
            required+=((address+nbytes+63)//64-address//64)*64
        if destination_capacity_bytes is None or required>destination_capacity_bytes:
            raise ValueError('declare enough charged destination capacity, or explicitly tile the stage')
        before=self.counters.copy();ids=self.submit_ranges(ranges,at_ps,parent_ids,known_at_ps,parent_barriers)
        if not ids:self.advance_to(self.now_ps if at_ps is None else at_ps)
        out=[];digest=hashlib.sha256()
        for _ in ids:
            t=self.next_ready();digest.update(('%d:%d:%d;'%(t['address'],t['bytes'],t['wire_bytes'])).encode())
            if not compact:out.append(t)
            self.release(t)
            if compact:del self.requests[t['id']]
        return dict(completed_ps=self.now_ps,segments=out,request_ids=[] if compact else ids,
                    segment_count=len(ids),completion_order_address_sha256=digest.hexdigest(),compacted=compact,delivery_bytes=required,
                    counters=dict(self.counters-before),receiver_peak_bytes=self.max_rx,
                    scope='abstract range-level conditional model, not full AXI/OCP or hardware prediction')
    read_barrier=read_ranges
    def summary(self):
        return dict(config=asdict(self.cfg),now_ps=self.now_ps,counters=dict(self.counters),receiver_used=self.rx_used,
                    receiver_peak_bytes=self.max_rx,performance_ready=False,hardware_calibrated=False,
                    mapping='4KiB global stripe: channel first; local DLU bank then die; remaining bits row',
                    unsupported=['wire/flit/AXI-ID and command frontend timing','ECC/fault/write/refresh/FTL','hardware-calibrated GPU-HBF path'])
