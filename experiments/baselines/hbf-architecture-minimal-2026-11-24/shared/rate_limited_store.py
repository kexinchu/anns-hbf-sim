"""Executed visibility intervention, NOT an HBF bandwidth model.

All physical host copies/H2D operations still occur. Already supplied data may
not be consumed before the configured byte-rate deadline. The existing finite
staging slots remain occupied until their normal GPU consumption events.
"""
import time,math

class _VisibleQueue:
    def __init__(self,queue,origin_ns,bytes_per_second):
        self.queue=queue;self.origin_ns=origin_ns;self.rate=bytes_per_second;self.bytes=0;self.link_end_ns=origin_ns
    def put(self,*args,**kwargs):return self.queue.put(*args,**kwargs)
    def get(self,*args,**kwargs):
        item=self.queue.get(*args,**kwargs)
        if item is None:return None
        slot,pages,copy_begin,copy_end,log=item
        self.bytes+=len(pages)*4096
        # No service credit accumulates before a real staging slot was acquired
        # and its chunk submitted. Already issued chunks may complete while
        # the GPU consumes an earlier chunk, exactly within the finite slots.
        ready_ns=log['copy_submit_ns']
        link_begin=max(self.link_end_ns,ready_ns)
        deadline=link_begin+math.ceil(len(pages)*4096/self.rate*1e9)
        self.link_end_ns=deadline
        before=time.perf_counter_ns()
        while time.perf_counter_ns()<deadline:
            time.sleep(max(0,(deadline-time.perf_counter_ns())/1e9))
        granted=time.perf_counter_ns()
        log.update(visible_rate_cap_bytes_per_second=self.rate,visible_cumulative_bytes=self.bytes,virtual_link_ready_ns=ready_ns,virtual_link_begin_ns=link_begin,virtual_link_end_ns=deadline,visible_not_before_ns=deadline,visible_granted_host_ns=granted,gate_wait_host_ns=granted-before)
        return item

class VisibleRateStore:
    def __init__(self,store,bytes_per_second):
        assert bytes_per_second>0
        self.store=store;self.rate=float(bytes_per_second)
        self.store.meta['visibility_intervention']=dict(bytes_per_second=self.rate,scope='artificial serial link visibility service on actually submitted chunks; finite staging slots held through consumption; actual copies retained; not HBF/NVMe measurement or prediction')
    @property
    def active(self):return self.store.active
    @active.setter
    def active(self,value):self.store.active=value
    def __getattr__(self,key):return getattr(self.store,key)
    def begin(self,pages):
        ticket=self.store.begin(pages)
        ticket.ready=_VisibleQueue(ticket.ready,ticket.origin,self.rate)
        return ticket
    def finish(self,*args,**kwargs):
        answer,distance,metrics=self.store.finish(*args,**kwargs)
        metrics['visible_rate_cap_bytes_per_second']=self.rate
        metrics['gate_wait_host_ns']=sum(x.get('gate_wait_host_ns',0) for x in metrics['chunks'])
        return answer,distance,metrics
