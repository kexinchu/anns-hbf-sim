"""C3 bounded warp payload model. Explicit assumptions, never a full GPU model.
Time units ns. Cache capacities/replacement and warp slots are model assumptions;
service values must come from an independent calibration artifact, not ANN fitting.
"""
from dataclasses import dataclass
from collections import OrderedDict
import heapq,math
@dataclass(frozen=True)
class Config:
 l1_bytes:int
 l2_bytes:int
 slots:int
 issue_ns:float
 store_loop_ns:float
 barrier_ns:float
 l1_ns:float
 l2_ns:float
 dram_ns:float
 def __post_init__(self):
  for name in ('l1_bytes','l2_bytes'):
   v=getattr(self,name)
   if type(v)!=int or v<0 or v%32:raise ValueError('capacity must be nonnegative multiple of sector 32B')
  if type(self.slots)!=int or not 1<=self.slots<=32:raise ValueError('warp-load slots')
  for name in ('issue_ns','store_loop_ns','barrier_ns','l1_ns','l2_ns','dram_ns'):
   v=getattr(self,name)
   if not math.isfinite(v) or v<0:raise ValueError('invalid stage time')
  if min(self.l1_ns,self.l2_ns,self.dram_ns)<=0:raise ValueError('zero cache service')
class Cache:
 def __init__(self,bytes_):self.limit=bytes_//32;self.entries=OrderedDict()
 def hit(self,key):
  if key not in self.entries:return False
  self.entries.move_to_end(key);return True
 def fill(self,key):
  if not self.limit:return
  self.entries[key]=None;self.entries.move_to_end(key)
  while len(self.entries)>self.limit:self.entries.popitem(last=False)
def sectors(addresses):
 if not addresses or len(addresses)>32:raise ValueError('one load instruction needs 1..32 active lanes')
 if any(type(a)!=int or a<0 or a%4 for a in addresses):raise ValueError('invalid float address')
 return tuple(sorted({a//32 for a in addresses}))
def instructions(ids,adj=False,warps=4):
 if type(warps)!=int or not 1<=warps<=8:raise ValueError('warps must be 1..8')
 if not ids or len(ids)>128 or any(type(v)!=int or not 0<=v<1000000 for v in ids):raise ValueError('invalid row ids')
 if adj and len(ids)>4:raise ValueError('frontier exceeds four')
 dim=32 if adj else 128;offset=512000000 if adj else 0;stride=dim*4
 streams=[[] for _ in range(warps)]
 # Reconstruct the exact k=threadIdx; k<n*dim; k+=blockDim loop.
 for w in range(warps):
  for start in range(w*32,len(ids)*dim,warps*32):
   addresses=[offset+ids[k//dim]*stride+(k%dim)*4 for k in range(start,min(start+32,len(ids)*dim))]
   streams[w].append(sectors(addresses))
 return streams
class Engine:
 def __init__(self,cfg):self.cfg=cfg;self.l1=Cache(cfg.l1_bytes);self.l2=Cache(cfg.l2_bytes)
 def stage(self,streams):
  if not 1<=len(streams)<=8:raise ValueError('invalid warp streams')
  for stream in streams:
   for tx in stream:
    if not tx or len(tx)!=len(set(tx)) or any(type(s)!=int or s<0 for s in tx):raise ValueError('invalid sector transaction')
  c=self.cfg;ready=[(0.,w,0) for w,s in enumerate(streams) if s];heapq.heapify(ready)
  active=[];pending={};issue_ready=0.;clock=0.;end=0.;log=[];stats=dict(instructions=0,requested_sectors=0,l1_hits=0,l2_hits=0,dram_sectors=0,merged_sectors=0,max_active=0)
  def complete(until):
   nonlocal end
   while active and active[0][0]<=until:
    done,w,idx,tx,levels=heapq.heappop(active)
    for sector,level in zip(tx,levels):
     if level!='l1_hits':
      if pending.get(sector,math.inf)<=done:pending.pop(sector,None)
      self.l2.fill(sector)
     self.l1.fill(sector)
    nxt=done+c.store_loop_ns;end=max(end,nxt)
    if idx+1<len(streams[w]):heapq.heappush(ready,(nxt,w,idx+1))
  while ready or active:
   if not ready:clock=active[0][0];complete(clock);continue
   target=max(clock,ready[0][0],issue_ready)
   if len(active)>=c.slots:target=max(target,active[0][0])
   clock=target;complete(target)
   # Completion can insert a different ready warp; deterministic tie by warp ID.
   target=max(clock,ready[0][0],issue_ready);clock=target;complete(target)
   if len(active)>=c.slots:continue
   at,w,idx=heapq.heappop(ready);start=max(clock,at,issue_ready);tx=streams[w][idx];done=start;levels=[];allocated=[]
   for sec in tx:
    if self.l1.hit(sec):finish=start+c.l1_ns;level='l1_hits'
    elif sec in pending:finish=pending[sec];level='merged_sectors'
    elif self.l2.hit(sec):finish=start+c.l2_ns;level='l2_hits';allocated.append(sec)
    else:finish=start+c.dram_ns;level='dram_sectors';allocated.append(sec)
    done=max(done,finish);stats[level]+=1;levels.append(level)
   for sec in allocated:pending[sec]=done
   heapq.heappush(active,(done,w,idx,tx,tuple(levels)));issue_ready=start+c.issue_ns
   stats['instructions']+=1;stats['requested_sectors']+=len(tx);stats['max_active']=max(stats['max_active'],len(active))
   log.append(dict(warp=w,index=idx,issue_ns=start,load_done_ns=done,consumer_done_ns=done+c.store_loop_ns,sectors=list(tx),levels=levels))
  return dict(ns=end+c.barrier_ns,stats=stats,events=log)
