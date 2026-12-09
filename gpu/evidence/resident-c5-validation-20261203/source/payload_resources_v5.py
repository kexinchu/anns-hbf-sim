"""Uncalibrated C5 resource/cache state model; no latency predictor.
One credit = one unique outstanding 32B sector miss, not a warp instruction.
Explicit SM mapping. Same-sector requests merge globally; this is a MODEL
ASSUMPTION awaiting hardware validation. No default physical capacity.
"""
from collections import Counter
from payload_model import Cache

class Resources:
 def __init__(self, *, sms, per_sm_sectors, device_sectors, l1_bytes, l2_bytes):
  if any(type(v)!=int or v<=0 for v in (sms,per_sm_sectors,device_sectors)):
   raise ValueError('positive explicit resource capacities required')
  if any(type(v)!=int or v<0 or v%32 for v in (l1_bytes,l2_bytes)):
   raise ValueError('cache capacities must be multiples of 32B')
  self.sms=sms;self.sm_cap=per_sm_sectors;self.device_cap=device_sectors
  self.l1=[Cache(l1_bytes) for _ in range(sms)];self.l2=Cache(l2_bytes)
  self.pending={};self.used=Counter();self.waiters={};self.seen=set();self.credits_acquired=0;self.credits_released=0
 def submit(self, request, sm, sector, policy='ca'):
  if type(request)!=int or request<0 or request in self.seen:raise ValueError('invalid/reused request ID')
  if type(sm)!=int or not 0<=sm<self.sms:raise ValueError('invalid physical SM')
  if type(sector)!=int or sector<0 or policy not in ('ca','cg'):raise ValueError('invalid request')
  if policy=='ca' and self.l1[sm].hit(sector):
   self.seen.add(request);return 'l1'
  if sector in self.pending:
   self.pending[sector]['waiters'].append((request,sm,policy));self.waiters[request]=sector;self.seen.add(request);return 'merged'
  if self.used[sm]>=self.sm_cap or len(self.pending)>=self.device_cap:return 'blocked'
  level='l2' if self.l2.hit(sector) else 'dram'
  self.pending[sector]={'owner':sm,'waiters':[(request,sm,policy)]};self.waiters[request]=sector
  self.seen.add(request);self.used[sm]+=1;self.credits_acquired+=1
  return level
 def complete(self, sector):
  if sector not in self.pending:raise ValueError('completion without outstanding transaction')
  p=self.pending.pop(sector);self.used[p['owner']]-=1;self.credits_released+=1;self.l2.fill(sector)
  for request,sm,policy in p['waiters']:
   del self.waiters[request]
   if policy=='ca':self.l1[sm].fill(sector)
  return [r for r,_,_ in p['waiters']]
 def dependent_launch(self, sms):
  # This model supports only explicitly completed dependent launch boundaries.
  # Reject instead of silently discarding requests or merging across a reset.
  if not sms or len(sms)!=len(set(sms)) or any(type(s)!=int or not 0<=s<self.sms for s in sms):raise ValueError('invalid SM domain')
  if any(sm in sms for p in self.pending.values() for _,sm,_ in p['waiters']):raise ValueError('launch boundary with outstanding requests')
  for sm in sms:self.l1[sm]=Cache(self.l1[sm].limit*32)
 def check(self):
  assert sum(self.used.values())==len(self.pending)==self.credits_acquired-self.credits_released
  assert all(0<=n<=self.sm_cap for n in self.used.values()) and len(self.pending)<=self.device_cap
  assert len(self.waiters)==sum(len(p['waiters']) for p in self.pending.values())
  assert all(self.waiters[r]==s for s,p in self.pending.items() for r,_,_ in p['waiters'])
  return True
