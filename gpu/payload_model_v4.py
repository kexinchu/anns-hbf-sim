"""C4 launch lifecycle. Service parameters unchanged from independent C3 micro fit.
Dependent grid launches invalidate global L1; L2 remains. A dependent load per
resident warp is the software bound, NOT a claim about hardware MSHR capacity.
"""
from dataclasses import replace
from payload_model import Engine,Cache
class KernelEngine:
 def __init__(self,cfg):
  self.engine=Engine(cfg);self.base=cfg;self.active=False;self.warps=None
 def begin_kernel(self,warps,policy='ca'):
  if self.active:raise ValueError('nested kernel')
  if type(warps)!=int or not 1<=warps<=8:raise ValueError('unvalidated warp residency')
  if policy not in ('ca','cg'):raise ValueError('unknown load cache policy')
  self.engine.l1=Cache(self.base.l1_bytes if policy=='ca' else 0)
  self.engine.cfg=replace(self.base,slots=warps)
  self.active=True;self.warps=warps
 def stage(self,streams):
  if not self.active:raise ValueError('stage outside kernel')
  if len(streams)!=self.warps:raise ValueError('stream count differs from resident warps')
  return self.engine.stage(streams)
 def end_kernel(self):
  if not self.active:raise ValueError('no active kernel')
  # stage() drains all outstanding loads. No hidden draining at kernel launch.
  self.active=False
