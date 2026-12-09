"""Actual GPU IVF search driven by completed payloads in the conditional range model.
This deliberately serial tiled reference is NOT a tuned asynchronous baseline.
"""
import json,time,struct,hashlib,sys,os
from pathlib import Path
import numpy as np
import cupy as cp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'model'))
from hbf_model import HBFModel,Config
from reference import adaptive_continue
PAGE=4096;STAGING=64*1024**2;BUDGET=8*1024**3

def fbin(path):
 with open(path,'rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
class Search:
 def __init__(self,root,base,mode='L3',trace=None):
  self.profiled=False;self.profile=False;self.root=Path(root);self.meta=json.loads((self.root/'manifest.json').read_text());self.M=self.meta['M'];self.N=self.meta['N'];self.directory=np.load(self.root/'directory.npy');self.centers=np.load(self.root/'centers.npy');self.books=np.load(self.root/'books.npy');self.parent_centers=np.load(self.root/'parent_centers.npy');self.leaf_parent=np.load(self.root/'leaf_parent.npy');self.base=fbin(base);self.payload=np.memmap(self.root/'payload.bin',dtype='u1',mode='r');self.mode=mode;self.trace=trace
  self.codebase=((self.base.nbytes+4095)//4096)*4096;self.centerbase=((self.codebase+len(self.payload)+4095)//4096)*4096
  self.dc=None;self.visible_centers={};self.db=cp.asarray(self.books);self.dp=cp.asarray(self.parent_centers)
  self.module=cp.RawModule(code=Path(__file__).with_name('ivf_kernels.cu').read_text(),options=('--std=c++17',));self.func={x:self.module.get_function(x) for x in ('make_lut','adc','rerank','make_lut_grouped','adc_grouped')}
  self.memory_ledger=dict(resident_centers=self.centers.nbytes,resident_books=self.db.nbytes,resident_parent_centers=self.dp.nbytes,host_directory_charged=self.directory.nbytes+self.leaf_parent.nbytes,receiver_staging_reserve=STAGING)
 def begin_rep(self):
  self.visible_centers={};self.center_cache={};self.code_cache={};self.cache_hits=0;self.cache_fill_bytes=0;self.cache_full_ps=None;self.clock=0;self.functional_bytes=0;self.model=HBFModel(Config(mode=('L3' if self.mode=='FUNCTIONAL' else self.mode),trace_limit=0),trace_sink=lambda x:self.emit('model',record=x))
 def emit(self,event_name,**kw):
  if self.trace:self.trace.write(json.dumps(dict(event=event_name,**kw))+'\n')
 def push(self,name):
  if self.profile:cp.cuda.nvtx.RangePush(name)
 def pop(self):
  if self.profile:cp.cuda.nvtx.RangePop()
 def upload(self,array):
  self.push('FUNCTIONAL_H2D')
  try:
   a,b=cp.cuda.Event(),cp.cuda.Event();a.record();out=cp.asarray(array);b.record();b.synchronize();self.transport_ms+=cp.cuda.get_elapsed_time(a,b);return out
  finally:self.pop()
 def stage(self,name,fn):
  st,en=cp.cuda.Event(),cp.cuda.Event();t=time.perf_counter_ns();st.record();self.push(name)
  try:out=fn()
  finally:self.pop()
  en.record();en.synchronize();wall=(time.perf_counter_ns()-t)/1e6;ms=cp.cuda.get_elapsed_time(st,en);before=self.clock;feedback=name in ('route_feedback','region_feedback','control_feedback','candidate_feedback','result_copy');descriptor=name=='FUNCTIONAL_DESCRIPTOR_H2D'
  if feedback:self.feedback_ms+=ms
  elif descriptor:self.transport_ms+=ms
  else:self.clock+=int(ms*1e9);self.gpu_ms+=ms
  self.emit('gpu_stage',name=name,start_ps=before,end_ps=self.clock,event_envelope_ms=ms,host_stage_wall_ms=wall,counted_in_phase_clock=not(feedback or descriptor));self.stages.append(dict(name=name,gpu_ms=ms,host_wall_ms=wall,counted_in_phase_clock=not(feedback or descriptor)));return out
 def read(self,ranges,known,parents=()):
  admitted=self.clock
  wire=sum(((a+n+63)//64)*64-(a//64)*64 for a,n in ranges);assert wire<=STAGING,(wire,len(ranges))
  if self.mode=='FUNCTIONAL':
   self.functional_bytes+=wire;r=dict(completed_ps=self.clock,delivery_bytes=wire,scope='Functional authorization only, NO HBF timing model')
  else:r=self.model.read_ranges(ranges,at_ps=self.clock,known_at_ps=known,destination_capacity_bytes=STAGING,parent_barriers=list(parents),compact=True)
  self.clock=r['completed_ps'];encoded=np.asarray(ranges,dtype=np.int64).tobytes();self.range_digest.update(encoded);self.read_phases.append(dict(potential_address_known_ps=known,admission_decision_ready_ps=getattr(self,'demand_ready',known),submitted_ps=admitted,completed_ps=self.clock,range_count=len(ranges),ranges_sha256=hashlib.sha256(encoded).hexdigest(),delivery_bytes=r['delivery_bytes'],segment_count=r.get('segment_count'),completion_order_address_sha256=r.get('completion_order_address_sha256'),counters=r.get('counters',{})));self.emit('payload_authorized',potential_address_known_ps=known,admission_decision_ready_ps=getattr(self,'demand_ready',known),submitted_ps=admitted,completed_ps=self.clock,ranges=ranges,result=r);return r
 def routes(self,dq,centers):
  ds=cp.sum(dq*dq,axis=1)[:,None]+cp.sum(centers*centers,axis=1)[None,:]-2*dq@centers.T
  return cp.argsort(ds,axis=1)
 def search(self,q,kind,nprobe=1408,R=2048,parent_probes=64,child_probes=64,initial=512,step=448,min_probes=1408,max_probes=2048,stable=2):
  assert len(q)<=32
  self.profile=bool(os.environ.get('ANN_CUDA_PROFILE')=='1' and not self.profiled)
  if self.profile:cp.cuda.runtime.deviceSynchronize();cp.cuda.profiler.start();self.push('ANN_WINDOW')
  start=time.perf_counter_ns();start_ps=self.clock;self.gpu_ms=0.;self.transport_ms=0.;self.feedback_ms=0.;self.stages=[];self.read_phases=[];self.range_digest=hashlib.sha256();self.demand_digest=hashlib.sha256();self.query_demand_bytes=np.zeros(len(q),dtype=np.int64);self.package_bytes=None;counter_start=self.model.counters.copy();bytes_start=self.functional_bytes
  dq=self.upload(q);B=len(q);best_d,best_i=self.stage('state_init',lambda:(cp.full((B,R),cp.inf,dtype='f4'),cp.full((B,R),-1,dtype='i8')));waves=[]
  if kind=='B':
   self.dc=None;self.visible_centers={}
   dpr=self.stage('parent_route',lambda:self.routes(dq,self.dp)[:,:parent_probes]);parent_known=self.clock;pr=self.stage('route_feedback',lambda:dpr.get());self.package_bytes=[int(np.sum((self.directory[:,2]*(self.M+8)+2048)[np.isin(self.leaf_parent,p)])) for p in pr];known=parent_known;self.demand_ready=known;parents=np.unique(pr);leaf=np.flatnonzero(np.isin(self.leaf_parent,parents));missing_centers=[int(l) for l in leaf if int(l) not in self.center_cache];ranges=[(self.centerbase+l*512*4,512*4) for l in missing_centers]
   if ranges:
    self.read(ranges,known);fresh=self.upload(np.ascontiguousarray(self.centers[missing_centers]));self.center_cache.update({l:fresh[j] for j,l in enumerate(missing_centers)})
   # Only after completed region metadata does GPU see child centroids. Code
   # bytes for every chosen region remain mandatory even if a child is rejected.
   received_centers=self.stage('cached_region_centers',lambda:cp.stack([self.center_cache[int(l)] for l in leaf]));self.visible_centers={int(l):received_centers[j] for j,l in enumerate(leaf)};mask=np.zeros((B,len(self.centers)),dtype=bool)
   for p in parents:
    ix=np.flatnonzero(self.leaf_parent[leaf]==p);ls=leaf[ix];eligible=np.any(pr==p,axis=1);dl=self.stage('region_child_select',lambda ix=ix:self.routes(dq,received_centers[ix])[:,:min(child_probes,len(ix))]);local=self.stage('region_feedback',lambda:dl.get())
    for b in np.flatnonzero(eligible):mask[b,ls[local[b]]]=True
   self.consume_lists(dq,leaf,mask,best_d,best_i,known,R);waves.append(dict(read_lists=len(leaf),selected_pairs=int(mask.sum()),known_ps=known,completed_ps=self.clock))
  else:
   self.dc=self.stage('state_init_centroids',lambda:cp.asarray(self.centers)) if self.dc is None else self.dc;self.visible_centers={}
   dfull=self.stage('coarse_route',lambda:self.routes(dq,self.dc));route_done=self.clock;full=self.stage('route_feedback',lambda:dfull.get())
   done=0;prev=None;stable_count=np.zeros(B,dtype=np.int32);active=np.ones(B,dtype=bool);per_query_probes=np.zeros(B,dtype=np.int32);target=nprobe if kind in ('A','C-fixed') else initial
   while True:
    upto=min(target,len(self.centers));rr=full[:,done:upto];mask=np.zeros((B,len(self.centers)),dtype=bool)
    for b in np.flatnonzero(active):mask[b,rr[b]]=True
    leaf=np.flatnonzero(mask.any(axis=0));known=route_done;self.demand_ready=route_done if kind in ('A','C-fixed') or done==0 else self.clock
    self.consume_lists(dq,leaf,mask,best_d,best_i,known,R);done=upto;per_query_probes[active]=done
    decision_done=self.clock
    if kind=='C':
     # Decision uses only the currently visible approximate candidate set.
     # Never inspect GT, backing vectors, or the future candidate set to stop.
     
     if prev is not None:
      flag=self.stage('adaptive_gpu_control',lambda:cp.all(cp.sort(best_i[:,:10],axis=1)==cp.sort(prev,axis=1),axis=1))
      hf=self.stage('control_feedback',lambda:flag.get());stable_count=np.where(hf,stable_count+1,0)
     active=(per_query_probes<max_probes)&((per_query_probes<min_probes)|(stable_count<stable));go=bool(active.any());prev=self.stage('control_prepare',lambda:best_i[:,:10].copy())
    else:go=False
    decision_done=self.clock
    waves.append(dict(probes=done,potential_address_known_ps=route_done,admission_decision_ready_ps=self.demand_ready,known_ps=known,completed_ps=decision_done,continue_search=bool(go),stable_rounds=stable_count.tolist(),per_query_probes=per_query_probes.tolist(),active_queries=int(active.sum()) if go else 0));self.emit('feedback_decision',kind=kind,**waves[-1])
    if not go:break
    target=min(done+step,max_probes)
  raw_known=self.clock;cand=self.stage('candidate_feedback',lambda:best_i.get());assert np.all(cand>=0);answers=[];distances=[];self.demand_ready=raw_known
  for b in range(B):
   ids=cand[b];ranges=[(int(i)*512*4,512*4) for i in ids];self.read(ranges,raw_known)
   # No raw value is accessed before the model barrier authorizes these IDs.
   raw=self.upload(np.ascontiguousarray(self.base[ids]));ds=cp.empty(len(ids),cp.float32);gi=best_i[b]
   def refine():
    self.func['rerank']((len(ids),),(32,),(dq[b],raw,ds,np.int32(len(ids))));order=cp.argsort((ds.view(cp.uint32).astype(cp.uint64)<<np.uint64(32))|gi.astype(cp.uint32).astype(cp.uint64))[:10];return gi[order],ds[order]
   ii,dd=self.stage('raw_rerank',refine);hi,hd=self.stage('result_copy',lambda:(ii.get(),dd.get()));answers.append(hi);distances.append(hd);del raw,ds
  cp.cuda.runtime.deviceSynchronize();pool=cp.get_default_memory_pool();logical=pool.total_bytes()+(len(self.code_cache)+len(self.center_cache))*32+sum(v for k,v in self.memory_ledger.items() if k in ('host_directory_charged','receiver_staging_reserve'));assert logical<=BUDGET,logical
  result=dict(kind=kind,batch=B,logical_start_ps=start_ps,logical_completed_ps=self.clock,logical_window_ps=self.clock-start_ps,model_window_counters=dict(self.model.counters-counter_start),per_query_region_package_bytes=self.package_bytes,hbf_representation_bytes=int(self.base.nbytes+len(self.payload)+self.centers.nbytes+self.books.nbytes+self.directory.nbytes+self.parent_centers.nbytes+self.leaf_parent.nbytes),hbf_storage_limit_bytes=int(2*self.base.nbytes),read_phases=self.read_phases,range_request_sha256=self.range_digest.hexdigest(),scan_demand_sha256=self.demand_digest.hexdigest(),per_query_scan_plus_raw_demand_bytes=(self.query_demand_bytes+R*2048).tolist(),feedback_transport_gpu_event_ms=self.feedback_ms,functional_h2d_gpu_event_ms=self.transport_ms,gpu_event_envelopes_ms=self.gpu_ms,harness_wall_ms=(time.perf_counter_ns()-start)/1e6,stages=self.stages,waves=waves,model=(dict(scope='FUNCTIONAL ONLY; no HBF simulation',delivery_bytes=self.functional_bytes) if self.mode=='FUNCTIONAL' else self.model.summary()),memory=dict(pool_reserved=pool.total_bytes(),pool_live=pool.used_bytes(),logical_including_receiver_and_host_directory=logical,ledger=self.memory_ledger),payload_cache=dict(centroid_lists=len(self.center_cache),centroid_bytes=len(self.center_cache)*2048,lists=len(self.code_cache),logical_bytes=self.cache_fill_bytes,hits=self.cache_hits,full_working_set_ps=self.cache_full_ps,policy='Cold at rep start; immutable received code/ID tile views retained across windows and adaptive waves; no candidate-path change.'),excluded_from_phase_clock=['Functional host gather, H2D payload/descriptor transport, D2H feedback/result bridge (separately measured)', 'Python model execution wall time', 'Non-CUDA Python directory/mask/controller instructions; native implementation cost uncalibrated'],scope='Serial tiled actual GPU search and conditional range model. Host payload transport excluded from logical model; event envelopes are not hardware utilization. No cache/pipeline optimality claim.')
  if self.profile:self.pop();cp.cuda.profiler.stop();self.profiled=True;self.profile=False
  aa=np.stack(answers);dd=np.stack(distances);assert np.isfinite(dd).all();assert np.all((aa>=0)&(aa<self.N));assert all(len(set(x))==10 for x in aa);assert all(len(set(x))==R for x in cand)
  return aa,dd,cand,result
 def consume_lists(self,dq,leaves,mask,best_d,best_i,known,R,parents=()):
  B=len(dq);tile=[];wire=0
  def consume(tile):
   self.query_demand_bytes+=mask[:,tile].astype(np.int64)@(self.directory[tile,2]*(self.M+8));self.demand_digest.update(np.asarray(tile,dtype=np.int64).tobytes());self.demand_digest.update(np.ascontiguousarray(mask[:,tile]).tobytes())
   if self.trace:self.emit('query_list_demands',query_ids_by_list={str(l):np.flatnonzero(mask[:,l]).tolist() for l in tile},potential_address_known_ps=known,admission_decision_ready_ps=self.demand_ready)
   misses=[l for l in tile if l not in self.code_cache];self.cache_hits+=len(tile)-len(misses)
   self.emit("payload_cache_lookup",lists=tile,misses=misses,known_ps=known)
   ranges=[]
   for l in misses:
    co,io,n=map(int,self.directory[l]);ranges.extend([(self.codebase+co,n*self.M),(self.codebase+io,n*8)])
   if ranges:self.read(ranges,known,parents)
   # Compact GPU payload workspace bounded by 64MiB; immutable ownership until
   # every dependent score/topR kernel is complete.
   chunks=[];views=[];at=0
   for l in misses:
    co,io,n=map(int,self.directory[l]);pad=(-at)%8
    if pad:chunks.append(np.zeros(pad,'u1'));at+=pad
    c_at=at;chunks.append(np.asarray(self.payload[co:co+n*self.M]));at+=n*self.M
    pad=(-at)%8
    if pad:chunks.append(np.zeros(pad,'u1'));at+=pad
    i_at=at;chunks.append(np.asarray(self.payload[io:io+n*8]));at+=n*8;views.append((l,n,c_at,i_at))
   if chunks:
    host=np.concatenate(chunks);assert host.nbytes<=STAGING;device=self.upload(host)
    for l,n,co,io in views:
     self.code_cache[l]=(n,device[co:co+n*self.M],device[io:io+n*8].view(cp.int64));self.cache_fill_bytes+=n*(self.M+8)
    if len(self.code_cache)==len(self.directory) and self.cache_full_ps is None:self.cache_full_ps=self.clock
   active=[l for l in tile if np.any(mask[:,l])]
   for start in range(0,len(active),64):
    ls=active[start:start+64];G=len(ls);entries=[self.code_cache[l] for l in ls];N=sum(e[0] for e in entries)
    def descriptors():
     return (cp.asarray(np.array([e[1].data.ptr for e in entries],dtype=np.uint64)),cp.asarray(np.array([e[2].data.ptr for e in entries],dtype=np.uint64)),cp.asarray(np.r_[0,np.cumsum([e[0] for e in entries])].astype(np.int64)),cp.asarray(np.ascontiguousarray(mask[:,ls]),dtype=cp.int32))
    codes_ptr,ids_ptr,offset,allowed=self.stage('FUNCTIONAL_DESCRIPTOR_H2D',descriptors)
    centers=self.stage('group_center_metadata',lambda:cp.stack([(self.visible_centers[l] if self.visible_centers else self.dc[l]) for l in ls]));lut=cp.empty((B,G,self.M,256),cp.float32);scores=cp.empty((B,N),cp.float32);ids=cp.empty(N,cp.int64)
    def grouped():
     self.push('LUT');self.func['make_lut_grouped'](((B*G*self.M*256+255)//256,),(256,),(dq,centers,self.db,lut,np.int32(B),np.int32(G),np.int32(self.M),np.int32(512//self.M)));self.pop()
     self.push('ADC');self.func['adc_grouped'](((N+255)//256,B),(256,),(codes_ptr,ids_ptr,offset,lut,allowed,scores,ids,np.int32(G),np.int32(self.M),np.int32(B),np.int32(N)));self.pop()
     self.push('LOCAL_TOPR_MERGE');ds=cp.concatenate((best_d,scores),axis=1);ii=cp.concatenate((best_i,cp.broadcast_to(ids,(B,N))),axis=1);keys=(ds.view(cp.uint32).astype(cp.uint64)<<np.uint64(32))|ii.astype(cp.uint32).astype(cp.uint64);order=cp.argsort(keys,axis=1)[:,:R];best_d[:]=cp.take_along_axis(ds,order,axis=1);best_i[:]=cp.take_along_axis(ii,order,axis=1);self.pop()
    self.stage('grouped_adc_topr_merge',grouped)
   if chunks:del device,host
  for leaf in leaves:
   l=int(leaf);co,io,n=map(int,self.directory[l]);need=((n*self.M+63)//64)*64+((n*8+63)//64)*64+128
   if tile and wire+need>STAGING:consume(tile);tile=[];wire=0
   assert need<=STAGING;tile.append(l);wire+=need
  if tile:consume(tile)
