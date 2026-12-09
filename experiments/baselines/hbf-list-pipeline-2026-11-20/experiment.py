"""Remote A6000 only. Unmodified GEMM and selector binaries, bounded score buffers."""
import sys, hashlib
from pathlib import Path
sys.path.insert(0,'/home/kec23008/hbf-official-topk-2026-11-20')
import bench_direct as b
from bench_direct import *
DEST=Path('/home/kec23008/hbf-list-pipeline-2026-11-20')
original=b.cl
cache=b.bind('/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so')
cache.set_carveout.argtypes=[C.c_int]
cp.get_default_memory_pool().set_limit(size=30*1024**3)
compute_stream=cp.cuda.Stream(non_blocking=True)
select_stream=cp.cuda.Stream(non_blocking=True)
select_stream_high=cp.cuda.Stream(non_blocking=True,priority=-1)

def configure(name):
 global cl
 cl=original if name=='original' else cache
 if name!='original': cache.set_carveout(int(name.replace('cache','')))
 b.cl=cl

def validate(ans):
 rec=np.array([len(set(a)&set(g))/10 for a,g in zip(ans,gt)])
 agree=float(np.mean([set(a)==set(r) for a,r in zip(ans,ref)]))
 assert agree==1.0 and rec.mean()>=.95,(agree,rec.mean())
 return dict(recall=float(rec.mean()),agreement=agree)

# Reuse original full input/route/group/pack/merge path. Only score storage,
# per-launch task prefixes and scheduling are changed; CUDA kernels unchanged.
source=Path('/home/kec23008/hbf-official-topk-2026-11-20/generated_run.py').read_text()
source=source.replace('def run_cut(cfg,fuse,pad=False,refresh=False,bucket=None,selector=-1,direct_mode=-1,chunk=1024):',
 '''def pipeline(groups=8,overlap=False,priority_high=False):
 cfg=1;fuse=False;pad=False;refresh=False;bucket=None;selector=-1;direct_mode=3;chunk=0''')
source=source.replace('scores=None if fuse else cp.empty(scorecount,cp.float32)','scores=None')
start=source.index(" mark('group_pack_prepare')")
end=source.index(" func['merge']",start)
source=source[:start]+'''
 # Query-dependent group boundaries and all metadata construction are timed.
 hsp=sp.get();ht=tasks.get();hs=stasks.get()
 bounds=np.unique(np.r_[0,np.searchsorted(hsp,np.linspace(0,int(hsp[-1]),groups+1)[1:-1]),4096]).astype(int)
 capacity=max(int(hsp[hi]-hsp[lo]) for lo,hi in zip(bounds[:-1],bounds[1:]))
 buffers=[cp.empty(capacity,cp.float32),cp.empty(capacity,cp.float32)]
 plans=[]
 for j,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
  ng=int(ht[hi]-ht[lo]);nk=int(hs[hi]-hs[lo])
  if not ng:continue
  tg=cp.asarray(np.clip(ht-ht[lo],0,ng));tk=cp.asarray(np.clip(hs-hs[lo],0,nk));sg=cp.asarray(hsp-hsp[lo])
  ag=A(*[ptr(z) for z in [X,qg,buffers[j%2],vals,out,S,O,ID,tg,pd,qp,sg,counts,pairs,ms,ns]],B)
  ak=A(*[ptr(z) for z in [X,qg,buffers[j%2],vals,out,S,O,ID,tk,pd,qp,sg,counts,pairs,ms,ns]],B)
  plans.append((ag,ak,ng,nk,tg,tk,sg,j%2))
 mark('group_pack_prepare')
 main=cp.cuda.get_current_stream();ready=cp.cuda.Event();ready.record(main)
 gs=compute_stream if overlap else main;ss=(select_stream_high if priority_high else select_stream) if overlap else main
 if overlap:gs.wait_event(ready);ss.wait_event(ready)
 last=[None,None];events=[]
 for ag,ak,ng,nk,tg,tk,sg,slot in plans:
  if overlap and last[slot] is not None:gs.wait_event(last[slot])
  g0=cp.cuda.Event();g1=cp.cuda.Event();s0=cp.cuda.Event();s1=cp.cuda.Event()
  g0.record(gs);check(cl.launch(1,0,ng,C.byref(ag),gs.ptr));g1.record(gs)
  if overlap:ss.wait_event(g1)
  s0.record(ss);check(official.direct_select(3,0,nk,C.byref(ak),ss.ptr));s1.record(ss)
  last[slot]=s1;events.append((g0,g1,s0,s1))
 if overlap:
  for done in last:
   if done is not None:main.wait_event(done)
 mark('gemm_selection_span')
'''+source[end:]
source=source.replace("work=int(cp.sum(S[routes]).get())*400",'''work=int(cp.sum(S[routes]).get())*400
 intervals=[dict(g0=cp.cuda.get_elapsed_time(ready,g0),g1=cp.cuda.get_elapsed_time(ready,g1),s0=cp.cuda.get_elapsed_time(ready,s0),s1=cp.cuda.get_elapsed_time(ready,s1)) for g0,g1,s0,s1 in events]
 gsum=sum(v['g1']-v['g0'] for v in intervals);ssum=sum(v['s1']-v['s0'] for v in intervals)
 intersections=sum(max(0,min(g['g1'],s['s1'])-max(g['g0'],s['s0'])) for g in intervals for s in intervals)''')
source=source.replace('score_bytes=0 if fuse else scores.nbytes','score_bytes=sum(x.nbytes for x in buffers),groups=len(plans),overlap=overlap,gemm_sum_ms=gsum,select_sum_ms=ssum,event_overlap_ms=intersections,event_intervals=intervals')
exec(source)
DEST.joinpath('generated_pipeline.py').write_text(source)

def one(name,groups=8):
 if name=='monolithic': ans,r=b.run_cut(1,False,direct_mode=3,chunk=0)
 else: ans,r=pipeline(groups,name in ('overlap','overlap_high'),name=='overlap_high')
 r.update(name=name,**validate(ans));assert r['gpu_live_bytes']<32*1024**3
 return ans,r

if __name__=='__main__':
 # Calibrate configurations before freezing; all use official whole-list selector.
 freeze=[]
 for c in ['original','cache100','cache50']:
  configure(c)
  for _ in range(2):one('monolithic')
 for rep in range(8):
  for c in (['original','cache100','cache50'] if rep%2==0 else ['cache50','cache100','original']):
   configure(c);ans,r=one('monolithic');r.update(config=c,repeat=rep);freeze.append(r)
 choice=min(['original','cache100','cache50'],key=lambda c:np.mean([r['wall_ms'] for r in freeze if r['config']==c]))
 DEST.joinpath('freeze.json').write_text(json.dumps(dict(choice=choice,rows=freeze),indent=2));configure(choice)
 print('FROZEN',choice,flush=True)
 tune=[]
 for groups in [2,4,8,16,32]:
  for name in ['serial','overlap']:
   for _ in range(2):one(name,groups)
   for rep in range(3):
    ans,r=one(name,groups);r.update(requested_groups=groups,repeat=rep);tune.append(r)
   print('TUNE',groups,name,np.mean([x['wall_ms'] for x in tune[-3:]]),flush=True)
 DEST.joinpath('tuning.json').write_text(json.dumps(tune,indent=2))
 chosen=min([2,4,8,16,32],key=lambda g:np.mean([r['wall_ms'] for r in tune if r['name']=='overlap' and r['requested_groups']==g]))
 DEST.joinpath('chosen.json').write_text(json.dumps(dict(config=choice,groups=chosen),indent=2))
 rows=[]
 for rep in range(12):
  jobs=['monolithic','serial','overlap']
  for name in jobs if rep%2==0 else jobs[::-1]:
   ans,r=one(name,chosen);r.update(repeat=rep,config=choice,requested_groups=chosen);rows.append(r);np.save(DEST/('answers_'+name+'.npy'),ans)
  DEST.joinpath('results.json').write_text(json.dumps(rows,indent=2));print('PAIRED',rep,[(x['name'],round(x['wall_ms'],3)) for x in rows[-3:]],flush=True)
 paths=[Path(__file__),Path('/home/kec23008/hbf-official-topk-2026-11-20/libdirect.so'),Path('/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so'),Path('libcutlass_occupancy.so')]
 DEST.joinpath('source_hashes.txt').write_text('\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p) for p in paths))
 print('COMPLETE',flush=True)
