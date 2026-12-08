from pathlib import Path
exec(Path('/home/kec23008/hbf-gemm-issue-2026-11-20/accepted.py').read_text().rsplit("\nif __name__=='__main__':",1)[0])
DEST=Path('/home/kec23008/hbf-gemm-async-2026-11-20');basecl=cl;custom=bind(DEST/'libasync.so');variant=0
class Adapter:
 pack_launch=basecl.pack_launch
 @staticmethod
 def launch(cfg,mode,nt,a,stream):return custom.launch(variant,mode,nt,a,stream)
 @staticmethod
 def select_launch(bn,nt,a,stream):return basecl.select_launch(bn,nt,a,stream)
names={-1:'accepted_baseline',0:'simple_sync',1:'simple_sync_regprefetch',2:'async_serial',3:'async_serial_regprefetch',4:'async_overlap',5:'async_overlap_regprefetch'}
def measure(v,rep):
 global cl,variant
 variant=v;cl=basecl if v<0 else Adapter();ans,r=run_cut(1,False,selector=0);r.update(variant=v,name=names[v],repeat=rep,**quality(ans,ref));assert r['gpu_live_bytes']<32*1024**3;return ans,r
if __name__=='__main__':
 rows=[]
 for v in names:
  measure(v,-1);rr=[]
  for rep in range(4):ans,r=measure(v,rep);rows.append(r);rr.append(r)
  np.save(DEST/(names[v]+'_answers.npy'),ans);print(names[v],np.mean([r['wall_ms'] for r in rr]),np.mean([r['stages_ms']['gemm'] for r in rr]),flush=True);DEST.joinpath('tuning.json').write_text(json.dumps(rows,indent=2))
 best=min(range(6),key=lambda v:np.mean([r['wall_ms'] for r in rows if r['variant']==v]));DEST.joinpath('chosen.json').write_text(json.dumps(dict(variant=best,name=names[best])));final=[]
 jobs=[-1,0,1,2,3,4,5]
 for rep in range(10):
  for v in (jobs if rep%2==0 else jobs[::-1]):
   ans,r=measure(v,rep);final.append(r);np.save(DEST/('final_'+names[v]+'_answers.npy'),ans)
  DEST.joinpath('results.json').write_text(json.dumps(final,indent=2));print('paired',rep,[(r['name'],round(r['wall_ms'],3)) for r in final[-len(jobs):]],flush=True)
 print('COMPLETE',flush=True)
