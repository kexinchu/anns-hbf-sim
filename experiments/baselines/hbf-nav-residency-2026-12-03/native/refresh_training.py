"""Regenerate complete source rows0:4096 training paths on the validated native binary.
All execution remote-only; optional full-resident control compares ALL4096 queries.
"""
import argparse,csv,json,socket,struct
from pathlib import Path
import numpy as np
import run_validate as v

def main():
 if socket.gethostname().split('.')[0] not in ['cloudsys01','cloudsys02','kexin-server']:raise RuntimeError('Remote only')
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--semantic-report',type=Path,required=True);p.add_argument('--driver',type=Path,default=v.ROOT/'native/driver');p.add_argument('--gpu',type=int,default=1);p.add_argument('--verify-full-adj',action='store_true');p.add_argument('--old-paths',type=Path);p.add_argument('--case-timeout',type=float,default=7200)
 a=p.parse_args();a.index=Path('/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index');a.pq=Path('/home/kec23008/hbf-diskann-2026-11-23/laion256_pq');a.query=Path('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin');a.gt=None
 v.require_semantic(a,a.semantic_report);identity=v.semantic_identity(a)
 old=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24/b/results')
 oldmeta={}
 for name,offset,count,batch in [('train512',0,512,512),('coupled_path4096',512,4096,4096)]:
  f=old/(name+'.timing.csv');rows=list(csv.DictReader(f.open()));assert len(rows)==1
  r=rows[0];assert all(int(r[k])==val for k,val in dict(L=768,contexts=1,rep=0,query_offset=offset,queries=count,batch=batch).items())
  oldmeta[name]=dict(row=r,sha256=v.sha(f))
 with a.index.open('rb') as f:header=f.read(32)
 _,_,n,d,entry=struct.unpack('<IIQQQ',header);assert(n,d,entry)==(v.N,512,2175604)
 a.out.mkdir(parents=True,exist_ok=False)
 def run(name,full):
  env={'BC_DEFER_RAW':'1','BC_RECORD_EXPANDED':'1','BC_EXPANDED_OUT':str(a.out/name/'expanded.bin')}
  if full:env['BC_SPLIT_ADJ']='1'
  # R128 only bounds terminal rerank; all navigation expansions are still recorded.
  result=v.run_case(a,name,env,768,128,0,4096,32,4,(8 if full else 4)*v.GiB,trace=False,reps=1,warmups=0,allowed_rows=(0,4096))
  paths=v.read_expanded(a.out/name/'expanded.bin')
  assert set(paths)==set(range(4096)),'Missing or duplicate source-query paths'
  assert all(len(x)>0 and int(x[0])==entry for x in paths.values()),'Missing directly supplied starter'
  return paths,result
 paths,result=run('train_deferred_4g',False);equivalence=None
 if a.verify_full_adj:
  full,fr=run('train_full_adj_8g',True)
  same=all(np.array_equal(paths[q],full[q]) for q in range(4096))
  payload=all((a.out/'train_deferred_4g'/f'run.rep0.{s}').read_bytes()==(a.out/'train_full_adj_8g'/f'run.rep0.{s}').read_bytes() for s in ['ids','dist','found'])
  v.dump(a.out/'full_adjacency_equivalence.json',dict(complete=True,queries=4096,source_rows=[0,4096],expanded_identical=same,output_bit_identical=payload,passed=same and payload,full_memory=fr['algorithm_device_peak_bytes']))
  if not same or not payload:raise RuntimeError('Full4096 full-resident supply equivalence failed; canonical4GiB artifacts retained but no final training manifest exported')
  equivalence='all4096 paths and output IDs/dist/found byte-identical to canonical4GiB deferred'
 lengths=np.asarray([len(paths[q]) for q in range(4096)],dtype=np.int32);flat=np.concatenate([paths[q] for q in range(4096)]).astype(np.int32);qids=np.repeat(np.arange(4096,dtype=np.int32),lengths)
 np.savez(a.out/'train_paths.npz',ids=flat,query_ids=qids,lengths=lengths)
 oldcomparison=None
 if a.old_paths:
  z=np.load(a.old_paths);ll=z['lengths'];oldflat=z['ids'];oldq=z['query_ids'];assert len(ll)==4096 and np.array_equal(oldq,np.repeat(np.arange(4096),ll))
  starts=np.r_[0,np.cumsum(ll)];changed=[q for q in range(4096) if not np.array_equal(paths[q],oldflat[starts[q]:starts[q+1]])]
  oldcomparison=dict(old_sha256=v.sha(a.old_paths),queries_compared=4096,changed_queries=len(changed),changed_source_rows=changed,all_paths_identical=len(changed)==0)
 assert identity==v.semantic_identity(a),'Binary/index/query identity changed'
 v.dump(a.out/'training_manifest.json',dict(complete=True,identity=identity,source_sha256=v.sha(__file__),runner_sha256=v.sha(v.__file__),semantic_report=str(a.semantic_report),semantic_report_sha256=v.sha(a.semantic_report),train_rows=[0,4096],validation_rows=[4096,4608],test_rows=[4608,8704],training_entry_node=int(entry),paths_include_initial_entry=True,source_step0_provenance=[dict(rows=[0,4096],source='train_deferred_4g/expanded.bin',action='verified existing directly supplied starter; no synthetic prepend')],query_identity_rule='driver offset0; trace-local query IDs equal source rows0:4096',navigation=dict(L=768,batch=32,contexts=4,terminal_R=128,cache='none',pivot='none',budget_bytes=4*v.GiB),original_training_metadata=oldmeta,old_paths_comparison=oldcomparison,full_adjacency_equivalence=equivalence,train_paths_sha256=v.sha(a.out/'train_paths.npz'),expanded_sha256=v.sha(a.out/'train_deferred_4g/expanded.bin'),total_visits=int(len(flat)),scope='Training-data regeneration only; instrumentation timing is not endpoint performance; retrain all rankings/conditioned sets from this export'))
if __name__=='__main__':main()
