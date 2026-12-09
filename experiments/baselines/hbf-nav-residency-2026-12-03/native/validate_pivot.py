"""Remote-only pivot correctness gate; separate from the common semantic gate."""
import argparse,json,re,socket
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_validate as v

def main():
 if socket.gethostname().split('.')[0] not in ['cloudsys01','cloudsys02','kexin-server']:raise RuntimeError('Remote only')
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--pivot',type=Path,required=True);p.add_argument('--driver',type=Path,default=v.ROOT/'native/driver');p.add_argument('--gpu',type=int,default=1);p.add_argument('--case-timeout',type=float,default=1200)
 a=p.parse_args();a.index=Path('/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index');a.pq=Path('/home/kec23008/hbf-diskann-2026-11-23/laion256_pq');a.query=Path('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin');a.gt=None
 a.out.mkdir(parents=True,exist_ok=False)
 identity=v.semantic_identity(a);pivot_identity={name:v.sha(a.pivot/name) for name in ['nav_index','nav_index.data','map.txt']}
 mapping=np.loadtxt(a.pivot/'map.txt',dtype=np.int64);assert np.all((mapping>=0)&(mapping<v.N))
 common={'BC_NAV_PREFIX':str(a.pivot),'BC_DEBUG_ENTRY':'1'}
 def run(name,e,R=0,offset=4096):
  allowed=(0,4096) if offset<4096 else (4096,4608)
  v.run_case(a,name,dict(common,**e),768,R,offset,8,8,1,8*v.GiB,trace=True,reps=1,warmups=0,allowed_rows=allowed)
  log=(a.out/name/'stdout.log').read_text();local={int(q):int(n) for q,n in re.findall(r'pivot_local_entry context=\d+ query_local=(\d+) entry=(\d+)',log)};glob={int(q):int(n) for q,n in re.findall(r'pivot_global_entry context=\d+ query_local=(\d+) entry=(\d+)',log)}
  assert set(local)==set(glob)==set(range(8)),'Incomplete pivot entry diagnostics'
  assert all(0<=local[q]<len(mapping) and glob[q]==mapping[local[q]] for q in local),'Pivot translation mismatch'
  return a.out/name,dict(local=local,global_ids=glob)
 ref,entries=run('pivot_coupled',{});paths=v.read_expanded(ref/'expanded.bin');assert set(paths)==set(range(8))
 fixture=np.unique(np.concatenate([x[1::8] for x in paths.values()])).astype('<u4');assert len(fixture)>0
 f=a.out/'correctness_only_adj.u32';fixture.tofile(f)
 partial={'BC_DEFER_RAW':'1','BC_ADJ_CACHE_IDS':str(f),'BC_ADJ_CACHE_NODES':str(len(fixture))}
 def equal(x,y):
  px=v.read_expanded(x/'expanded.bin');py=v.read_expanded(y/'expanded.bin')
  assert set(px)==set(py) and all(np.array_equal(px[q],py[q]) for q in px),'Expanded path mismatch'
  assert all((x/f'run.rep0.{s}').read_bytes()==(y/f'run.rep0.{s}').read_bytes() for s in ['ids','dist','found']),'Output payload mismatch'
 for name,e in [('pivot_deferred',{'BC_DEFER_RAW':'1'}),('pivot_partial',partial)]:
  d,en=run(name,e);equal(ref,d);assert en==entries,'Entry changed between equivalent arms'
 nav=json.loads((a.out/'pivot_partial/nav.json').read_text())['repetitions'];n=[r for r in nav if r['rep']==0];assert len(n)==1 and n[0]['adjacency_hits']>0 and n[0]['external_node_requests']>0
 x,_=run('pivot_capped',{'BC_DEFER_RAW':'1'},64);y,_=run('pivot_capped_partial',partial,64);equal(x,y)
 # Correctness regressions include former duplicate-answer sources12,15,39.
 # These training rows are never used as quality/performance selection criteria.
 regressions=[]
 for offset in [8,32]:
  prefix='revisit_regression_'+str(offset)
  x,en=run(prefix+'_coupled',{},offset=offset)
  y,ey=run(prefix+'_deferred',{'BC_DEFER_RAW':'1'},offset=offset);equal(x,y);assert en==ey
  y,ey=run(prefix+'_partial',partial,offset=offset);equal(x,y);assert en==ey
  cx,_=run(prefix+'_capped',{'BC_DEFER_RAW':'1'},64,offset)
  cy,_=run(prefix+'_capped_partial',partial,64,offset);equal(cx,cy)
  regressions.append(dict(source_rows=[offset,offset+8],uncapped_and_capped_partial_passed=True,strict_unique_outputs=True))
 # Positive but invalid global IDs must fail before submitting any record read.
 bad=a.out/'invalid_mapping_fixture';bad.mkdir()
 for name in ['nav_index','nav_index.data']:(bad/name).symlink_to((a.pivot/name).resolve())
 (bad/'map.txt').write_text((str(v.N)+'\n')*len(mapping))
 rejected=False
 try:v.run_case(a,'pivot_invalid_mapping',dict(BC_NAV_PREFIX=str(bad),BC_DEBUG_ENTRY='1',BC_DEFER_RAW='1'),768,0,4096,8,8,1,8*v.GiB,trace=True,reps=1,warmups=0)
 except BlockingIOError:raise
 except RuntimeError:
  d=a.out/'pivot_invalid_mapping';status=json.loads((d/'status.json').read_text())
  rejected=status['exit_code']!=0 and status.get('invalid_reason') is None and 'invalid_pivot_global_entry' in (d/'stdout.log').read_text()
 assert rejected,'Invalid mapping did not fail for the expected range-check reason'
 assert identity==v.semantic_identity(a) and pivot_identity=={name:v.sha(a.pivot/name) for name in pivot_identity},'Inputs changed'
 v.dump(a.out/'pivot_semantic_audit.json',dict(passed=True,identity=identity,pivot_identity=pivot_identity,source_rows=[4096,4104],expanded_and_payload_bit_identical=True,mixed_branches_covered=True,capped_partial_passed=True,invalid_mapping_rejected=True,known_entry_revisit_regression_passed=True,regressions=regressions,entries=entries,script_sha256=v.sha(__file__),runner_sha256=v.sha(v.__file__),scope='Correctness-only; not recall qualification or endpoint performance'))
if __name__=='__main__':main()
