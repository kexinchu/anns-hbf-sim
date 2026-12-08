"""Remote-only pivot-specific training refresh. No fixed resident-starter assumption."""
import argparse,json,re,socket
from pathlib import Path
import numpy as np
import run_validate as v

def main():
 if socket.gethostname().split('.')[0] not in ['cloudsys01','cloudsys02','kexin-server']:raise RuntimeError('Remote only')
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--pivot',type=Path,required=True);p.add_argument('--semantic-report',type=Path,required=True);p.add_argument('--pivot-semantic-report',type=Path,required=True);p.add_argument('--driver',type=Path,default=v.ROOT/'native/driver');p.add_argument('--gpu',type=int,default=1);p.add_argument('--case-timeout',type=float,default=7200)
 a=p.parse_args();a.index=Path('/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index');a.pq=Path('/home/kec23008/hbf-diskann-2026-11-23/laion256_pq');a.query=Path('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin');a.gt=None
 v.require_semantic(a,a.semantic_report);identity=v.semantic_identity(a)
 def pivot_hash():return {name:v.sha(a.pivot/name) for name in ['nav_index','nav_index.data','map.txt']}
 pivot_identity=pivot_hash();gate=json.loads(a.pivot_semantic_report.read_text())
 assert gate.get('passed') and gate.get('identity')==identity and gate.get('pivot_identity')==pivot_identity,'Mismatched pivot correctness gate'
 for key in ['expanded_and_payload_bit_identical','mixed_branches_covered','capped_partial_passed','invalid_mapping_rejected','known_entry_revisit_regression_passed']:assert gate.get(key) is True,key
 assert gate['source_rows']==[4096,4104]
 mapping=np.loadtxt(a.pivot/'map.txt',dtype=np.int64);assert np.all((mapping>=0)&(mapping<v.N))
 a.out.mkdir(parents=True,exist_ok=False);name='train_pivot_deferred_4g';case=a.out/name
 env=dict(BC_DEFER_RAW='1',BC_NAV_PREFIX=str(a.pivot),BC_DEBUG_ENTRY='1',BC_RECORD_EXPANDED='1',BC_EXPANDED_OUT=str(case/'expanded.bin'))
 result=v.run_case(a,name,env,768,128,0,4096,32,4,4*v.GiB,trace=False,reps=1,warmups=0,allowed_rows=(0,4096))
 paths=v.read_expanded(case/'expanded.bin');assert set(paths)==set(range(4096))
 log=(case/'stdout.log').read_text()
 def entries(label):
  rows=re.findall(label+r' context=(\d+) query_local=(\d+) entry=(\d+)',log)
  assert len(rows)==4096,'Missing or duplicated entry diagnostics'
  out={int(q):int(n) for c,q,n in rows};assert set(out)==set(range(4096));return out
 local=entries('pivot_local_entry');glob=entries('pivot_global_entry')
 assert all(0<=local[q]<len(mapping) and glob[q]==mapping[local[q]] and len(paths[q])>0 and int(paths[q][0])==glob[q] for q in range(4096)),'Expanded first node differs from validated pivot translation'
 lengths=np.asarray([len(paths[q]) for q in range(4096)],dtype=np.int32);flat=np.concatenate([paths[q] for q in range(4096)]).astype(np.int32);qids=np.repeat(np.arange(4096,dtype=np.int32),lengths)
 np.savez(a.out/'train_paths.npz',ids=flat,query_ids=qids,lengths=lengths)
 np.save(a.out/'entry_ids.npy',np.asarray([glob[q] for q in range(4096)],dtype=np.int32));np.save(a.out/'pivot_local_entry_ids.npy',np.asarray([local[q] for q in range(4096)],dtype=np.int32))
 assert identity==v.semantic_identity(a) and pivot_identity==pivot_hash(),'Inputs changed during training'
 v.dump(a.out/'training_manifest.json',dict(complete=True,identity=identity,pivot_identity=pivot_identity,pivot_prefix=str(a.pivot),source_sha256=v.sha(__file__),runner_sha256=v.sha(v.__file__),semantic_report=str(a.semantic_report),semantic_report_sha256=v.sha(a.semantic_report),pivot_semantic_report=str(a.pivot_semantic_report),pivot_semantic_report_sha256=v.sha(a.pivot_semantic_report),train_rows=[0,4096],validation_rows=[4096,4608],test_rows=[4608,8704],training_entry_kind='pivot_per_query',training_entry_node=None,initial_entry_chargeable=True,first_chargeable_step=0,paths_include_initial_entry=True,source_step0_provenance=[dict(rows=[0,4096],source=name+'/expanded.bin',action='first node matches logged pivot local/global translation; original graph entry fetched through submit_ssd and IS chargeable')],query_identity_rule='driver offset0; trace-local query IDs equal source rows0:4096',navigation=dict(L=768,batch=32,contexts=4,terminal_R=128,cache='none',pivot=str(a.pivot),budget_bytes=4*v.GiB),train_paths_sha256=v.sha(a.out/'train_paths.npz'),expanded_sha256=v.sha(case/'expanded.bin'),entry_ids_sha256=v.sha(a.out/'entry_ids.npy'),pivot_local_entry_ids_sha256=v.sha(a.out/'pivot_local_entry_ids.npy'),total_visits=int(len(flat)),scope='Pivot-specific training only; train frequency, page cache, and conditional adjacency from this source. Charge step0; no fixed uncharged starter. Instrumented timing is not endpoint performance.'))
if __name__=='__main__':main()
