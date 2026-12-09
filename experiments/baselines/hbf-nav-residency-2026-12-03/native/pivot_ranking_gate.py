"""Read-only, remote-CPU provenance gate for a pivot-specific page-cache ranking."""
import hashlib,json,socket
from pathlib import Path
import numpy as np

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def need(ok,why):
 if not ok:raise RuntimeError('Pivot ranking gate: '+why)

def validate_pivot_ranking(a):
 """Call before allocation probes; returns a JSON-serializable proof summary."""
 need(socket.gethostname().split('.')[0] in ['cloudsys01','cloudsys02','kexin-server'],'remote execution only')
 from run_validate import semantic_identity
 need(getattr(a,'pivot',None) is not None and getattr(a,'pivot_page',None) is not None,'--pivot and --pivot-page required')
 rank=Path(a.pivot_page);manifest_path=rank.parent/'manifest.json';m=json.loads(manifest_path.read_text());identity=semantic_identity(a)
 need(m.get('complete') is True and m.get('artifact_status')=='corrected_fresh_native_single_source','ranking is not a completed fresh-source export')
 source_path=Path(m['source_training_manifest']);need(sha(source_path)==m['source_training_manifest_sha256'],'training manifest changed')
 source=json.loads(source_path.read_text());need(source.get('complete') is True,'training incomplete')
 keys=['identity','train_rows','validation_rows','test_rows','navigation','pivot_identity','pivot_prefix','initial_entry_chargeable','first_chargeable_step','training_entry_kind','paths_include_initial_entry','source_step0_provenance','train_paths_sha256','entry_ids_sha256','pivot_semantic_report','pivot_semantic_report_sha256','semantic_report','semantic_report_sha256']
 need(all(m.get(k)==source.get(k) for k in keys),'ranking metadata differs from its source training contract')
 need(m['identity']==identity,'driver/index/query/PQ identity differs from this allocation')
 need(m['train_rows']==[0,4096] and m['validation_rows']==[4096,4608] and m['test_rows']==[4608,8704],'query split differs')
 need(m['initial_entry_chargeable'] is True and m['first_chargeable_step']==0 and m['training_entry_kind']=='pivot_per_query' and m['paths_include_initial_entry'] is True and bool(m['source_step0_provenance']),'pivot first request must be charged')
 pivot=Path(a.pivot);need(Path(m['pivot_prefix']).resolve()==pivot.resolve(),'pivot prefix differs')
 expected=dict(L=768,batch=32,contexts=4,terminal_R=128,cache='none',pivot=m['pivot_prefix'],budget_bytes=4*1024**3)
 need(m['navigation']==expected and a.batch==32 and a.contexts==4,'training/execution grouping or navigation contract differs')
 pivots={n:sha(pivot/n) for n in ['nav_index','nav_index.data','map.txt']};need(m['pivot_identity']==pivots,'pivot artifacts differ')
 need(m['files'].get(rank.name)==sha(rank),'ranking hash differs')
 ids=np.fromfile(rank,dtype='<u4');need(rank.stat().st_size%4==0 and len(ids)>0 and np.all(ids<10004480) and len(np.unique(ids))==len(ids),'ranking IDs invalid or duplicated')
 for stem in ['semantic','pivot_semantic']:
  path=Path(m[stem+'_report']);need(sha(path)==m[stem+'_report_sha256'],stem+' report hash differs')
  gate=json.loads(path.read_text());need(gate.get('passed') is True and gate.get('identity')==identity,stem+' gate not passed for current identity')
  if stem=='semantic':need(gate.get('mixed_hit_miss_covered') and gate.get('capped_partial_cache_passed'),'common semantic branches incomplete')
  else:
   need(gate.get('pivot_identity')==pivots and gate.get('source_rows')==[4096,4104],'pivot gate artifact/query identity differs')
   need(all(gate.get(k) is True for k in ['expanded_and_payload_bit_identical','mixed_branches_covered','capped_partial_passed','invalid_mapping_rejected','known_entry_revisit_regression_passed']),'pivot gate incomplete')
 for path in [source_path.parent/'train_paths.npz',rank.parent/'train_paths.npz']:need(sha(path)==m['train_paths_sha256'],'training paths changed')
 entry=Path(m['entry_ids_path']);need(entry.resolve()==(rank.parent/'entry_ids.npy').resolve(),'entry copy not local to ranking export')
 for path in [entry,source_path.parent/'entry_ids.npy']:need(sha(path)==m['entry_ids_sha256'],'per-query entry hash differs')
 z=np.load(rank.parent/'train_paths.npz',allow_pickle=False);lengths=z['lengths'];flat=z['ids'];qids=z['query_ids'];entries=np.load(entry,allow_pickle=False)
 need(len(lengths)==4096 and np.all(lengths>0) and lengths.sum()==len(flat),'training path lengths invalid')
 need(np.array_equal(qids,np.repeat(np.arange(4096),lengths)),'training query IDs invalid')
 starts=np.r_[0,np.cumsum(lengths[:-1])];need(entries.shape==(4096,) and np.array_equal(entries,flat[starts]),'pivot entry/path mismatch')
 return dict(passed=True,ranking=str(rank),ranking_sha256=sha(rank),ranking_manifest=str(manifest_path),ranking_manifest_sha256=sha(manifest_path),source_training_manifest=str(source_path),source_training_manifest_sha256=sha(source_path),identity=identity,pivot_identity=pivots,train_rows=[0,4096],first_chargeable_step=0,ranking_nodes=len(ids))
