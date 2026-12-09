"""Remote CPU demand statistics; never an end-to-end HBF latency prediction.
Explicitly conditional ideal-buffer sense service floors, not measured transactions.
"""
import argparse,json,hashlib,socket
from pathlib import Path
assert socket.gethostname().split('.')[0] in ('cloudsys01','cloudsys02','kexin-server'),'REMOTE CPU ONLY'
import numpy as np
PAGE=4096;GRAIN=2097152

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(16*1024**2),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def touches(nodes,stride,access):
 assert 0<access<=stride and access<=PAGE
 start=nodes.astype('i8')*stride;first=start//PAGE;last=(start+access-1)//PAGE
 return np.concatenate((first,last[last!=first]))
def toy():
 assert touches(np.array([1,2]),4094,4).tolist()==[0,1,1]
 assert touches(np.array([1]),4096,128).tolist()==[1]
 print(json.dumps({'passed':True,'remote_cpu_only':True,'checks':['cross_page_access','stride_padding_excluded']}))
def main():
 p=argparse.ArgumentParser();p.add_argument('--nav-manifest',type=Path);p.add_argument('--terminal-manifest',type=Path);p.add_argument('--placement',type=Path,help='JSON files typed resident chunk/page IDs, each path+sha256');p.add_argument('--out',type=Path);p.add_argument('--banks',type=int,nargs='+',default=[64,256,1024]);p.add_argument('--sense-us',type=float,nargs='+',default=[1,5,20]);p.add_argument('--split',choices=['training','calibration','test']);p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:return toy()
 assert all([a.nav_manifest,a.terminal_manifest,a.placement,a.out]);nav=read(a.nav_manifest);term=read(a.terminal_manifest);placement=read(a.placement)
 assert nav['complete'] and nav['runtime_gate_passed'] and nav['overflow']==0 and nav['trace_passes_per_query']==1
 assert nav['event_schema']=='le_u32_query_cta_round_type_node_reserved_24bytes'
 assert a.split and nav['query_rows']==term['query_rows'] and term['complete']
 qlo,qhi=nav['query_rows'];allowed={'training':(0,4096),'calibration':(4096,4608),'test':(4608,8704)}[a.split]
 assert allowed[0]<=qlo<qhi<=allowed[1]
 assert nav['split']==term['split']==a.split
 assert placement['training_query_rows']==[0,4096]
 if a.split=='test':
  assert nav['arm']==placement['arm'] and nav['actual_placement_sha256']==placement['source_manifest_sha256']
  trace_summary_path=a.nav_manifest.parent/'summary.json';trace_summary=read(trace_summary_path)
  assert trace_summary['complete'] and trace_summary['eligible'] and trace_summary['queries']==nav['query_rows'] and all(x['recall']>=.96 for x in trace_summary['quality'])
 if (qlo,qhi)!=allowed:
  assert nav['predeclared_subset_manifest_sha256']==term['predeclared_subset_manifest_sha256'] and len(nav['predeclared_subset_manifest_sha256'])==64
 assert nav['identity']==term['identity'] and nav['parameters']==term['parameters']
 for key in ['dataset_manifest_sha256','query_sha256','graph_sha256','pq_artifact_manifest_sha256']:
  assert nav['identity'][key]==placement['identity'][key]
 for key in ['K','R','L','width','B','candidate_contract']:
  assert nav['parameters'][key]==placement['parameters'][key]
 assert nav['parameters']['algo'].lower()==placement['parameters']['algo'].lower()
 assert placement['complete'] and all(x>0 for x in a.banks) and all(x>=0 for x in a.sense_us)
 reps=nav['representations'];N=reps['graph']['rows'];assert N==32000000
 resident={};cold={};stats={};sources={}
 if a.split=='test':sources[str(trace_summary_path.resolve())]=sha(trace_summary_path)
 for k in ['graph','code','raw']:
  size=N*2048 if k=='raw' else reps[k]['logical_bytes'];n=(size+PAGE-1)//PAGE
  r=placement['files'][k];assert sha(r['path'])==r['sha256'];ids=np.fromfile(r['path'],dtype='<u4');assert len(np.unique(ids))==len(ids)
  slots=(size+(PAGE if k=='raw' else GRAIN)-1)//(PAGE if k=='raw' else GRAIN);assert np.all(ids<slots)
  resident[k]=np.zeros(slots,bool);resident[k][ids]=True;cold[k]=np.zeros(n,bool)
  stats[k]={'logical_access_bytes':0,'page_touch_occurrences':0,'external_page_touch_occurrences':0};sources[r['path']]=r['sha256']
 def consume(k,nodes):
  if k=='raw':stride=access=2048
  else:
   r=reps[k];assert r['access_contract_verified'] and r['grain_bytes']==GRAIN and r['layout']=='row_major_fixed_stride';stride=r['row_stride_bytes'];access=r['row_access_bytes']
  pages=touches(nodes,stride,access);hot=resident[k][pages if k=='raw' else pages//512];external=pages[~hot]
  cold[k][external]=True;stats[k]['logical_access_bytes']+=int(len(nodes)*access);stats[k]['page_touch_occurrences']+=len(pages);stats[k]['external_page_touch_occurrences']+=len(external)
 seen=np.zeros(qhi-qlo,bool);event_count=0;round_keys=set();external_stage_keys=set()
 for f in nav['files']:
  path=Path(f['path']);assert sha(path)==f['sha256'];sources[str(path)]=f['sha256'];count=f['event_count'];off=f['payload_offset_bytes'];assert path.stat().st_size==off+count*24;event_count+=count
  events=np.memmap(path,dtype='<u4',mode='r',offset=off,shape=(count,6))
  for lo in range(0,count,1000000):
   z=events[lo:lo+1000000];q=z[:,0].astype('i8')+f['query_offset'];assert np.all((q>=qlo)&(q<qhi)) and np.all(z[:,4]<N) and np.all(z[:,5]==0) and np.all(np.isin(z[:,3],[1,2]));seen[q-qlo]=True
   assert np.all(q<65536) and np.all(z[:,1]<65536) and np.all(z[:,2]<(1<<24))
   packed=(q.astype('u8')<<40)|(z[:,1].astype('u8')<<24)|z[:,2].astype('u8')
   for typ,k in [(1,'graph'),(2,'code')]:
    mask=z[:,3]==typ;zz=z[mask];consume(k,zz[:,4]);rr=reps[k]
    start=zz[:,4].astype('i8')*rr['row_stride_bytes'];first=start//GRAIN;last=(start+rr['row_access_bytes']-1)//GRAIN
    miss=(~resident[k][first])|(~resident[k][last])
    keys=np.unique((packed[mask][miss]<<2)|np.uint64(typ))
    external_stage_keys.update(keys.tolist())
   # These are observed CTA-local iterations only, never query barriers.
   round_keys.update(np.unique(packed).tolist())
 assert event_count==nav['event_count'] and np.all(seen)
 seen[:]=False
 for f in term['files']:
  path=Path(f['path']);assert sha(path)==f['sha256'];sources[str(path)]=f['sha256'];ids=(np.load(path) if path.suffix=='.npy' else np.load(path)['ids']);lo=f['query_offset'];hi=lo+len(ids);assert qlo<=lo<hi<=qhi and not np.any(seen[lo-qlo:hi-qlo]);seen[lo-qlo:hi-qlo]=True;assert ids.ndim==2 and ids.shape[1]==term['parameters']['R'] 
  assert term['invalid_id']==4294967295 and ids.dtype==np.uint32
  valid=ids<N;assert np.all(valid|(ids==term['invalid_id'])) and np.all(valid.sum(axis=1)>=10)
  assert valid.sum(axis=1).tolist()==f['valid_counts'] and all(len(np.unique(row[row<N]))==len(row[row<N]) for row in ids)
  ids=ids[valid]
  # Repeated pages within a batch are merged for delivery demand. Unique vectors
  # differ from page feed; retain both counts, do not conflate with GPU transactions.
  consume('raw',np.unique(ids));stats['raw'].setdefault('batch_unique_vectors',0);stats['raw']['batch_unique_vectors']+=len(np.unique(ids));stats['raw'].setdefault('batch_unique_pages',0);stats['raw']['batch_unique_pages']+=len(np.unique(ids//2))
 assert np.all(seen)
 page_offsets={};offset=0;external_pages=[]
 for k in ['graph','code','raw']:
  page_offsets[k]=offset;local=np.flatnonzero(cold[k]);external_pages.append(local+offset);offset+=len(cold[k]);stats[k]['distinct_external_pages']=len(local)
 pages=np.concatenate(external_pages);sensitivity=[]
 for banks in a.banks:
  for mapping in ['modulo','xor_fold']:
   mapped=pages if mapping=='modulo' else pages^(pages>>12)
   counts=np.bincount(mapped%banks,minlength=banks);work=int(counts.max(initial=0))
   for sense in a.sense_us:sensitivity.append({'banks':banks,'mapping':mapping,'sense_us':sense,'max_bank_compulsory_senses':work,'ideal_sense_service_floor_us':work*sense})
 result={'complete':True,'latency_valid':False,'scope':'held-out fixed-trace demand if split is calibration/test; conditional ideal-buffer service floors, NOT E2E','identity':nav['identity'],'parameters':nav['parameters'],'query_rows':[qlo,qhi],'split':a.split,'generalization_evidence':a.split=='test','stats':stats,'observed_query_cta_round_tuples':len(round_keys),'observed_nonempty_external_query_cta_round_type_stages':len(external_stage_keys),'stage_counts_are_not_global_rounds_or_latency':True,'physical_namespace_page_offsets':page_offsets,'external_distinct_pages':len(pages),'ideal_full_page_transfer_bytes':len(pages)*PAGE,'ideal_full_page_transfer_floor_us_at_3TBps':len(pages)*PAGE/3e6,'conditional_bank_sensitivity':sensitivity,'sources':sources,'manifest_hashes':{str(x):sha(x) for x in [a.nav_manifest,a.terminal_manifest,a.placement]},'assumptions':['Every external distinct page initially unsensed; infinite retention thereafter','4KiB sense granularity, static bank mapping; no calibrated controller or row-buffer model','3TB/s floor assumes full-page transfer and no overhead; actual code/graph transfer not observed','CTA-local iterations not query barriers; shared traversal races can alter counterfactual paths','No GPU compute durations or issue/ready timestamps; floors cannot be added to measured mixed-stall GPU time'],'script_sha256':sha(__file__)}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2));print(json.dumps({'complete':True,'output':str(a.out),'latency_valid':False,'distinct_pages':len(pages)}))
if __name__=='__main__':main()
