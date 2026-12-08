"""Remote CPU-only conditional sense replay preparation/execution.
Do not run during exclusive GPU performance windows. No E2E latency claim.
"""
import argparse,pathlib,json,hashlib,socket,subprocess
assert socket.gethostname().split('.')[0]=='cloudsys01','REMOTE CPU ONLY'
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--nav-manifest',type=pathlib.Path,required=True);p.add_argument('--terminal-manifest',type=pathlib.Path,required=True);p.add_argument('--placement',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--binary',type=pathlib.Path,required=True);p.add_argument('--banks',type=int,nargs='+',default=[256]);p.add_argument('--feed',choices=['vector','page'],required=True);p.add_argument('--split',choices=['training','calibration','test'],required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
def sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as f:
  for x in iter(lambda:f.read(8*1024**2),b''):h.update(x)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
n,t,pl=map(read,[a.nav_manifest,a.terminal_manifest,a.placement]);assert n['complete'] and t['complete'] and pl['complete'] and n['runtime_gate_passed'] and n['overflow']==0 and n['trace_passes_per_query']==1
assert n['event_schema']=='le_u32_query_cta_round_type_node_reserved_24bytes' and n['split']==t['split']==a.split and n['query_rows']==t['query_rows']
assert n['identity']==t['identity'] and n['parameters']==t['parameters'] and pl['training_query_rows']==[0,4096]
for key in ['dataset_manifest_sha256','query_sha256','graph_sha256','pq_artifact_manifest_sha256']:assert n['identity'][key]==pl['identity'][key]
for key in ['K','R','L','width','B','candidate_contract']:assert n['parameters'][key]==pl['parameters'][key]
assert n['parameters']['algo'].lower()==pl['parameters']['algo'].lower()
if a.split=='test':
 assert n['arm']==pl['arm'] and n['actual_placement_sha256']==pl['source_manifest_sha256'],'Test trace must have this actual arm placement, not fabricated shared path'
 trace_summary_path=a.nav_manifest.parent/'summary.json';trace_summary=read(trace_summary_path)
 assert trace_summary['complete'] and trace_summary['eligible'] and trace_summary['queries']==n['query_rows'] and all(x['recall']>=.96 for x in trace_summary['quality'])
 assert trace_summary['frozen_configuration']['placement_sha256']==pl['source_manifest_sha256'] and trace_summary['frozen_configuration']['arm']==pl['arm']
 assert a.feed==trace_summary['frozen_configuration']['feed'],'This replay uses actual raw-feed order, not an undeclared counterfactual feed'
qlo,qhi=n['query_rows'];allowed={'training':(0,4096),'calibration':(4096,4608),'test':(4608,8704)}[a.split];assert allowed[0]<=qlo<qhi<=allowed[1]
if (qlo,qhi)!=allowed:assert len(n['predeclared_subset_manifest_sha256'])==64 and n['predeclared_subset_manifest_sha256']==t['predeclared_subset_manifest_sha256']
assert t['invalid_id']==4294967295 and t['same_trace_search'];assert len(n['files'])==len(t['files'])
reps=n['representations'];N=reps['graph']['rows'];assert N==32000000 and all(x>0 for x in a.banks);a.out.mkdir(exist_ok=False)
source_hashes={str(p.resolve()):sha(p) for p in [a.nav_manifest,a.terminal_manifest,a.placement]};rep_lines=[]
if a.split=='test':source_hashes[str(trace_summary_path.resolve())]=sha(trace_summary_path)
for k in ['graph','code','raw']:
 f=pl['files'][k];path=pathlib.Path(f['path']);assert sha(path)==f['sha256'];source_hashes[str(path.resolve())]=f['sha256'];ids=np.fromfile(path,dtype='<u4');assert len(ids)==len(np.unique(ids))
 if k=='raw':size,stride,access=N*2048,2048,2048;grain=4096
 else:
  r=reps[k];assert r['access_contract_verified'] and r['layout']=='row_major_fixed_stride' and r['grain_bytes']==2097152;size,stride,access=r['logical_bytes'],r['row_stride_bytes'],r['row_access_bytes'];grain=2097152
 assert np.all(ids<(size+grain-1)//grain);rep_lines.append(f'{size} {stride} {access} {len(ids)} {path.resolve()}')
seen=np.zeros(qhi-qlo,bool);batches=[]
for i,(ef,tf) in enumerate(zip(n['files'],t['files'])):
 ep,tp=pathlib.Path(ef['path']),pathlib.Path(tf['path']);assert ef['query_offset']==0 and ef['payload_offset_bytes']==0 and ep.stat().st_size==ef['event_count']*24
 assert sha(ep)==ef['sha256'] and sha(tp)==tf['sha256'];source_hashes[str(ep.resolve())]=ef['sha256'];source_hashes[str(tp.resolve())]=tf['sha256']
 ids=np.load(tp) if tp.suffix=='.npy' else np.load(tp)['ids'];start=tf['query_offset'];end=start+tf['query_count'];assert ids.dtype==np.uint32 and ids.shape==(tf['query_count'],t['parameters']['R']) and qlo<=start<end<=qhi and not np.any(seen[start-qlo:end-qlo]);seen[start-qlo:end-qlo]=True
 valid=ids<N;assert np.all(valid|(ids==4294967295)) and np.all(valid.sum(axis=1)>=10) and valid.sum(axis=1).tolist()==tf['valid_counts'];assert all(len(np.unique(row[row<N]))==len(row[row<N]) for row in ids)
 # Production gather processes R in256-column chunks, sorted np.unique IDs/pages.
 # Vector feed may reference the same page twice for its two distinct vectors.
 refs=[]
 for col in range(0,ids.shape[1],256):
  x=ids[:,col:col+256];x=x[x<N]
  refs.append(np.unique(x).astype('<u8')//2 if a.feed=='vector' else np.unique(x//2).astype('<u8'))
 refs=np.concatenate(refs);rp=a.out/f'raw-pages-batch{i}.u64';refs.tofile(rp);source_hashes[str(rp.resolve())]=sha(rp);batches.append(f'{ep.resolve()} {ef["event_count"]} {rp.resolve()} {len(refs)} {start} {end}')
assert np.all(seen) and sum(x['event_count'] for x in n['files'])==n['event_count']
configs=[]
for banks in a.banks:
 for mapping in ['modulo','xor_fold']:
  for reset in [0,1]:
   cp=a.out/f'b{banks}-{mapping}-reset{reset}.cfg';cp.write_text('\n'.join([f'{banks} {mapping} {reset} {qlo} {qhi} {N}']+rep_lines+[str(len(batches))]+batches)+'\n');op=cp.with_suffix('.result.json');configs.append({'config':str(cp),'config_sha256':sha(cp),'output':str(op)})
m={'complete':True,'executed':False,'latency_valid':False,'split':a.split,'query_rows':[qlo,qhi],'arm':pl['arm'],'source_hashes':source_hashes,'binary_sha256':sha(a.binary),'configs':configs,'logical_sense_page_bytes':4096,'resident_graph_code_grain_bytes':2097152,'raw_feed':a.feed,'raw_chunk_candidates':256,'script_sha256':sha(__file__),'order_assumptions':['Original atomic log order per navigation batch is a conditional total order, not causal issue order','Raw requests follow navigation completion, actual chunk and sorted-dedup order','Resident raw references count deduplicated abstract gather references, not production cache_hit_requests per candidate; vector/page transfer bytes are separate','Both initial-cold batch-retained and reset-each-batch conditions;1/2/4LRU4KiBslots perbank','GPU caches/coalescing and changing crossCTA hash races are not modeled; never claim measured or counterfactual HBF latency']}
(a.out/'manifest.json').write_text(json.dumps(m,indent=2))
if a.execute:
 for item in configs:
  subprocess.run([str(a.binary),item['config'],item['output']],check=True);item['output_sha256']=sha(item['output'])
 m['executed']=True;(a.out/'manifest.json').write_text(json.dumps(m,indent=2))
print(json.dumps({'prepared':True,'executed':m['executed'],'manifest':str(a.out/'manifest.json'),'latency_valid':False}))
