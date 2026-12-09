"""Remote CPU-only typed/fair joint LFU baseline; actual train events, no oracle.
Graph/code event rows map to every intersected actual2MiB VMM chunk; terminal
candidate IDs map to logical4KiB raw pages. Scores count request occurrences,
not sensed pages, bandwidth, dependency waves, or predicted latency.
"""
import argparse,hashlib,json,socket,time
from pathlib import Path
assert socket.gethostname().split('.')[0] in ('cloudsys01','cloudsys02','kexin-server'),'REMOTE CPU ONLY'
import numpy as np
UNIT=4096;GRAIN=2*1024**2;TYPES=('code','graph','raw');QUERY_SHA='03f309697b65be79f8bfd11433691ad5339d18f425ab3b06835101c98e70d16b'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(16*1024**2),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rank(freq):
 ids=np.arange(len(freq),dtype=np.uint32);return ids[np.lexsort((ids,-freq))]
def add_rows(freq,nodes,stride,logical_bytes,grain=GRAIN,access_bytes=None):
 assert stride>0 and stride<=grain
 access_bytes=stride if access_bytes is None else access_bytes
 assert 0<access_bytes<=stride
 starts=nodes.astype('i8')*stride;ends=starts+access_bytes-1
 assert np.all(ends<logical_bytes)
 first=starts//grain;last=ends//grain
 np.add.at(freq,first,1);cross=last!=first;np.add.at(freq,last[cross],1)
def joint(freqs,capacity_units):
 # Ratios are exact integers scaled by512: raw frequency*512 versus big-page frequency.
 sizes={k:(1 if k=='raw' else GRAIN//UNIT) for k in TYPES}
 chunks=[]
 for ti,k in enumerate(TYPES):
  f=freqs[k];assert f.min()>=0 and f.max(initial=0)<np.iinfo('i8').max//512
  # Positive-frequency candidates first; deterministic zero-score fill follows.
  ids=np.flatnonzero(f);density=f[ids]*(512//sizes[k])
  chunks.append((density,np.full(len(ids),ti,'i1'),ids.astype('u4')))
 density=np.concatenate([z[0] for z in chunks]);typ=np.concatenate([z[1] for z in chunks]);ids=np.concatenate([z[2] for z in chunks])
 order=np.lexsort((ids,typ,-density));selected={k:[] for k in TYPES};used={k:set() for k in TYPES};left=capacity_units
 for j in order:
  k=TYPES[int(typ[j])];node=int(ids[j]);cost=sizes[k]
  if cost<=left:selected[k].append(node);used[k].add(node);left-=cost
  if left==0:break
 if left:
  for k in TYPES:
   for node in range(len(freqs[k])):
    if sizes[k]>left:break
    if node not in used[k]:selected[k].append(node);used[k].add(node);left-=sizes[k]
    if not left:break
   if not left:break
 assert left==0,'Cannot fill exact shared placement capacity'
 return {k:np.sort(np.asarray(v,'u4')) for k,v in selected.items()}
def toy():
 f=np.zeros(3,'i8');add_rows(f,np.array([1,2,1]),6,18,8);assert f.tolist()==[2,3,1],f
 fs={'code':np.array([1024,0]),'graph':np.array([1025,0]),'raw':np.r_[np.array([3]),np.zeros(1023,dtype='i8')]}
 s=joint(fs,513);assert s['graph'].tolist()==[0] and s['raw'].tolist()==[0] and not len(s['code'])
 tie={'code':np.array([512]),'graph':np.array([512]),'raw':np.ones(1024,'i8')};s=joint(tie,512);assert s['code'].tolist()==[0]
 assert rank(np.array([2,2,0])).tolist()==[0,1,2]
 print(json.dumps(dict(passed=True,checks=['straddling_rows_count_both_chunks','exact_density_integer_order','deterministic_type_and_id_ties','exact_equal_capacity','frequency_ties_ascending_ID'])));return
def main():
 p=argparse.ArgumentParser();p.add_argument('--nav-manifest',type=Path);p.add_argument('--terminal-manifest',type=Path);p.add_argument('--allocation-contract',type=Path);p.add_argument('--out',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:return toy()
 assert all([a.nav_manifest,a.terminal_manifest,a.allocation_contract,a.out]);t=time.time()
 nav=read(a.nav_manifest);term=read(a.terminal_manifest);contract=read(a.allocation_contract)
 for m in [nav,term]:assert m['complete'] is True and m['query_rows']==[0,4096]
 assert nav['overflow']==0 and nav['runtime_gate_passed'] is True
 assert nav['trace_passes_per_query']==1,'Joint graph/code/raw scores require one navigation pass per terminal query'
 assert nav['event_schema']=='le_u32_query_cta_round_type_node_reserved_24bytes'
 assert nav['identity']==term['identity'] and nav['parameters']==term['parameters'],'Nav and terminal events must describe one frozen search contract'
 assert nav['identity']['query_sha256']==QUERY_SHA
 for key in ['dataset_manifest_sha256','graph_sha256','pq_artifact_manifest_sha256']:assert len(nav['identity'][key])==64
 assert contract['shared_fixed_ledger_verified'] is True and contract['device_limit_bytes']==2*1024**3
 assert contract['host_pinned_limit_bytes']==16*1024**3 and 0<=contract['host_pinned_peak_bytes']<=contract['host_pinned_limit_bytes']
 assert contract['identity']==nav['identity'] and contract['parameters']==nav['parameters']
 proof=Path(contract['proof_path']);assert sha(proof)==contract['proof_sha256']
 cap=contract['placement_capacity_bytes'];fixed=contract['nonplacement_peak_bytes']
 reserve=contract['physical_reserve_bytes'];ledger=contract['device_ledger_limit_bytes']
 assert reserve>=0 and ledger>0 and ledger+reserve<=contract['device_limit_bytes']
 assert cap>0 and cap%UNIT==0 and fixed>=0 and cap+fixed<=ledger
 reps=nav['representations'];N=reps['graph']['rows'];assert N==32000000 and reps['code']['rows']==N
 for k in ['code','graph']:
  r=reps[k];assert r['layout']=='row_major_fixed_stride' and r['grain_bytes']==GRAIN
  assert r['logical_bytes']==N*r['row_stride_bytes'] and 0<r['row_access_bytes']<=r['row_stride_bytes']
  assert r['access_contract_verified'] is True
 freqs={k:np.zeros((reps[k]['logical_bytes']+GRAIN-1)//GRAIN,'i8') for k in ['code','graph']};freqs['raw']=np.zeros((N*2048+UNIT-1)//UNIT,'i8')
 event_counts={'graph':0,'code':0,'raw':0};seen_nav=np.zeros(4096,bool);source_files={};paths_seen=set()
 for record in nav['files']:
  path=Path(record['path']).resolve();assert str(path) not in paths_seen;paths_seen.add(str(path));assert sha(path)==record['sha256'];source_files[str(path)]=record['sha256']
  count=record['event_count'];offset=record['payload_offset_bytes'];assert count>=0 and offset>=0 and path.stat().st_size==offset+count*24
  x=np.memmap(path,mode='r',dtype='<u4',offset=offset,shape=(count,6))
  for lo in range(0,count,1000000):
   z=x[lo:lo+1000000];q=z[:,0].astype('i8')+record['query_offset'];assert np.all((q>=0)&(q<4096));seen_nav[q]=True
   assert np.all(np.isin(z[:,3],[1,2])) and np.all(z[:,4]<N) and np.all(z[:,5]==0)
   assert np.all(z[z[:,3]==1,2]>=1)
   for kind,typ in [('graph',1),('code',2)]:
    nodes=z[z[:,3]==typ,4];event_counts[kind]+=len(nodes);r=reps[kind];add_rows(freqs[kind],nodes,r['row_stride_bytes'],r['logical_bytes'],access_bytes=r['row_access_bytes'])
 assert seen_nav.all() and sum(event_counts.values())==nav['event_count'],'Incomplete or inconsistent training event coverage'
 seen_term=np.zeros(4096,bool)
 for record in term['files']:
  path=Path(record['path']).resolve();assert str(path) not in paths_seen;paths_seen.add(str(path));assert sha(path)==record['sha256'];source_files[str(path)]=record['sha256']
  ids=(np.load(path,allow_pickle=False) if path.suffix=='.npy' else np.load(path,allow_pickle=False)['ids']);start=record['query_offset'];count=record['query_count'];assert ids.shape==(count,term['parameters']['R'])
  assert 0<=start<start+count<=4096 and not seen_term[start:start+count].any();seen_term[start:start+count]=True
  assert term['invalid_id']==4294967295 and ids.dtype==np.uint32
  valid=ids<N;assert np.all(valid|(ids==term['invalid_id']))
  assert np.all(valid.sum(axis=1)>=10) and valid.sum(axis=1).tolist()==record['valid_counts']
  assert all(len(np.unique(row[row<N]))==len(row[row<N]) for row in ids)
  good=ids[valid];np.add.at(freqs['raw'],good.astype('i8')//2,1);event_counts['raw']+=len(good)
 assert seen_term.all()
 quotas=contract['quotas_bytes'];assert set(quotas)>=set(['code_heavy','nav_heavy','raw_heavy','balanced'])
 selections={};ranks={k:rank(freqs[k]) for k in TYPES}
 for name,budget in quotas.items():
  assert set(budget)==set(TYPES) and sum(budget.values())==cap,'Unequal placement capacity'
  selected={}
  for k in TYPES:
   grain=UNIT if k=='raw' else GRAIN;assert budget[k]>=0 and budget[k]%grain==0
   n=budget[k]//grain;assert n<=len(ranks[k]);selected[k]=np.sort(ranks[k][:n])
  selections[name]=selected
 selections['joint_ordinary_greedy']=joint(freqs,cap//UNIT)
 a.out.mkdir(parents=True,exist_ok=False);outputs={};metrics={}
 for k in TYPES:ranks[k].astype('<u4').tofile(a.out/(k+'_frequency_ranking.u32'));np.save(a.out/(k+'_frequency.npy'),freqs[k])
 for name,selected in selections.items():
  d=a.out/name;d.mkdir();charged=0;hits={}
  for k in TYPES:
   ids=selected[k];grain=UNIT if k=='raw' else GRAIN;charged+=len(ids)*grain;hits[k]=int(freqs[k][ids].sum());ids.astype('<u4').tofile(d/(k+'_chunks.u32'))
  assert charged==cap;metrics[name]=dict(charged_placement_bytes=charged,selected_counts={k:len(v) for k,v in selected.items()},training_request_occurrence_hits=hits,total_training_request_occurrence_hits=sum(hits.values()))
 for path in a.out.rglob('*'):
  if path.is_file():outputs[str(path.relative_to(a.out))]=dict(bytes=path.stat().st_size,sha256=sha(path))
 result=dict(complete=True,host=socket.gethostname(),scope='Training-only CPU LFU fairness baseline; no GPU, no calibration/test rows',identity=nav['identity'],parameters=nav['parameters'],query_rows=[0,4096],source_files=source_files,input_manifests={str(p.resolve()):sha(p) for p in [a.nav_manifest,a.terminal_manifest,a.allocation_contract]},representations=reps,raw_representation=dict(logical_page_bytes=4096,vector_bytes=2048,vectors_per_page=2,header_excluded=True),event_counts=event_counts,placement_capacity_bytes=cap,nonplacement_peak_bytes=fixed,physical_reserve_bytes=reserve,device_ledger_limit_bytes=ledger,device_limit_bytes=contract['device_limit_bytes'],metrics=metrics,files=outputs,ranking='Descending occurrence frequency, ascending ID ties; zeros retained for deterministic full-capacity fill',joint_rule='Greedy descending frequency/byte; exact integer ratio ties code then graph then raw, then ascending ID; skip if item does not fit remaining capacity; NOT optimal knapsack and NOT oracle',limitations=['Verified accessed row span mapped to chunks, not GPU memory transaction count','Occurrences are not sense events or miss waves','Vector feed and page feed share raw placement but have different transfer amplification; evaluate both separately','No latency weights or future-query knowledge; train occurrences only'],script_sha256=sha(__file__),seconds=time.time()-t)
 (a.out/'manifest.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(complete=True,out=str(a.out),metrics=metrics),indent=2))
if __name__=='__main__':main()
