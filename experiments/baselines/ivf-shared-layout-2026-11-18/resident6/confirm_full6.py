"""Full frozen IMI codes, all routed candidates; validation first, confirmation gated."""
import socket
assert socket.gethostname()=='kexin-server'
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np,faiss,pathlib,json,time,argparse,hashlib
p=argparse.ArgumentParser();p.add_argument('--split',choices=['validation','confirmation'],default='validation');p.add_argument('--queries',type=int,default=1024);a=p.parse_args();assert a.split=='confirmation', 'confirmation-only runner'
r=pathlib.Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');base=pathlib.Path('/data/bigann1b-gate');assert (r/'full_pq8x6_complete.json').exists();faiss.omp_set_num_threads(2)
if a.split=='confirmation':assert (r/'full6_quality_cost_frozen.json').exists()
m=np.load(base/'imi-layout.npz');cnt,offs=m['counts'],m['offsets'];coarse=np.load(base/'imi-centers.npz')['centers'];norm=(coarse**2).sum(2);starts=[np.r_[0,np.cumsum(cnt[d::2])] for d in (0,1)]
folders=[base/'imi-runs',pathlib.Path('/home/kexin/bigann1b-imi-runs')];raw=[np.memmap(f/'cells.bin','u1','r') for f in folders];dt=np.dtype([('id','<u4'),('v','u1',128)])
codes={'pq8x4':[np.memmap(f/'residual-filter.bin','u1','r').reshape(-1,4) for f in folders],'pq8x6':[np.memmap(r/f'full_pq8x6_file{d}.bin','u1','r').reshape(-1,6) for d in (0,1)]}
strong_pq=faiss.read_ProductQuantizer(str(r/'pq8x6.faiss'));strong_centroids=np.load(r/'pq8x6_centroids_canonical.npy').ravel().copy();assert np.array_equal(strong_centroids,faiss.vector_to_array(strong_pq.centroids));assert hashlib.sha256(strong_centroids.tobytes()).hexdigest()==json.loads((r/'pq8x6_centroids_canonical.json').read_text())['content_sha256'];assert np.isfinite(strong_centroids).all()
books={'pq8x4':np.load(base/'residual-filter-subcenters.npy').reshape(8,16,16),'pq8x6':strong_centroids.reshape(8,64,16)}
queries=np.memmap(base/'query.bin','u1','r',offset=8,shape=(10000,128));gt=np.memmap(base/'gt.bin','<u4','r',offset=8,shape=(10000,100))
basevectors=np.memmap(base/'base.bin','u1','r',offset=8,shape=(1000000000,128))
ids=np.arange(2000) if a.split=='validation' else np.random.default_rng(20261118).permutation(np.arange(2000,10000))[128:]
ids=ids[:a.queries];membership={'split':a.split,'query_ids':ids.tolist(),'ids_sha256':hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),'prior_exposure':'public queries appeared in older benchmarks; first128 inspected currentscreen excluded from new confirmation; older public benchmark exposure remains'}
(r/f'full6_{a.split}_membership.json').write_text(json.dumps(membership,indent=2))
path=r/f'full6_{a.split}.json';out=json.loads(path.read_text()) if path.exists() else {'scope':'full actual code files; full317cell routed universe; GPU residency not measured','queries':[]};done={z['qid'] for z in out['queries']}
widths={'pq8x4':[50000,60000],'pq8x6':[10000,20000,30000,50000]}
selection=json.loads((r/'full6_quality_cost_frozen.json').read_text());widths=selection['widths'];cascade_configs=selection.get('cascade',[]);trace_dir=r/'full6_confirmation_traces';trace_dir.mkdir(exist_ok=True)
config={'script_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'four_byte_book_sha256':hashlib.sha256((base/'residual-filter-subcenters.npy').read_bytes()).hexdigest(),'stored_four_byte_files':[{'bytes':(f/'residual-filter.bin').stat().st_size,'mtime_ns':(f/'residual-filter.bin').stat().st_mtime_ns} for f in folders],'six_byte_centroid_sha256':hashlib.sha256(strong_centroids.tobytes()).hexdigest(),'shortlist_cap':'min(requested,available)','widths':widths,'nprobe':317,'cascade_W':[60000,100000,200000],'cascade_R':[10000,20000,30000],'codebook_sha256':hashlib.sha256((r/'pq8x6.faiss').read_bytes()).hexdigest(),'layout_sha256':hashlib.sha256((base/'imi-layout.npz').read_bytes()).hexdigest(),'query_ids_sha256':membership['ids_sha256'],'frozen_selection_sha256':hashlib.sha256((r/'full6_quality_cost_frozen.json').read_bytes()).hexdigest(),'cascade_configs':cascade_configs,'tie_rule':'exact L2 then original ID'}
if 'config' in out:assert out['config']==config, 'resume configuration changed'
else:assert not out['queries'];out['config']=config
def choose(score,requested):
 k=min(int(requested),len(score));threshold=np.partition(score,k-1)[k-1];chosen=np.r_[np.flatnonzero(score<threshold),np.flatnonzero(score==threshold)[:k-np.count_nonzero(score<threshold)]];assert len(chosen)==k;chosen.sort();return chosen
for qi in ids:
 if int(qi) in done:continue
 t=time.monotonic();q=queries[qi].astype('f4');dist=[norm[h]-2*coarse[h]@q[h*64:(h+1)*64] for h in (0,1)];d=(dist[0][:,None]+dist[1][None,:]).ravel();cells=np.argpartition(d,316)[:317];sizes=cnt[cells];ends=np.r_[0,np.cumsum(sizes)];n=int(ends[-1]);scores={k:np.empty(n,'f4') for k in codes}
 for j,c in enumerate(cells):
  num=int(cnt[c]);start=int(starts[c%2][c//2]);center=np.r_[coarse[0,c//1024],coarse[1,c%1024]];qr=(q-center).reshape(8,16)
  for key in codes:
   packed=codes[key][c%2][start:start+num];bits=4 if key=='pq8x4' else 6;table=np.square(books[key]-qr[:,None,:]).sum(2);s=np.zeros(num,'f4')
   for sub in range(8):
    bit=sub*bits;byte=bit//8;shift=bit%8;label=packed[:,byte].astype('uint16')>>shift
    if shift+bits>8:label|=packed[:,byte+1].astype('uint16')<<(8-shift)
    label&=(1<<bits)-1;s+=table[sub,label]
   scores[key][ends[j]:ends[j+1]]=s
 trace={'route_cells':cells,'query_id':np.array(qi),'query':queries[qi].copy()};gt_threshold=float(np.square(basevectors[gt[qi,9]].astype('f4')-q).sum());row={'qid':int(qi),'routed_vectors':n,'models':{},'pages':{},'tieaware':{},'gt_distance_threshold':gt_threshold,'actual_candidates':{}}
 for key,s in scores.items():
  row['models'][key]={};row['pages'][key]={};row['tieaware'][key]={}
  for k in widths[key]:
   chosen=choose(s,k);actual_k=len(chosen);row['actual_candidates'][f'{key}_r{k}']=actual_k
   cellidx=np.searchsorted(ends,chosen,side='right')-1;local=chosen-ends[cellidx];rid=np.empty(actual_k,'u4');ex=np.empty(actual_k,'f4');address=np.empty(actual_k,'i8')
   for j in np.unique(cellidx):
    mask=cellidx==j;c=int(cells[j]);off=int(offs[c])*4096;records=raw[c%2][off:off+int(cnt[c])*132].view(dt)[local[mask]];rid[mask]=records['id'];ex[mask]=np.square(records['v'].astype('f4')-q).sum(1);address[mask]=(c%2)*(1<<50)+off+local[mask]*132
   trace[f'{key}_r{k}_positions']=chosen;trace[f'{key}_r{k}_raw_addresses']=address;trace[f'{key}_r{k}_ids']=rid;top=np.lexsort((rid,ex))[:10];row['models'][key][str(k)]=float(np.isin(rid[top],gt[qi,:10]).sum()/10);row['tieaware'][key][str(k)]=float(np.count_nonzero(ex[top]<=gt_threshold)/10);pages=address//4096;cross=address%4096+132>4096;row['pages'][key][str(k)]=int(len(np.unique(np.r_[pages,pages[cross]+1])))
 # Cascades are validation-only until explicitly frozen; no confirmation tuning.
 if cascade_configs:
  row['cascade']={};row['weak_ceiling']={}
  for w in sorted({int(c['W']) for c in cascade_configs}):
   weak=scores['pq8x4'];selected=choose(weak,w);actual_w=len(selected);row['actual_candidates'][f'weak_{w}']=actual_w
   cellidx=np.searchsorted(ends,selected,side='right')-1;local=selected-ends[cellidx];rid=np.empty(actual_w,'u4');ex=np.empty(actual_w,'f4');address=np.empty(actual_w,'i8')
   for j in np.unique(cellidx):
    mask=cellidx==j;c=int(cells[j]);off=int(offs[c])*4096;records=raw[c%2][off:off+int(cnt[c])*132].view(dt)[local[mask]];rid[mask]=records['id'];ex[mask]=np.square(records['v'].astype('f4')-q).sum(1);address[mask]=(c%2)*(1<<50)+off+local[mask]*132
   top=np.lexsort((rid,ex))[:10];row['weak_ceiling'][str(w)]={'recall':float(np.isin(rid[top],gt[qi,:10]).sum()/10),'tieaware':float(np.count_nonzero(ex[top]<=gt_threshold)/10)}
   strong=scores['pq8x6'][selected];trace[f'weak_{w}_positions']=selected;trace[f'weak_{w}_raw_addresses']=address
   for k in sorted({int(c['R']) for c in cascade_configs if int(c['W'])==w}):
    chosen=choose(strong,k)
    trace[f'w{w}_r{k}_positions']=selected[chosen];trace[f'w{w}_r{k}_raw_addresses']=address[chosen];trace[f'w{w}_r{k}_ids']=rid[chosen];exacttop=chosen[np.lexsort((rid[chosen],ex[chosen]))[:10]];ad=address[chosen];pages=ad//4096;cross=ad%4096+132>4096
    row['cascade'][f'w{w}_r{k}']={'actual_W':actual_w,'actual_R':len(chosen),'recall':float(np.isin(rid[exacttop],gt[qi,:10]).sum()/10),'tieaware':float(np.count_nonzero(ex[exacttop]<=gt_threshold)/10),'raw_pages':int(len(np.unique(np.r_[pages,pages[cross]+1])))}
 np.savez_compressed(trace_dir/f'q{int(qi)}.npz',**trace);row['seconds']=time.monotonic()-t;out['queries'].append(row);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2));tmp.replace(path);print(json.dumps(row),flush=True)
