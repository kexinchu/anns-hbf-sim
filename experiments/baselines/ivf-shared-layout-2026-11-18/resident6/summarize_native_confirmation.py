"""Complete-only audit/summary. Never selects or fits configurations."""
import socket,os
assert socket.gethostname()=='kexin-server'
os.environ['OPENBLAS_NUM_THREADS']='1'
import pathlib,json,hashlib,math,numpy as np,time
R=pathlib.Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6/native_confirmation');B=pathlib.Path('/data/bigann1b-gate');expected={'pq8x4':200000,'pq8x6':50000}
freeze='bc32b5fb3066b3bc0843776c1494e8374b635b46676b2df535c79b7e96a335ad';membership='56c5b0ab14f526bbab87f088ee164c0ca8f291ddbc07f36d67b14f35c724cc0e'
source={'source_sha256':'b5c6f9d83db3af10da2a6927b257e526a9b4c600326ce3726d533dde3108eea0','v6_source_sha256':'74d7b5be27a53b73faaa0bf88f58f445af9a8318c6086ad1e0d3a68f15f9807d','bounded_selector_sha256':'9c69e161526769ac3d8400c12c3e7d67cbe8440ac19defccc937a397af75b073','radix_source_sha256':'80a1574bc380e03af66ee74136b5138e05cb13de27f8a3f87353f8dc605d253c'}
payload=(R/'results.json').read_bytes();d=json.loads(payload);c=d['config'];rows=d['rows'];ids=np.array(c['query_ids'],'i8');planned=np.random.default_rng(20261118).permutation(np.arange(2000,10000))[128:1152]
assert len(rows)==2048,'incomplete confirmation: no quality analysis allowed';assert len(ids)==1024 and np.array_equal(ids,planned);assert c['freeze_sha256']==freeze and c['query_ids_sha256']==membership and c['source_hashes']==source;assert c['widths']=={k:[v] for k,v in expected.items()}
assert len({(z['model'],z['qid']) for z in rows})==2048
for key in expected:assert {z['qid'] for z in rows if z['model']==key}==set(ids)
assert set(z['model'] for z in rows)==set(expected)
paired_rows={(z['model'],z['qid']):z for z in rows}
for qi in ids:
 left,right=paired_rows['pq8x4',int(qi)],paired_rows['pq8x6',int(qi)];assert left['routed_vectors']==right['routed_vectors'] and left['route_cells_sha256']==right['route_cells_sha256']
assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==membership
assert c['book_content_sha256']=={'pq8x4':'8b110e90f580c5ed238046889819c954b29102db98d0f12494103d1c7faef363','pq8x6':'bc622d5627ced707de2687966835bc97e8aa85966d5f406ed6bac9793b5aad83'}
meta_path=B/'imi-layout.npz';assert hashlib.sha256(meta_path.read_bytes()).hexdigest()==c['layout_sha256'];meta=np.load(meta_path);counts,offsets=meta['counts'],meta['offsets'];gt=np.memmap(B/'gt.bin','<u4','r',offset=8,shape=(10000,100));queries=np.memmap(B/'query.bin','u1','r',offset=8,shape=(10000,128));base=np.memmap(B/'base.bin','u1','r',offset=8,shape=(1000000000,128));start=time.monotonic();audited=0
for row in rows:
 key=row['model'];qid=int(row['qid']);requested=expected[key];v=row['widths'][str(requested)];actual=int(v['actual_R']);assert actual==min(requested,row['routed_vectors']) and v['requested_R']==requested;assert v['warm_graph_scores_and_positions_equal']
 with np.load(R/key/f'q{qid}.npz') as z:
  cells=z['route_cells'].astype('i8');ends=z['ends'].astype('i8');positions=z[f'r{requested}_positions'];addresses=z[f'r{requested}_raw_addresses'];original=z[f'r{requested}_original_ids'];top=z[f'r{requested}_top10_ids']
 assert len(cells)==317 and len(np.unique(cells))==317;assert np.array_equal(ends,np.r_[0,np.cumsum(counts[cells])]);assert ends[-1]==row['routed_vectors'];assert len(positions)==len(addresses)==len(original)==actual
 assert positions.min()>=0 and positions.max()<ends[-1]
 if not np.all(np.diff(positions.astype('i8'))>0):assert len(np.unique(positions))==actual
 assert hashlib.sha256(positions.tobytes()).hexdigest()==v['selected_positions_sha256'];assert hashlib.sha256(addresses.tobytes()).hexdigest()==v['raw_addresses_sha256'];ci=np.searchsorted(ends,positions,side='right')-1;local=positions-ends[ci];cell=cells[ci];physical=(cell%2)*(1<<50)+offsets[cell].astype('i8')*4096+local*132;assert np.array_equal(physical,addresses)
 pages=addresses//4096;cross=addresses%4096+132>4096;assert len(np.unique(np.r_[pages,pages[cross]+1]))==v['raw_pages'];assert np.array_equal(top,np.array(v['exact_top10_ids']));assert np.isin(top,original).all()
 ex=np.square(base[top].astype('i4')-queries[qid].astype('i4')).sum(1);assert np.array_equal(ex,np.array(v['exact_top10_distances']));assert np.array_equal(np.lexsort((top,ex)),np.arange(len(top)))
 threshold=int(np.square(base[gt[qid,9]].astype('i4')-queries[qid].astype('i4')).sum());assert threshold==row['gt_distance_threshold'];strict=np.isin(top,gt[qid,:10]).sum()/10;tie=np.count_nonzero(ex<=threshold)/10;assert abs(strict-v['strict_id_recall'])<1e-12 and abs(tie-v['distance_threshold_recall'])<1e-12;audited+=1
ordered={key:{z['qid']:z['widths'][str(expected[key])] for z in rows if z['model']==key} for key in expected};values={key:np.array([ordered[key][int(q)]['strict_id_recall'] for q in ids]) for key in expected};summary={}
def wilson(k,n):
 p=k/n;z=1.959963984540054;den=1+z*z/n;mid=(p+z*z/(2*n))/den;rad=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return [mid-rad,mid+rad]
for key in expected:
 x=values[key];record=[ordered[key][int(q)] for q in ids];fraction=float(np.mean(x>=.9));summary[key]={'requested_R':expected[key],'mean_strict_id_recall':float(x.mean()),'mean_distance_threshold_recall':float(np.mean([z['distance_threshold_recall'] for z in record])),'fraction_query_strict_recall_ge_09':fraction,'successes_ge_09':int(np.count_nonzero(x>=.9)),'fraction_wilson95':wilson(int(np.count_nonzero(x>=.9)),len(x)),'joint_point_gate':bool(x.mean()>=.95 and fraction>=.90),'mean_raw_pages':float(np.mean([z['raw_pages'] for z in record])),'min_actual_R':min(z['actual_R'] for z in record),'capped_queries':sum(z['actual_R']<expected[key] for z in record)}
a=values['pq8x4'];b=values['pq8x6'];delta=b-a;df=(b>=.9).astype('f8')-(a>=.9);rng=np.random.default_rng(20261118);boot=np.empty((5000,2))
for j in range(5000):pick=rng.integers(0,1024,1024);boot[j]=[delta[pick].mean(),df[pick].mean()]
out={'scope':'Complete frozen1024 nativeGPUcandidate/CPUexactintegerrawrerank confirmation withinfixed4B/6Bfamily only; noGPUrawruntime, GPUrawselection, orE2E claim. Pointgate unchanged; intervals uncertainty only. Top10 distance/order/membership and trace mapping audited; fullselectedraw-ranking correctness relies frozenrunner source audit.','input_sha256':hashlib.sha256(payload).hexdigest(),'freeze_sha256':freeze,'membership_sha256':membership,'source_hashes':source,'audited_model_queries':audited,'audit_seconds':time.monotonic()-start,'summary':summary,'paired_six_minus_four':{'mean_recall_delta':float(delta.mean()),'mean_recall_delta_bootstrap95':np.quantile(boot[:,0],[.025,.975]).tolist(),'fraction_delta':float(df.mean()),'fraction_delta_bootstrap95':np.quantile(boot[:,1],[.025,.975]).tolist()},'book_hashes':c['book_content_sha256']}
tmp=R/'complete_summary.tmp';tmp.write_text(json.dumps(out,indent=2));tmp.replace(R/'complete_summary.json');print(json.dumps(out,indent=2))
