"""CPU-only physical-address byte unions; no GPU or storage-vector reads."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import hashlib,json,shutil,socket
import numpy as np
assert socket.gethostname()=='kexin-server'
P=Path('/home/kexin/anns-distance-shapes-20261119/bigann-fixed-r20000')
T=Path('/home/kexin/native-anns-io-diagnosis-20261118/demand_diagnostic_v1_quality')
m=json.loads((P/'manifest.json').read_text());assert m['complete']
results=json.loads((T/'results.json').read_text());rows=sorted(results['rows'],key=lambda x:x['rid'])
assert hashlib.sha256((T/'results.json').read_bytes()).hexdigest()==m['source_hashes'][str(T/'results.json')]
ids=np.load(P/'ids.npy',mmap_mode='r')
def occupancy(starts,length):
 # Every original interval is shorter than a page. Split at page boundaries,
 # then de-overlap by interval union before reducing byte counts by page.
 # start carries file namespace in bits >=50; it never crosses namespaces.
 starts=np.asarray(starts,dtype='i8');ends=starts+length;boundary=(starts//4096+1)*4096;cross=ends>boundary
 a=np.r_[starts,boundary[cross]];b=np.r_[np.minimum(ends,boundary),ends[cross]]
 order=np.argsort(a,kind='stable');a=a[order];b=b[order]
 prev=np.r_[np.int64(-1),np.maximum.accumulate(b)[:-1]]
 contribution=np.maximum(b-np.maximum(a,prev),0)
 page=a//4096;keys,first=np.unique(page,return_index=True);n=np.add.reduceat(contribution,first)
 assert np.all((n>=0)&(n<=4096))
 return keys.astype('u8'),n.astype('i4')
def stats(v):
 a=np.asarray(v);return dict(sum=int(a.sum()) if np.issubdtype(a.dtype,np.integer) else float(a.sum()),mean=float(a.mean()),p50=float(np.median(a)),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),min=float(a.min()),max=float(a.max()))
outrows=[];all_occ=[];trace_hash=hashlib.sha256()
for row in rows:
 rid=row['rid'];f=T/f'request_{rid}_demands.npz';trace_hash.update(hashlib.sha256(f.read_bytes()).digest())
 with np.load(f) as z:
  keys=z['page_keys'];pi=z['page_indices'];within=z['within'];R=len(z['positions']);qid=int(z['qid'])
 assert R==20000 and qid==row['qid']
 assert hashlib.sha256(keys.tobytes()).hexdigest()==row['page_key_sha256']
 # page_key=file*2^38 + local_page; multiplying by4096 gives disjoint
 # file byte namespaces with file*2^50. This is the existing SSD layout only.
 starts=keys[pi].astype('i8')*4096+within
 pk,occ=occupancy(starts,132);vk,vocc=occupancy(starts+4,128);ik,iocc=occupancy(starts,4)
 assert np.array_equal(pk,keys),'full address union differs from required-page trace'
 records=int(occ.sum());vec=int(vocc.sum());idbytes=int(iocc.sum());assert records==vec+idbytes
 pagebytes=int(len(pk)*4096)
 outrows.append(dict(rid=rid,qid=qid,candidate_occurrences=R,unique_candidate_ids=int(len(np.unique(ids[rid]))),unique_record_starts=int(len(np.unique(starts))),duplicate_record_start_occurrences=int(R-len(np.unique(starts))),record_overlap_saved_bytes=int(R*132-records),cross_page_record_occurrences=int(np.sum(within+132>4096)),raw_vector_union_bytes=vec,id_union_bytes=idbytes,record_union_bytes=records,required_unique_4k_pages=len(pk),required_4k_page_bytes=pagebytes,actual_nvme_read_bytes=int(row['io_stats']['read_bytes']),gap_overread_bytes=int(row['io_stats']['read_bytes'])-pagebytes,raw_vector_page_efficiency=vec/pagebytes,record_page_efficiency=records/pagebytes,raw_vector_plus_id_nominal_bytes=R*132,query_vector_bytes=128,required_page_occupancy=stats(occ)))
 all_occ.append(occ)
fields=['candidate_occurrences','unique_candidate_ids','unique_record_starts','duplicate_record_start_occurrences','record_overlap_saved_bytes','cross_page_record_occurrences','raw_vector_union_bytes','id_union_bytes','record_union_bytes','required_unique_4k_pages','required_4k_page_bytes','actual_nvme_read_bytes','gap_overread_bytes','raw_vector_page_efficiency','record_page_efficiency']
summary={k:stats([r[k] for r in outrows]) for k in fields};po=np.concatenate(all_occ)
j=dict(complete=True,queries=len(rows),rows=outrows,summary=summary,all_required_page_occupancy_bytes=stats(po),weighted_record_page_efficiency=summary['record_union_bytes']['sum']/summary['required_4k_page_bytes']['sum'],weighted_raw_vector_page_efficiency=summary['raw_vector_union_bytes']['sum']/summary['required_4k_page_bytes']['sum'],source_result_sha256=hashlib.sha256((T/'results.json').read_bytes()).hexdigest(),trace_sha256_concat_digest=trace_hash.hexdigest(),definitions=dict(raw_vector='Physical byte union of [record_start+4,record_start+132), retaining file namespace.',record='Physical byte union of [record_start,record_start+132); ID plus128 vector bytes, duplicate/overlapping addresses counted once.',required_4k='4096 times unique existing SSD-trace pages covering the record union; includes cross-page records, excludes gap overread.',actual_nvme='Measured source-run read bytes including legal coalescer gap overread.',query='128 bytes per query, reported separately; not part of candidate-supply numerators.'),scope='CPU address accounting, not measured HBF transactions, sensing granularity, bank mapping or transfer time. Ratios of sums and means of per-query efficiencies are distinct. Crossquery temporal reuse is not assumed. GPU service crossover may use these as separately labeled byte scenarios, not interchangeable bandwidth demand.')
(P/'byte_accounting.json').write_text(json.dumps(j,indent=2));shutil.copy2(__file__,P/'analyze_bytes.py')
lines=['# Actual candidate byte accounting','',f"All {len(rows)} real queries have fixed R=20000 and D=128. Physical addresses preserve both file namespaces. Interval unions split132-byte records at4-KiB boundaries and de-overlap before counting; duplicate records are not implicitly counted twice.",'','|Definition|Mean bytes/query|p50|p99|','|---|---:|---:|---:|']
for k in ['raw_vector_union_bytes','id_union_bytes','record_union_bytes','required_4k_page_bytes','actual_nvme_read_bytes','gap_overread_bytes']:
 s=summary[k];lines.append(f"|{k}|{s['mean']:.3f}|{s['p50']:.0f}|{s['p99']:.2f}|")
lines+=['',f"Mean required unique pages: {summary['required_unique_4k_pages']['mean']:.6f}. Across all required page occurrences, record-byte occupancy is {j['weighted_record_page_efficiency']*100:.6f}% and raw-vector-only occupancy is {j['weighted_raw_vector_page_efficiency']*100:.6f}%. Mean of per-query record-page efficiency is separately {summary['record_page_efficiency']['mean']*100:.6f}%.",'',f"Duplicate record-start occurrences: {summary['duplicate_record_start_occurrences']['sum']}; overlap-deduplicated bytes: {summary['record_overlap_saved_bytes']['sum']}. Thus R×132 happens to equal the verified union here; it was not assumed. Cross-page record occurrences total {summary['cross_page_record_occurrences']['sum']}, mean {summary['cross_page_record_occurrences']['mean']:.3f}/query.",'','The vector-only numerator is128 bytes per distinct physical vector; the record numerator additionally includes its4-byte original ID. The query itself adds128 bytes/query separately. Required4-KiB pages and actual gap-inclusive NVMe reads are different supply scenarios. Page occupancy is a byte union, not a count of record start slots.','', 'For later measured resident-GPU service comparisons, report vector-only, full-record, and required-page bandwidth crossovers separately, using matching query/batch aggregation. These byte counts do not establish HBF bus traffic:4 KiB is the present SSD trace read granularity/layout, not an assumed HBF physical page, sensing unit, bank mapping or legal partial-read policy. Do not infer a shared HBF mapping or transfer the NVMe gap overread to it.','', 'Per-query counts, page-occupancy distribution, ratio-of-sums and per-query-efficiency distributions, input digests and exact definitions are preserved in byte_accounting.json. This calculation read trace metadata and exported IDs only; no GPU or vector-storage replay ran.']
(P/'byte_accounting.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:16]),flush=True)
