"""Remote-only address accounting of completed real GPU ANN demand traces.
No GPU, native library loading, device replay, or timing simulation.
"""
import argparse, hashlib, heapq, json, socket, time
from pathlib import Path
assert socket.gethostname()=='kexin-server', 'All numerical analysis runs remotely only'
import numpy as np

P=4096; SECTOR=64; RECORD=132; FILE=1<<38

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dist(values):
    x=np.asarray(values,dtype=np.float64)
    return dict(mean=float(x.mean()),p50=float(np.quantile(x,.5)),p95=float(np.quantile(x,.95)),p99=float(np.quantile(x,.99)),min=float(x.min()),max=float(x.max()))
def write(path,x):path.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')

ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('/home/kexin/native-anns-io-diagnosis-20261118'));ap.add_argument('--tag',default='demand_diagnostic_v1');a=ap.parse_args()
summary_path=a.root/(a.tag+'_summary.json');summary=json.loads(summary_path.read_text());assert summary['complete'] and len(summary['results'])==1
case=a.root/summary['results'][0]['tag'];result_path=case/'results.json';manifest_path=case/'manifest.json'
result=json.loads(result_path.read_text());manifest=json.loads(manifest_path.read_text());assert result['complete'] and manifest['args']['demands']
rows=sorted(result['rows'],key=lambda r:r['descriptor_done_ns']);assert len(rows)==result['requests']==1024
assert len({r['rid'] for r in rows})==len(rows)
started=time.monotonic_ns();records=[];keys_by_rid={};coverage_by_rid={};inputs=[]
for row in rows:
    rid=int(row['rid']);path=case/f'request_{rid}_demands.npz'
    inputs.append(dict(path=path.name,sha256=sha(path)))
    with np.load(path,allow_pickle=False) as d:
        assert int(d['rid'])==rid and int(d['qid'])==int(row['qid'])
        keys=d['page_keys'];idx=d['page_indices'];within=d['within'];positions=d['positions']
        assert keys.dtype==np.dtype('uint64') and len(keys)==row['page_count']
        assert hashlib.sha256(keys.tobytes()).hexdigest()==row['page_key_sha256']
        assert hashlib.sha256(positions.tobytes()).hexdigest()==row['candidate_position_sha256']
        assert len(idx)==len(within)==len(positions)==row['candidate_count']
        assert np.all(keys[1:]>keys[:-1]) and np.all(keys//FILE<2)
        assert np.all((idx>=0)&(idx<len(keys))) and np.all((within>=0)&(within<P))
        base=keys[idx];cross=within+RECORD>P
        reconstructed=np.unique(np.r_[base,base[cross]+1]);assert np.array_equal(reconstructed,keys)
        # Namespace lives in the high address bits; adding record length never crosses files.
        starts=base*np.uint64(P)+within.astype('u8');ordered=np.sort(starts)
        assert np.all(ordered[1:]-ordered[:-1]>=RECORD), 'duplicate or overlapping record payload'
        first=starts//SECTOR;last=(starts+RECORD-1)//SECTOR
        sectors=np.unique(np.concatenate([(first+delta)[first+delta<=last] for delta in range(4)]))
        assert np.all(last-first<4) and np.array_equal(np.unique(sectors//64),keys)
        # Independent byte-range expansion on first 128 records verifies cross-page sector encoding.
        check=set()
        for v in starts[:128]:
            v=int(v);check.update(range(v//SECTOR,(v+RECORD-1)//SECTOR+1))
        subset=np.unique(np.concatenate([(first[:128]+delta)[first[:128]+delta<=last[:128]] for delta in range(4)]))
        assert check==set(map(int,subset))
        keys_by_rid[rid]=keys.copy()
        st=row['io_stats'];assert st['pages']==len(keys) and st['hits']==0 and st['error']==0
        req=int(len(keys))*P;actual=int(st['read_bytes']);assert actual>=req and actual%P==0
        # Reconstruct the unchanged cache=0 native coalescer, including gap coverage.
        spans=[];begin=prev=None;gap=int(manifest['args']['gap']);limit=int(manifest['args']['extent'])
        for key in map(int,keys):
            if begin is None:begin=prev=key;continue
            if key//FILE!=begin//FILE or key-prev-1>gap or key-begin>=limit:
                spans.append((begin,prev+1));begin=key
            prev=key
        if begin is not None:spans.append((begin,prev+1))
        assert len(spans)==st['extents'] and sum(e-b for b,e in spans)*P==actual
        coverage_by_rid[rid]=np.concatenate([np.arange(b,e,dtype='u8') for b,e in spans])
        rec=dict(rid=rid,qid=int(row['qid']),candidate_count=int(len(starts)),cross_page_records=int(cross.sum()),required_pages_4KiB=int(len(keys)),required_page_bytes=req,unique_sectors_64B=int(len(sectors)),sector_cover_bytes=int(len(sectors))*SECTOR,raw_useful_bytes=int(len(starts))*RECORD,actual_read_bytes=actual,gap_read_bytes=actual-req,actual_extents=int(st['extents']),descriptor_done_ns=int(row['descriptor_done_ns']),io_thread_start_ns=int(row['io_thread_start_ns']),io_return_ns=int(row['io_return_ns']))
        rec['raw_to_page_fraction']=rec['raw_useful_bytes']/req;rec['sector_to_page_fraction']=rec['sector_cover_bytes']/req;rec['sector_to_actual_fraction']=rec['sector_cover_bytes']/actual;rec['raw_to_actual_fraction']=rec['raw_useful_bytes']/actual
        rec['per_disk']=[dict(disk=d,required_pages_4KiB=int((keys//FILE==d).sum()),unique_sectors_64B=int((sectors//(FILE*64)==d).sum())) for d in (0,1)]
        records.append(rec)

# Freeze the measured ready/return intervals. Every page of every active query is
# optimistically reusable for its entire interval, even before submission or after
# its individual read completed. Count a new page once, regardless of owner count.
def overlap(start_field,owner_coverage=None):
    owner_coverage=keys_by_rid if owner_coverage is None else owner_coverage
    live={};heap=[];per=[];total=0;max_live=0;peak_pages=0
    for r in sorted(records,key=lambda r:(r[start_field],r['rid'])):
        t=r[start_field]
        while heap and heap[0][0]<=t:
            _,old=heapq.heappop(heap)
            for k in owner_coverage[old]:
                key=int(k);v=live[key]-1
                if v:live[key]=v
                else:del live[key]
        keys=keys_by_rid[r['rid']];duplicates=sum(int(k) in live for k in keys)
        multiplicity=sum(live.get(int(k),0) for k in keys)
        per.append(dict(rid=r['rid'],logical_duplicate_pages=duplicates,logical_duplicate_fraction=duplicates/len(keys),earlier_active_queries=len(heap),pairwise_matches_not_used=multiplicity))
        total+=duplicates;max_live=max(max_live,len(heap)+1)
        for k in owner_coverage[r['rid']]:key=int(k);live[key]=live.get(key,0)+1
        heapq.heappush(heap,(r['io_return_ns'],r['rid']));peak_pages=max(peak_pages,len(live))
    denominator=sum(r['required_pages_4KiB'] for r in records)
    return dict(start_field=start_field,end_field='io_return_ns',duplicate_logical_pages=total,total_logical_pages=denominator,fraction=total/denominator,duplicate_logical_bytes_4KiB=total*P,max_live_queries=max_live,peak_live_unique_pages=peak_pages,per_query_fraction=dist([p['logical_duplicate_fraction'] for p in per]),per_query_pages=dist([p['logical_duplicate_pages'] for p in per]),queries_with_overlap=sum(p['logical_duplicate_pages']>0 for p in per),per_query=per)

ready=overlap('descriptor_done_ns');adapter=overlap('io_thread_start_ns');gap_coverage=overlap('descriptor_done_ns',coverage_by_rid)
integer_metrics=['candidate_count','cross_page_records','required_pages_4KiB','required_page_bytes','unique_sectors_64B','sector_cover_bytes','raw_useful_bytes','actual_read_bytes','gap_read_bytes','actual_extents']
totals={k:sum(r[k] for r in records) for k in integer_metrics}
assert totals['actual_read_bytes']==result['io']['read_bytes'] and totals['required_pages_4KiB']==result['io']['page_requests'] and totals['actual_extents']==result['io']['extents']
ratios=dict(raw_to_required_page=totals['raw_useful_bytes']/totals['required_page_bytes'],sector_to_required_page=totals['sector_cover_bytes']/totals['required_page_bytes'],raw_to_actual_read=totals['raw_useful_bytes']/totals['actual_read_bytes'],sector_to_actual_read=totals['sector_cover_bytes']/totals['actual_read_bytes'],actual_to_required_page=totals['actual_read_bytes']/totals['required_page_bytes'],gap_fraction_actual=totals['gap_read_bytes']/totals['actual_read_bytes'])
out=dict(complete=True,host=socket.gethostname(),case=str(case),query_count=len(records),query_id_range=[min(r['qid'] for r in records),max(r['qid'] for r in records)],config=manifest['args'],script_sha256=sha(__file__),inputs=dict(summary_sha256=sha(summary_path),results_sha256=sha(result_path),manifest_sha256=sha(manifest_path),demands=inputs),totals=totals,ratios=ratios,per_query_distributions={k:dist([r[k] for r in records]) for k in integer_metrics+['raw_to_page_fraction','sector_to_page_fraction','raw_to_actual_fraction','sector_to_actual_fraction']},ready_interval_overlap=ready,adapter_interval_overlap=adapter,gap_inclusive_owner_coverage_overlap=gap_coverage,per_query=records,scope=['Real captured candidate addresses and measured host timestamps; no GPU work or device replay in this script.','Overlap is an optimistic logical-demand incidence bound under frozen measured ready/return intervals, not all true in-flight operations and not a throughput or tail-latency bound.','Main overlap matches required logical pages only; gap-inclusive owner coverage is reported separately and reconstructed from the exact cache=0 coalescer with byte/extent parity.','Individual page completions, actual cache membership, buffer release and legal fanout ownership are unavailable for all requests. Entire query intervals deliberately overestimate device-in-flight reuse.','64B sector union is a conditional aligned-address transfer lower bound for the same 132B records and existing layout. No HBF hardware measurement, protocol overhead, banking, cache hit, or sense count is inferred.','4KiB page union is actual required address coverage for the current page layout, not a claim that HBF physical sense granularity is 4KiB.','Measured read bytes include ordinary gap coalescing; gap=8 trades transfer amplification for fewer extents. No claim that removing gap bytes improves performance.'],elapsed_ns=time.monotonic_ns()-started)
output=a.root/(a.tag+'_address_analysis.json');write(output,out)
fmt=lambda x:f'{x:,.0f}'
text=f'''# 真实 ANNS demand 地址统计\n\n分析对象：{len(records)} 条 query（{out['query_id_range'][0]}–{out['query_id_range'][1]}），backend {manifest['args']['backend']}、{manifest['args']['inflight']} slots、cache=0、gap={manifest['args']['gap']}；全部 demand 哈希与结果行校验通过。脚本仅在远端做 CPU 地址统计，没有执行 GPU 或存储回放。\n\n|计数|总量|每 query 均值|p50|p99|\n|---|---:|---:|---:|---:|\n'''
for k,label in [('candidate_count','候选 records'),('required_pages_4KiB','所需 4KiB 页'),('unique_sectors_64B','唯一 64B sectors'),('raw_useful_bytes','132B record 有效字节'),('required_page_bytes','所需页覆盖字节'),('sector_cover_bytes','64B 地址覆盖字节'),('actual_read_bytes','实测读字节（含 gap）'),('gap_read_bytes','gap 额外读字节')]:
    d=out['per_query_distributions'][k];text+=f"|{label}|{fmt(totals[k])}|{fmt(d['mean'])}|{fmt(d['p50'])}|{fmt(d['p99'])}|\n"
text+=f'''\n当前布局中，record 有效字节占所需页覆盖字节 {ratios['raw_to_required_page']:.3%}；64B sector 覆盖占 {ratios['sector_to_required_page']:.3%}。实测读字节是所需页覆盖的 {ratios['actual_to_required_page']:.3f} 倍；其中 gap 占 {ratios['gap_fraction_actual']:.3%}。64B 覆盖占实测读字节 {ratios['sector_to_actual_read']:.3%}。这些比值量化地址粒度浪费；不能把减少的字节直接转换为吞吐收益，也不能据此声称 4KiB sensing 可被 64B sensing 替代。\n\n以 descriptor_done 为需求已知时刻、io_return 为结束，整批所有页在整个区间内都乐观地视为可复用。新增 query 的每个页最多计一次，不累加多个 owner。冻结本次实测调度后共有 {ready['duplicate_logical_pages']:,} 个新增页需求与更早 active query 重合，占 {ready['fraction']:.4%}；{ready['queries_with_overlap']} 条 query 存在重合，每 query 比例 p99={ready['per_query_fraction']['p99']:.4%}，最大同时在区间内 query={ready['max_live_queries']}。改用 io_thread_start 的敏感性结果为 {adapter['fraction']:.4%}。\n\n另将已有 query 的 gap 读覆盖也视为整个区间内可复用，得到 {gap_coverage['duplicate_logical_pages']:,} 页、{gap_coverage['fraction']:.4%} 的更宽机会计数；重建 coalescer 的 extent 数和 read_bytes 与每条实测完全一致。主计数只比较逻辑所需页，不能把它当作包含 gap 复用的全部机会。\n\n这个宽松计数让尚未提交、或已完成但整批未返回的页也参与匹配，因此不是全部真实 in-flight 去重收益。即使比例低于 1%，只能说**当前实测调度中的逻辑页重复机会有限**；不能给出尾延迟/QPS 上界，也不能推广到重新排序、更大并发或其他 workload。反之，存在重合也不等于合法地共享物理读：仍需逐 extent 提交/完成/释放和 fanout 成本。\n\n64B 统计按每条 record 的真实起始地址覆盖 [start,start+131]，对跨页部分一并计数，在 query 内求 sector 并集。其高位保留两个文件的 namespace。所需 4KiB 页由相同 record 地址重建，与 NPZ page_keys 完全一致。64B 只是相同 records/布局下以对齐 sector 传输的地址计数下界；不是 HBF 测量，不假设 bank buffer 命中或 sense 次数。HBF 的实际 sense 粒度、供给带宽和布局映射必须另行验证。\n\n完整逐 query 结果、均值/p50/p95/p99/min/max、输入哈希和范围限定见 `{output.name}`；复现脚本为 `analyze_real_demands.py`。\n'''
(a.root/(a.tag+'_address_analysis.md')).write_text(text)
print(json.dumps(dict(complete=True,query_count=len(records),totals=totals,ratios=ratios,ready_overlap={k:v for k,v in ready.items() if k!='per_query'},adapter_fraction=adapter['fraction'],gap_inclusive_owner_fraction=gap_coverage['fraction'],output=str(output)),indent=2))
