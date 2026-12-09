#!/usr/bin/env python3
"""CPU-only, read-only CUPTI interval union and fixed-policy byte lower bound."""
import argparse,collections,hashlib,json,sqlite3
from pathlib import Path

def union(intervals):
    result=[]
    for start,end in sorted(intervals):
        if end<=start:continue
        if result and start<=result[-1][1]:result[-1][1]=max(end,result[-1][1])
        else:result.append([start,end])
    return result

def length(intervals):return sum(end-start for start,end in union(intervals))

def intersection(a,b):
    a,b=union(a),union(b);i=j=0;out=[]
    while i<len(a) and j<len(b):
        lo=max(a[i][0],b[j][0]);hi=min(a[i][1],b[j][1])
        if hi>lo:out.append([lo,hi])
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return out

def memory_audit(config):
    if 'context_free' in config:
        initial=config['context_free'][1]-config['context_free'][0]
        ready=config['ready_memory'];free,total=ready['cuda_free_total']
        used=total-free;declared=ready['current']
    else:
        initial=config['ready_stats']['initial_context']
        used=config['ready_stats']['physical_used'];declared=config['ready_stats']['current']
    return dict(initial_whole_device_used_bytes=initial,ready_whole_device_used_bytes=used,
                ready_algorithm_rmm_current_bytes=declared,
                ready_whole_device_minus_algorithm_bytes=used-declared,
                scope='cudaMemGetInfo is whole-device occupancy, not this-process context accounting; residual includes untracked/context/other-process allocations and does not identify their owners')

def profile(sqlite_path,config_path,range_label,monitor=None):
    con=sqlite3.connect('file:'+str(sqlite_path.resolve())+'?mode=ro',uri=True);con.row_factory=sqlite3.Row
    strings=dict(con.execute('SELECT id,value FROM StringIds'))
    matches=[x for x in con.execute('SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL')
             if (x['text'] or strings.get(x['textId']))==range_label]
    assert len(matches)==1,(sqlite_path,range_label,len(matches))
    nvtx=matches[0];start,end=nvtx['start'],nvtx['end'];pid=nvtx['globalTid']&~((1<<24)-1)
    proc=con.execute('SELECT pid,name FROM PROCESSES WHERE globalPid=?',(pid,)).fetchone()
    assert proc is not None
    tables={x[0] for x in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    records={};intervals={}
    for key,table in [('kernel','CUPTI_ACTIVITY_KIND_KERNEL'),('memcpy','CUPTI_ACTIVITY_KIND_MEMCPY'),('memset','CUPTI_ACTIVITY_KIND_MEMSET')]:
        rows=[] if table not in tables else list(con.execute(f'SELECT * FROM {table} WHERE globalPid=? AND end>? AND start<?',(pid,start,end)))
        records[key]=rows;intervals[key]=[(max(start,x['start']),min(end,x['end'])) for x in rows]
    devices=sorted({x['deviceId'] for rs in records.values() for x in rs});assert len(devices)==1,devices
    k,m,s=intervals['kernel'],intervals['memcpy'],intervals['memset']
    combined=union(k+m+s);kernel_copy=intersection(k,m);window=end-start
    labels={x['id']:x['label'] for x in con.execute('SELECT * FROM ENUM_CUDA_MEMCPY_OPER')}
    copies={}
    for kind in sorted({x['copyKind'] for x in records['memcpy']}):
        rr=[x for x in records['memcpy'] if x['copyKind']==kind]
        copies[labels.get(kind,str(kind))]=dict(count=len(rr),bytes=sum(x['bytes'] for x in rr),union_ns=length([(max(start,x['start']),min(end,x['end'])) for x in rr]))
    groups=collections.defaultdict(list)
    for x in records['kernel']:groups[strings[x['shortName']]].append((max(start,x['start']),min(end,x['end'])))
    grouped=sorted([dict(name=name,count=len(ii),duration_sum_ns=sum(y-x for x,y in ii),union_ns=length(ii)) for name,ii in groups.items()],key=lambda x:x['duration_sum_ns'],reverse=True)
    total=length(combined);stats=dict(window_ns=window,kernel_union_ns=length(k),memcpy_union_ns=length(m),memset_union_ns=length(s),kernel_memcpy_overlap_ns=length(kernel_copy),kernel_or_memcpy_union_ns=length(k+m),target_activity_union_ns=total,no_recorded_target_activity_ns=window-total)
    stats['kernel_fraction_of_window']=stats['kernel_union_ns']/window
    stats['target_activity_fraction_of_window']=total/window
    # Independently check union/inclusion-exclusion and that clipping is bounded.
    assert length(k+m)==length(k)+length(m)-length(kernel_copy)
    assert all(0<=stats[key]<=window for key in ['kernel_union_ns','memcpy_union_ns','target_activity_union_ns','no_recorded_target_activity_ns'])
    result=dict(sqlite=str(sqlite_path),sqlite_sha256=hashlib.sha256(sqlite_path.read_bytes()).hexdigest(),range_label=range_label,range_start_ns=start,range_end_ns=end,pid=proc['pid'],global_pid=pid,device_ids=devices,stats=stats,record_counts={key:len(val) for key,val in records.items()},memcpy_kinds=copies,kernel_groups=grouped,merged_intervals_ns={key:union(val) for key,val in intervals.items()},memory=memory_audit(json.loads(config_path.read_text())))
    if monitor is not None:
        samples=[json.loads(line) for line in monitor.read_text().splitlines()]
        def apps(row):return [(parts[0].strip(),int(parts[1]),int(parts[2])) for line in row['apps'].splitlines() if (parts:=line.split(',')) and len(parts)>=3]
        own=[row for row in samples if any(app[1]==proc['pid'] for app in apps(row))];assert own
        uuid={app[0] for row in own for app in apps(row) if app[1]==proc['pid']};assert len(uuid)==1;uuid=next(iter(uuid))
        span=[row for row in samples if own[0]['time_ns']<=row['time_ns']<=own[-1]['time_ns']]
        others=sorted({app[1] for row in span for app in apps(row) if app[0]==uuid and app[1]!=proc['pid']})
        result['sampled_isolation']=dict(monitor=str(monitor),monitor_sha256=hashlib.sha256(monitor.read_bytes()).hexdigest(),gpu_uuid=uuid,observed_target_pid=proc['pid'],samples_during_target_presence_span=len(span),first_sample_ns=span[0]['time_ns'],last_sample_ns=span[-1]['time_ns'],largest_sampling_gap_ns=max(b['time_ns']-a['time_ns'] for a,b in zip(span,span[1:])),other_same_gpu_compute_pids=others,scope='No competing compute PID in these sampled observations if list empty; finite sampling is not a proof against short-lived inter-sample work. The 128-query trace is diagnostic, not a 4096-query utilization claim.')
        result['evidence_limit']='Target-process CUPTI interval union, not whole-device or SM utilization. Normal physical-memory baseline and timestamped same-GPU PID sampling support this controlled diagnostic; sampling cannot prove continuous exclusivity. CUDA event spans are not used.'
    else:result['evidence_limit']='INVALID for isolated-performance/bottleneck claims: substantial unattributed whole-device occupancy. Target-process CUPTI intervals remain descriptive only. CUDA event spans are not used.'
    return result

def lower_bound(timeline):
    rows=[json.loads(line) for line in timeline.read_text().splitlines()]
    capacity=8*1024**3;page=4096;free_pages=capacity//page;out=[]
    for row in rows:
        u=row['requested_pages'];minimum=max(0,u-free_pages)*page
        assert row['transferred_bytes']>=minimum
        out.append(dict(rep=row['rep'],lo=row['lo'],hi=row['hi'],unique_pages=u,optimistic_free_resident_pages=free_pages,minimum_delivery_bytes=minimum,actual_delivery_bytes=row['transferred_bytes']))
    summary=[]
    for rep in sorted({x['rep'] for x in out}):
        rr=[x for x in out if x['rep']==rep];queries=sum(x['hi']-x['lo'] for x in rr);lb=sum(x['minimum_delivery_bytes'] for x in rr);actual=sum(x['actual_delivery_bytes'] for x in rr)
        summary.append(dict(rep=rep,queries=queries,minimum_delivery_bytes=lb,actual_delivery_bytes=actual,minimum_delivery_bytes_per_query=lb/queries,max_byte_reduction_fraction_under_fixed_policy=1-lb/actual,minimum_to_actual_fraction=lb/actual,unique_pages_min=min(x['unique_pages'] for x in rr),unique_pages_max=max(x['unique_pages'] for x in rr)))
    return dict(timeline=str(timeline),timeline_sha256=hashlib.sha256(timeline.read_bytes()).hexdigest(),formula='max(0, unique_pages_in_window - floor(8GiB/4096))*4096',scope='Fixed raw-page full-drain policy, optimistic oracle grants all 8GiB to already resident raw pages and ignores metadata/workspace. Bound concerns delivered bytes to GPU, not sense operations, device service time, or another ANN organization. Bypassing delivery via near-device computation or changing representation changes the policy.',summary=summary,windows=out)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--out',type=Path);p.add_argument('--prefix',default='');p.add_argument('--monitor',type=Path);a=p.parse_args();shared=a.root/'shared'
    result=dict(profiles={
        'cagra':profile(shared/(a.prefix+'profile_cagra.sqlite'),shared/(a.prefix+'profile_cagra_endpoint/config.json'),'ANN_TIMED',a.monitor),
        'raw_scan':profile(shared/(a.prefix+'profile_raw_scan.sqlite'),shared/(a.prefix+'profile_raw_endpoint/config.json'),'C_QUERY_WINDOW',a.monitor)},
        full_drain_lower_bound=lower_bound(a.root/'c/evidence/direct4096-sgemm-formal-v1/timeline.jsonl'))
    out=a.out or a.root/'c/profile_union_and_byte_bound.json';out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(profiles={k:dict(stats=v['stats'],memory=v['memory']) for k,v in result['profiles'].items()},bounds=result['full_drain_lower_bound']['summary']),indent=2))
if __name__=='__main__':main()
