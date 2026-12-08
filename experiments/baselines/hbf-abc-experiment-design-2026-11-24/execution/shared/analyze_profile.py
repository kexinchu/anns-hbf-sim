"""Read-only CUPTI intervals, not SM utilization or hardware HBF evidence."""
import argparse,collections,hashlib,json,sqlite3
from pathlib import Path

def union(xs):
    out=[]
    for lo,hi in sorted(xs):
        if hi<=lo:continue
        if out and lo<=out[-1][1]:out[-1][1]=max(hi,out[-1][1])
        else:out.append([lo,hi])
    return out
def length(xs):return sum(b-a for a,b in union(xs))
def intersect(a,b):
    a=union(a);b=union(b);i=j=0;out=[]
    while i<len(a) and j<len(b):
        lo=max(a[i][0],b[j][0]);hi=min(a[i][1],b[j][1])
        if hi>lo:out.append((lo,hi))
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('sqlite',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--compute-prefix',action='append',default=[]);a=p.parse_args()
    db=sqlite3.connect('file:'+str(a.sqlite.resolve())+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    strings=dict(db.execute('select id,value from StringIds'));nv=list(db.execute('select * from NVTX_EVENTS where end is not null')) if 'NVTX_EVENTS' in tables else []
    labels=collections.defaultdict(list);pids=set()
    for r in nv:
        label=r['text'] or strings.get(r['textId'],'')
        labels[label].append((r['start'],r['end']));pids.add(r['globalTid']&~((1<<24)-1))
    records={k:list(db.execute('select * from '+t)) if t in tables else [] for k,t in [('kernel','CUPTI_ACTIVITY_KIND_KERNEL'),('memcpy','CUPTI_ACTIVITY_KIND_MEMCPY'),('memset','CUPTI_ACTIVITY_KIND_MEMSET')]}
    gpu_pids={r['globalPid'] for v in records.values() for r in v};assert len(gpu_pids)==1,gpu_pids
    pid=next(iter(gpu_pids));assert not pids or pid in pids
    intervals={k:[(r['start'],r['end']) for r in v if r['globalPid']==pid] for k,v in records.items()}
    prefixes=a.compute_prefix or ['NATIVE_SEARCH','NATIVE_REFINE','GRAPH_COMPUTE:','IVF_COMPUTE:']
    compute=union([v for label,rs in labels.items() if any(label.startswith(x) for x in prefixes) for v in rs])
    phases=[]
    for label,rs in labels.items():
        phases.append(dict(label=label,count=len(rs),wall_union_ns=length(rs),kernel_union_ns=length(intersect(rs,intervals['kernel'])),memcpy_union_ns=length(intersect(rs,intervals['memcpy']))))
    groups=collections.defaultdict(list)
    for r in records['kernel']:
        if r['globalPid']==pid:groups[strings.get(r['shortName'],str(r['shortName']))].append((r['start'],r['end']))
    activity=union(sum(intervals.values(),[]));kw=length(intersect(compute,intervals['kernel']));cw=length(compute)
    out=dict(sqlite=str(a.sqlite),sha256=hashlib.sha256(a.sqlite.read_bytes()).hexdigest(),global_pid=pid,record_counts={k:len(v) for k,v in records.items()},all_capture_union_ns={k:length(v) for k,v in intervals.items()},compute_ranges_union_ns=cw,kernel_in_compute_ns=kw,unoccupied_by_recorded_gpu_activity_in_compute_ns=cw-length(intersect(compute,activity)),compute_prefixes=prefixes,phases=phases,kernel_groups=sorted([dict(name=k,count=len(v),duration_sum_ns=sum(b-a for a,b in v)) for k,v in groups.items()],key=lambda r:r['duration_sum_ns'],reverse=True),scope='target process CUPTI interval unions within diagnostic NVTX ranges; no SM utilization, no HBF hardware; gaps include launch/control/synchronization and do not prove an intrinsic GPU bottleneck')
    assert 0<=kw<=cw
    a.out.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ['phases','kernel_groups']},indent=2))
if __name__=='__main__':main()
