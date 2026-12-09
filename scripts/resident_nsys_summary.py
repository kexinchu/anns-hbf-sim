"""Query-contained Nsight intervals; GPU and CPU API times may overlap."""
import sqlite3,json,sys,statistics,pathlib
c=sqlite3.connect(sys.argv[1]);ranges=c.execute('select start,end,text from NVTX_EVENTS where text like ? or text like ? order by start',('A_query_%','B_query_%')).fetchall();assert len(ranges)==128
rows=[]
for start,end,label in ranges:
 k=c.execute('select start,end from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and end<=?',(start,end)).fetchall()
 copies=c.execute('select start,end,bytes from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=?',(start,end)).fetchall()
 api=c.execute('select r.start,r.end,s.value from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id where r.start>=? and r.end<=?',(start,end)).fetchall()
 rows.append(dict(path=label[0],query_id=int(label.split('_')[-1]),wall_ns=end-start,kernel_ns=sum(b-a for a,b in k),kernels=len(k),copy_ns=sum(b-a for a,b,_ in copies),copies=len(copies),copy_bytes=sum(x for _,_,x in copies),runtime_api_ns=sum(b-a for a,b,_ in api),synchronizations=sum('Synchronize' in name for _,_,name in api),sync_ns=sum(b-a for a,b,name in api if 'Synchronize' in name)))
summary=[]
for path in ('A','B'):
 xs=[r for r in rows if r['path']==path];row={'path':path,'queries':len(xs)}
 for key in ('wall_ns','kernel_ns','kernels','copy_ns','copies','copy_bytes','runtime_api_ns','synchronizations','sync_ns'):row['mean_'+key]=statistics.mean(r[key] for r in xs)
 row['GPU_kernel_fraction']=sum(r['kernel_ns'] for r in xs)/sum(r['wall_ns'] for r in xs);summary.append(row)
result={'scope':'separate profiled run, not primary latency benchmark; API/GPU intervals are not additive','summary':summary,'queries':rows};pathlib.Path(sys.argv[2]).write_text(json.dumps(result,indent=2));print(json.dumps(summary,indent=2))
