import sqlite3,json,csv,statistics,gzip,sys
from pathlib import Path
def union_ns(xs):
    end=0;out=0
    for a,b in sorted(xs):
        if b>end:out+=b-max(a,end);end=b
    return out
allrows=[]
stage='--stage' in sys.argv
for C in ([4] if stage else [1,4]):
  for B in [64,4096]:
    prefix=f'profile_{"stage_" if stage else ""}C{C}_B{B}'
    log=Path(prefix+'.log').read_text()
    assert not any(x in log for x in ['TargetProfilingFailed','Errors occurred while processing','Wrong event order']), 'Invalid or truncated profile: '+prefix
    db=sqlite3.connect(prefix+'.sqlite')
    names=dict(db.execute('select id,value from StringIds'))
    kernels=db.execute('select start,end,shortName,streamId from CUPTI_ACTIVITY_KIND_KERNEL').fetchall()
    assert sum('init_search' in names[x[2]] for x in kernels)==2*C, 'Expected two complete repetitions and one init per context'
    copies=db.execute('select start,end,copyKind,bytes,streamId from CUPTI_ACTIVITY_KIND_MEMCPY').fetchall()
    kinds=dict(db.execute('select id,label from ENUM_CUDA_MEMCPY_OPER'))
    kranges=[x[:2] for x in kernels];mranges=[x[:2] for x in copies]
    grouped={}
    for a,b,name,stream in kernels:
        name=names[name];g=grouped.setdefault(name,{'count':0,'sum_ms':0.});g['count']+=1;g['sum_ms']+=(b-a)/1e6
    for g in grouped.values():g['sum_ms']/=2;g['count']/=2
    timings=list(csv.DictReader(open(prefix+'.timing.csv')))
    row={'C':C,'B':B,'profile_wall_ms_per_batch':statistics.mean(float(x['wall_ms']) for x in timings if int(x['rep'])>=0),'kernel_union_ms_per_batch':union_ns(kranges)/2e6,'copy_union_ms_per_batch':union_ns(mranges)/2e6,'device_union_ms_per_batch':union_ns(kranges+mranges)/2e6,'kernel_sum_ms_per_batch':sum(b-a for a,b in kranges)/2e6,'kernels':grouped,'copy_bytes_per_batch':sum(x[3] for x in copies)/2}
    row['wall_outside_device_ms_per_batch']=row['profile_wall_ms_per_batch']-row['device_union_ms_per_batch']
    row['non_copy_kernel_union_ms_per_batch']=union_ns([x[:2] for x in kernels if 'copy_page' not in names[x[2]]])/2e6
    row['copy_page_kernel_union_ms_per_batch']=union_ns([x[:2] for x in kernels if 'copy_page' in names[x[2]]])/2e6
    events=[];origin=min(a for a,b in kranges+mranges)
    for a,b,n,s in kernels:events.append({'name':names[n],'ph':'X','pid':1,'tid':s,'ts':(a-origin)/1000,'dur':(b-a)/1000})
    for a,b,k,n,s in copies:events.append({'name':kinds[k],'ph':'X','pid':2,'tid':s,'ts':(a-origin)/1000,'dur':(b-a)/1000,'args':{'bytes':n}})
    for a,b,n,tid in db.execute('select start,end,nameId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME'):events.append({'name':names[n],'ph':'X','pid':3,'tid':tid,'ts':(a-origin)/1000,'dur':(b-a)/1000})
    with gzip.open(prefix+'.trace.json.gz','wt') as f:json.dump({'traceEvents':events},f)
    allrows.append(row);print(json.dumps(row),flush=True)
Path('profile_stage_summary.json' if stage else 'profile_summary.json').write_text(json.dumps(allrows,indent=2))
