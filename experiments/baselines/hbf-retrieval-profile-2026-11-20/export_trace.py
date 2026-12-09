import sqlite3,json,statistics as st,collections
from pathlib import Path
c=sqlite3.connect('retrieval_b2048.sqlite');c.row_factory=sqlite3.Row
strings=dict(c.execute('select id,value from StringIds'))
def rows(t):return [dict(x) for x in c.execute('select * from '+t)]
nv=[dict(r,name=r['text'] or strings.get(r['textId'],'')) for r in rows('NVTX_EVENTS') if r['end'] is not None]
batches=[r for r in nv if r['name'].startswith('resident_batch_') or r['name']=='full_index_refresh_stress'];batches.sort(key=lambda r:r['start'])
assert len(batches)==9
origin=min(r['start'] for r in batches);finish=max(r['end'] for r in batches);main=batches[0]['globalTid']
ends=[r for r in nv if r['name']=='retrieval_endpoint_B2048'];phases=[r for r in nv if r['name'][:2] in ['01','02','03','04','05','06','07']]
def inside(t,rs):return next((r for r in rs if r['start']<=t<r['end']),None)
def batch(t):
 b=inside(t,batches);return b['name'] if b else 'outside_endpoint'
def stage(t,tid):
 p=inside(t,[p for p in phases if p['globalTid']==tid]);return p['name'] if p else 'outside_endpoint'
def us(t):return (t-origin)/1000
trace=[];display=[];runtimes=rows('CUPTI_ACTIVITY_KIND_RUNTIME');corr={r['correlationId']:r for r in runtimes}
for r in nv:
 if r['start']<origin or r['end']>finish:continue
 name=r['name'];rank=0 if r in batches else 1 if name=='retrieval_endpoint_B2048' else 2 if r in phases else 3
 e=dict(name=name,cat='NVTX',ph='X',ts=us(r['start']),dur=(r['end']-r['start'])/1000,pid=1,tid=1,args={'scope':'CPU submission range; not GPU kernel duration'})
 trace.append(e)
 if rank<3:display.append(dict(e,lane=['CPU batch scope','CPU retrieval endpoint','CPU submission stages'][rank]))
for r in runtimes:
 if not origin<=r['start']<finish:continue
 name=strings.get(r['nameId'],'unknown');e=dict(name=name,cat='CUDA API',ph='X',ts=us(r['start']),dur=(r['end']-r['start'])/1000,pid=1,tid=1,args={'correlationId':r['correlationId'],'stage':stage(r['start'],r['globalTid'])});trace.append(e);display.append(dict(e,lane='CPU CUDA API'))
gpu=[];memkind=dict(c.execute('select id,label from ENUM_CUDA_MEMCPY_OPER'))
for table,kind in [('CUPTI_ACTIVITY_KIND_KERNEL','Kernel'),('CUPTI_ACTIVITY_KIND_MEMCPY','Memcpy'),('CUPTI_ACTIVITY_KIND_MEMSET','Memset')]:
 for r in rows(table):
  if not origin<=r['start']<finish:continue
  api=corr.get(r.get('correlationId'));sg=stage(api['start'],api['globalTid']) if api else 'unattributed';bb=batch(r['start']);endpoint=inside(r['start'],ends)
  name=strings.get(r.get('demangledName'),strings.get(r.get('shortName'),'unknown')) if kind=='Kernel' else memkind.get(r.get('copyKind'),'Memset')
  args={'stage':sg,'batch':bb,'correlationId':r.get('correlationId'),'kind':kind}
  for k in ['bytes','registersPerThread','gridX','gridY','gridZ','blockX','blockY','blockZ','dynamicSharedMemory','staticSharedMemory']: 
   if k in r:args[k]=r[k]
  if api:args['queue_after_api_ms']=max(0,r['start']-api['end'])/1e6
  e=dict(name=name,cat='GPU '+kind,ph='X',ts=us(r['start']),dur=(r['end']-r['start'])/1000,pid=2,tid=r['streamId'],args=args);trace.append(e);display.append(dict(e,lane='GPU stream '+str(r['streamId'])))
  gpu.append(dict(r,stage=sg,batch=bb,kind=kind,name=name,in_endpoint=bool(endpoint)))
  if api and api['start']>=origin:
   ident=len(gpu);trace.extend([dict(name='CUDA launch',cat='correlation',ph='s',id=ident,ts=us(api['start']),pid=1,tid=1),dict(name='CUDA launch',cat='correlation',ph='f',bp='e',id=ident,ts=us(r['start']),pid=2,tid=r['streamId'])])
for pid,name in [(1,'CPU main thread'),(2,'A6000 GPU')]:trace.append(dict(name='process_name',ph='M',pid=pid,tid=0,args={'name':name}))
for tid in sorted({e['tid'] for e in trace if e.get('pid')==2}):trace.append(dict(name='thread_name',ph='M',pid=2,tid=tid,args={'name':'CUDA stream '+str(tid)}))
Path('retrieval_b2048.trace.json').write_text(json.dumps(dict(traceEvents=trace,displayTimeUnit='ms'),separators=(',',':')))
# Actual native CPU sample stacks, restricted to the main thread within resident endpoints.
chains=collections.defaultdict(list)
for r in rows('SAMPLING_CALLCHAINS'):
 name=strings.get(r['symbol'],'?');module=strings.get(r['module'],'?').split('/')[-1]
 if name.startswith('0x'):name+=' ['+module+']'
 chains[r['id']].append((r['stackDepth'],name))
cpu=[]
for r in rows('COMPOSITE_EVENTS'):
 if r['globalTid']==main and inside(r['start'],ends) and batch(r['start']).startswith('resident') and r['id'] in chains:
  cpu.append([name for _,name in sorted(chains[r['id']],reverse=True)])
frames=[];fids={}
def frame(name):
 if name not in fids:fids[name]=len(frames);frames.append({'name':name})
 return fids[name]
residentgpu=[r for r in gpu if r['in_endpoint'] and r['batch'].startswith('resident')]
gweights=[(r['end']-r['start'])/1000 for r in residentgpu]
profiles=[dict(type='sampled',name='GPU cumulative event duration: measured duration-weighted, resident batches',unit='microseconds',startValue=0,endValue=sum(gweights),samples=[[frame('GPU cumulative event duration'),frame(r['stage']),frame(r['name'])] for r in residentgpu],weights=gweights),dict(type='sampled',name='Native CPU main-thread samples: resident endpoints only',unit='none',startValue=0,endValue=len(cpu),samples=[[frame(n) for n in stack] for stack in cpu],weights=[1]*len(cpu))]
ne=[]
for r in nv:
 if r['start']>=origin and r['end']<=finish and (r in batches or r in ends or r in phases):
  f=frame(r['name']);ne.extend([{'type':'O','at':us(r['start']),'frame':f},{'type':'C','at':us(r['end']),'frame':f}])
ne.sort(key=lambda e:(e['at'],e['type']=='O'))
# Verify true nesting before publishing evented profile.
stack=[]
for e in ne:
 if e['type']=='O':stack.append(e['frame'])
 else:assert stack.pop()==e['frame']
assert not stack
profiles.append(dict(type='evented',name='CPU NVTX submission/wait timeline (not device durations)',unit='microseconds',startValue=0,endValue=us(finish),events=ne))
Path('retrieval_b2048.speedscope.json').write_text(json.dumps({'$schema':'https://www.speedscope.app/file-format-schema.json','shared':{'frames':frames},'profiles':profiles,'name':'B2048 retrieval profile','activeProfileIndex':0,'exporter':'Nsight SQLite export, exact durations and native sample counts'},separators=(',',':')))
def tree(samples,weights,label):
 root={'name':label,'value':0,'children':{}}
 for names,w in zip(samples,weights):
  node=root;node['value']+=w
  for n in names:
   node=node['children'].setdefault(n,{'name':n,'value':0,'children':{}});node['value']+=w
 def finish_tree(n):return dict(name=n['name'],value=n['value'],children=[finish_tree(v) for v in sorted(n['children'].values(),key=lambda n:-n['value'])])
 return finish_tree(root)
def union_ns(rs,start,end):
 intervals=sorted((max(start,r['start']),min(end,r['end'])) for r in rs if r['start']<end and r['end']>start);total=0;last=start
 for a,b in intervals:
  if b>max(a,last):total+=b-max(a,last)
  last=max(last,b)
 return total
batchstats=[]
for b in batches:
 ep=next(e for e in ends if b['start']<=e['start']<b['end']);gg=[r for r in gpu if r['in_endpoint'] and r['batch']==b['name']];by=collections.defaultdict(float)
 for r in gg:by[r['stage']]+=(r['end']-r['start'])/1e6
 wall=(ep['end']-ep['start'])/1e6;busy=union_ns(gg,ep['start'],ep['end'])/1e6
 batchstats.append(dict(name=b['name'],endpoint_ms=wall,gpu_busy_ms=busy,gpu_idle_within_endpoint_ms=wall-busy,stage_gpu_ms=dict(by),kernel_count=sum(r['kind']=='Kernel' for r in gg),memcpy_ms=sum((r['end']-r['start'])/1e6 for r in gg if r['kind']=='Memcpy')))
resident=[r for r in batchstats if r['name'].startswith('resident')];stagekeys=sorted({k for r in resident for k in r['stage_gpu_ms']});summary=dict(resident_endpoint_ms=st.mean(r['endpoint_ms'] for r in resident),resident_gpu_busy_ms=st.mean(r['gpu_busy_ms'] for r in resident),resident_gpu_idle_ms=st.mean(r['gpu_idle_within_endpoint_ms'] for r in resident),stage_gpu_ms={k:st.mean(r['stage_gpu_ms'].get(k,0) for r in resident) for k in stagekeys},gpu_kernel_records=sum(r['kind']=='Kernel' for r in gpu),native_cpu_samples=len(cpu),unattributed_endpoint_gpu_events=sum(r['in_endpoint'] and r['stage']=='unattributed' for r in gpu),batches=batchstats)
Path('trace_summary.json').write_text(json.dumps(summary,indent=2))
view=dict(events=display,batches=[dict(name=b['name'],start=us(b['start']),end=us(b['end'])) for b in batches],summary=summary,gpuFlame=tree([[r['stage'],r['name']] for r in residentgpu],gweights,'GPU resident cumulative event duration (microseconds)'),cpuFlame=tree(cpu,[1]*len(cpu),'Native CPU samples (count, not wall time)'))
html=Path('viewer_template.html').read_text().replace('__TRACE_DATA__',json.dumps(view,separators=(',',':')).replace('<',r'\u003c'))
Path('retrieval_profile.html').write_text(html)
print(json.dumps(summary,indent=2))
