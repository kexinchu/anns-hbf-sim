"""Real native 32-query output/counter check on build host, not timing evidence."""
import csv,hashlib,json,os,subprocess
from pathlib import Path
import numpy as np
r=Path('/home/kec23008/bc-native-closedloop-20261123/aisaq')
d=r.parent/'data'; out=r/'smoke32-v1';out.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def loadbin(p,dtype):
 with open(p,'rb') as f:
  n,dim=np.fromfile(f,'<u4',2);v=np.fromfile(f,dtype)
 return v.reshape(int(n),int(dim))
q=loadbin(d/'profile.fbin','<f4')
base=np.memmap(d/'base.fbin',dtype='<f4',mode='r',offset=8,shape=(1000000,128))
gt=loadbin(d/'profile.truth','<u4') if False else None
with open(d/'profile.truth','rb') as f:
 n,k=np.fromfile(f,'<u4',2);gt=np.fromfile(f,'<u4',int(n*k)).reshape(int(n),int(k))
env=os.environ.copy();env.update(LD_LIBRARY_PATH='/home/kec23008/miniconda3/lib',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
cases=[('compact_resident','compact',[]),('full_aisaq','full',['--use_aisaq','-V','1']),('auto_aisaq','auto',['--use_aisaq','-V','2','--pq_read_page_cache_size','1M'])]
report=[]
for name,layout,extra in cases:
 for variant,binpath in [('control',r/'build/apps/search_disk_index'),('metrics',r/'build-instrumented/apps/search_disk_index')]:
  prefix=out/(name+'_'+variant)
  cmd=['taskset','-c','0',str(binpath),'--data_type','float','--dist_fn','l2','--index_path_prefix',str(r/'indexes'/layout/'sift'),
   '--query_file',str(d/'profile.fbin'),'--gt_file',str(d/'profile.truth'),'--result_path',str(prefix),'-K','10','-W','4','-L','100','-T','1','--num_nodes_to_cache','0']+extra
  runenv=env.copy()
  if variant=='metrics':runenv['BC_TRACE_STAGES']='1'
  with open(str(prefix)+'.log','w') as log:
   p=subprocess.run(cmd,env=runenv,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(name,variant,p.returncode)
  (out/(name+'_'+variant+'_command.json')).write_text(json.dumps({'argv':cmd,'binary_sha256':sha(binpath),'trace':variant=='metrics'},indent=2))
 control=loadbin(out/(name+'_control_100_idx_uint32.bin'),'<u4');measured=loadbin(out/(name+'_metrics_100_idx_uint32.bin'),'<u4')
 cd=loadbin(out/(name+'_control_100_dists_float.bin'),'<f4');md=loadbin(out/(name+'_metrics_100_dists_float.bin'),'<f4')
 assert np.array_equal(control,measured) and np.array_equal(cd,md)
 assert measured.shape==(32,10) and np.all(measured<1000000)
 assert all(len(set(row))==10 for row in measured)
 direct=((base[measured].astype('f8')-q[:,None,:].astype('f8'))**2).sum(axis=2)
 assert np.array_equal(direct,md.astype('f8'))
 recall=np.mean([len(set(a).intersection(b[:10]))/10 for a,b in zip(measured,gt)])
 stats=list(csv.DictReader(open(out/(name+'_metrics_100_bcstats.csv'))))
 events=list(csv.DictReader(open(out/(name+'_metrics_100_stages.csv'))))
 for qi,s in enumerate(stats):
  ev=[{k:int(v) for k,v in e.items()} for e in events if int(e['query_row'])==qi]
  assert ev[0]['kind']==0 and ev[-1]['kind']==6
  assert [e['sequence'] for e in ev]==list(range(len(ev)))
  assert all(ev[i+1]['steady_ns']>=ev[i]['steady_ns'] for i in range(len(ev)-1))
  g=[e for e in ev if e['kind']==1]; p=[e for e in ev if e['kind']==4]
  assert len(g)==int(s['graph_stages'])
  assert sum(e['requests']>0 for e in p)==int(s['pq_stages'])
  assert sum(e['requests'] for e in g)==int(s['graph_ios'])
  assert sum(e['bytes'] for e in g)==int(s['graph_bytes'])
  assert sum(e['requests'] for e in p)==int(s['pq_ios'])
  assert sum(e['bytes'] for e in p)==int(s['pq_bytes'])
  assert int(s['n_ios'])==int(s['graph_ios'])+int(s['pq_ios'])
  for j,e in enumerate(ev):
   if e['kind']==1:assert ev[j+1]['kind']==2 and ev[j+1]['bytes']==e['bytes']
   if e['kind']==3:assert [x['kind'] for x in ev[j+1:j+3]]==[4,5]
 report.append({'case':name,'queries':32,'control_metrics_ids_equal':True,'control_metrics_distances_equal':True,'direct_fp64_distances_equal':True,'recall10':float(recall),'stage_count_byte_audit':True,'events':len(events),
   'mean_graph_bytes':sum(int(s['graph_bytes']) for s in stats)/len(stats),'mean_pq_bytes':sum(int(s['pq_bytes']) for s in stats)/len(stats),
   'mean_graph_stages':sum(int(s['graph_stages']) for s in stats)/len(stats),'mean_pq_stages':sum(int(s['pq_stages']) for s in stats)/len(stats)})
 print(json.dumps(report[-1]),flush=True)
(out/'summary.json').write_text(json.dumps({'complete':True,'scope':'32-query native correctness/counter smoke on rotational build host. No tuning or performance conclusion.','source_sha256':sha(__file__),'cases':report},indent=2))
