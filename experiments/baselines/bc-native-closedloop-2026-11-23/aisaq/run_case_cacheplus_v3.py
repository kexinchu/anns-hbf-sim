#!/usr/bin/env python3
"""One native AiSAQ point under the common monitor/lock and quality contract."""
import argparse,array,csv,hashlib,json,os,re,socket,struct,subprocess,sys
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def readbin(p,code):
 with open(p,'rb') as f:
  n,d=struct.unpack('<II',f.read(8));a=array.array(code);a.frombytes(f.read())
 if sys.byteorder!='little':a.byteswap()
 assert len(a)==n*d
 return n,d,a
def percentile(xs,p):
 xs=sorted(xs);v=(len(xs)-1)*p;lo=int(v);hi=min(lo+1,len(xs)-1)
 return xs[lo]*(hi-v)+xs[hi]*(v-lo) if hi>lo else xs[lo]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['root','index','output']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--split',choices=['tune','test','profile'],required=True)
 p.add_argument('--kind',choices=['timing','instrumented'],required=True)
 p.add_argument('--threads',type=int,required=True);p.add_argument('--cpus',required=True)
 p.add_argument('--width',type=int,required=True);p.add_argument('--L',type=int,required=True)
 p.add_argument('--budget-mib',type=int,required=True);p.add_argument('--cold',action='store_true')
 p.add_argument('--cache-policy',choices=['bfs','bfs-uncapped','sample','hybrid'],default='bfs')
 p.add_argument('--method',choices=['compact-resident','compact-aisaq','full-aisaq','auto-aisaq','auto-resident','full-resident'],default='compact-resident')
 p.add_argument('--vector-width',type=int,default=1);p.add_argument('--nodes-cache',type=int,default=0)
 p.add_argument('--pq-cache',default='0');p.add_argument('--pq-page-cache',default='0')
 p.add_argument('--io-engine',choices=['aio','uring'],default='aio')
 p.add_argument('--trace-stages',action='store_true');p.add_argument('--timeout',type=int,default=1800)
 p.add_argument('--device',default='nvme0n1');p.add_argument('--binary',type=Path)
 a=p.parse_args();assert a.width>0 and a.threads>0 and a.L>=10
 assert not a.trace_stages or a.kind=='instrumented'
 if a.output.exists():raise FileExistsError(a.output)
 a.output.mkdir(parents=True)
 data=a.root/'data'; binary=a.binary or a.root/'aisaq/bin'/('search_control_cacheplus_v3' if a.kind=='timing' else 'search_metrics_cacheplus_v3')
 prefix=a.output/'results'; query=data/(a.split+'.fbin');truth=data/(a.split+'.truth')
 cmd=['taskset','-c',a.cpus,str(binary),'--data_type','float','--dist_fn','l2','--index_path_prefix',str(a.index),
  '--query_file',str(query),'--gt_file',str(truth),'--result_path',str(prefix),'-K','10','-W',str(a.width),'-L',str(a.L),'-T',str(a.threads),'--num_nodes_to_cache',str(a.nodes_cache)]
 if a.method.endswith('aisaq'):
  assert a.vector_width<=a.width
  cmd+=['--use_aisaq','-V',str(a.vector_width),'--pq_read_io_engine',a.io_engine,'--pq_cache_size',a.pq_cache,'--pq_read_page_cache_size',a.pq_page_cache]
 env=os.environ.copy();env.update(OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 env['LD_LIBRARY_PATH']=str(a.root/'runtime/lib')+':'+env.get('LD_LIBRARY_PATH','')
 env.pop('BC_WARMUP_FILE',None);env.pop('BC_TRACE_STAGES',None);env.pop('BC_CACHE_TRAIN_FILE',None);env.pop('BC_CACHE_IDS_FILE',None);env.pop('BC_CACHE_UNCAP_BFS',None);env.pop('BC_CACHE_HYBRID',None)
 if a.cache_policy in ['sample','hybrid']:
  assert a.nodes_cache>0
  env['BC_CACHE_TRAIN_FILE']=str(data/'cachetrain.fbin')
 if a.cache_policy in ['bfs-uncapped','hybrid']:env['BC_CACHE_UNCAP_BFS']='1'
 if a.cache_policy=='hybrid':env['BC_CACHE_HYBRID']='1'
 if a.nodes_cache>0:env['BC_CACHE_IDS_FILE']=str(a.output/'cache-node-ids.bin')
 if not a.cold:env['BC_WARMUP_FILE']=str(data/'cachetrain.fbin')
 if a.trace_stages:env['BC_TRACE_STAGES']='1'
 manifest={'host':socket.gethostname(),'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'native_argv':cmd,
  'binary_sha256':sha(binary),'query_sha256':sha(query),'truth_sha256':sha(truth),'warmup_sha256':sha(data/'cachetrain.fbin') if not a.cold else None,
  'cache_training_sha256':sha(data/'cachetrain.fbin') if a.cache_policy in ['sample','hybrid'] else None,
  'adapter_sha256':sha(__file__),'scope':'Native closed-loop query batch. One L/process. Cold means no query warmup, not device-cache reset. RSS cap observed, not enforced.'}
 (a.output/'config.json').write_text(json.dumps(manifest,indent=2))
 monitor=[sys.executable,str(a.root/'monitor_native.py'),'--output',str(a.output/'native'),'--lock',str(a.root/'measurement.lock'),'--device',a.device,
  '--budget-mib',str(a.budget_mib),'--timeout',str(a.timeout),'--',*cmd]
 with (a.output/'monitor.log').open('w') as f:rc=subprocess.run(monitor,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 run=json.loads((a.output/'native/run.json').read_text());(a.output/'run.json').write_text(json.dumps(run,indent=2))
 if rc:raise SystemExit(rc)
 n,k,ids=readbin(str(prefix)+f'_{a.L}_idx_uint32.bin','I');dn,dk,distances=readbin(str(prefix)+f'_{a.L}_dists_float.bin','f')
 assert n==dn and k==dk==10 and all(i<1000000 for i in ids)
 with open(truth,'rb') as f:
  tn,tk=struct.unpack('<II',f.read(8));gt=array.array('I');gt.frombytes(f.read(tn*tk*4))
 if sys.byteorder!='little':gt.byteswap()
 assert tn==n
 recall=[]
 for i in range(n):
  got=set(ids[i*k:(i+1)*k]);assert len(got)==10
  recall.append(len(got.intersection(gt[i*tk:i*tk+10]))/10)
 rows=list(csv.DictReader(open(str(prefix)+f'_{a.L}_wrapper.csv')));assert len(rows)==n
 us=[int(row['wrapper_ns'])/1000 for row in rows]
 driver=json.loads(Path(str(prefix)+f'_{a.L}_driver.json').read_text())
 summary={'complete':True,'queries':n,'recall_at_10':sum(recall)/n,'recall_definition':'strict original-ID overlap with common exact top10; same for every method',
  'native_recall_at_10':driver['native_recall_percent']/100,'qps':driver['qps'],'batch_seconds':driver['seconds'],
  'mean_wrapper_us':sum(us)/n,'p99_wrapper_us':percentile(us,.99),'logical_requested_bytes_mean':None,
  'semantic_rounds':{'native_hops_mean':sum(int(x['native_hops']) for x in rows)/n,'graph_read_barrier_batches_mean':None,'pq_read_barrier_batches_mean':None,'native_expansion_iterations_mean':None},
  'peak_rss_kib':run['gnu_time_peak_rss_kib'],'budget_mib':a.budget_mib,'measured_budget_pass':run['measured_budget_pass'],
  'query_ids_output_sha256':sha(str(prefix)+f'_{a.L}_idx_uint32.bin'),'query_distances_output_sha256':sha(str(prefix)+f'_{a.L}_dists_float.bin'),
  'kind':a.kind,'trace_stages':a.trace_stages,'device':a.device,'scope':'QPS is complete native query batch incl search/control/I/O/results memory, excluding index load/warmup/file export. Wrapper latency is execution latency, not arrival queue-inclusive latency. Counts are host requests, not NAND senses.'}
 if a.kind=='instrumented':
  detailed=list(csv.DictReader(open(str(prefix)+f'_{a.L}_bcstats.csv')));assert len(detailed)==n
  avg=lambda key:sum(int(x[key]) for x in detailed)/n
  summary['logical_requested_bytes_mean']=avg('graph_bytes')+avg('pq_bytes')
  summary['graph_requested_bytes_mean']=avg('graph_bytes');summary['pq_requested_bytes_mean']=avg('pq_bytes')
  summary['semantic_rounds'].update(graph_read_barrier_batches_mean=avg('graph_stages'),pq_read_barrier_batches_mean=avg('pq_stages'),native_expansion_iterations_mean=avg('iterations'))
  assert all(int(x['n_ios'])==int(x['graph_ios'])+int(x['pq_ios']) for x in detailed)
 native_stdout=(a.output/'native/stdout.log').read_text()
 selected=re.findall(r'BC selected cache nodes=(\d+)',native_stdout)
 summary['read_completion_guard']='All normal graph/PQ AIO completions require res==iocb.nbytes and res2==0; PQ uring requires exact submitted-sector byte length; any mismatch terminates run before summary.'
 summary['logical_completed_bytes_mean']=summary['logical_requested_bytes_mean'] if a.kind=='instrumented' else None
 summary['requested_cache_nodes']=a.nodes_cache
 summary['actual_cache_nodes']=int(selected[-1]) if selected else 0
 summary['cache_policy']=a.cache_policy
 summary['cache_training_included_in_peak_rss']=True
 summary['cache_training_seconds_scope']='official sample selector only; BFS fill and node-cache load are additional initialization included in launch_to_exit and process peak RSS'
 visited=re.findall(r'BC cache training distinct visited nodes=(\d+)',native_stdout)
 train_ns=re.findall(r'BC cache training ns=(\d+)',native_stdout)
 summary['cache_training_distinct_visited_nodes']=int(visited[-1]) if visited else None
 positive=re.findall(r'BC hybrid positive cached nodes=(\d+)',native_stdout)
 summary['hybrid_positive_cached_nodes']=int(positive[-1]) if positive else None
 summary['cache_training_seconds']=int(train_ns[-1])/1e9 if train_ns else None
 summary['cache_node_ids_sha256']=sha(a.output/'cache-node-ids.bin') if a.nodes_cache else None
 assert a.nodes_cache==0 or selected
 (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
