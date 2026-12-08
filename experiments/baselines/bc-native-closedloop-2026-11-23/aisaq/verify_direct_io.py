"""Tiny syscall evidence run; not a throughput measurement."""
import argparse,fcntl,json,os,re,struct,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--aisaq',action='store_true');a=p.parse_args()
assert not a.output.exists();a.output.mkdir(parents=True)
data=a.root/'data'
query=(data/'profile.fbin').read_bytes();n,d=struct.unpack('<II',query[:8]);assert n>=2
(a.output/'query2.fbin').write_bytes(struct.pack('<II',2,d)+query[8:8+2*d*4])
truth=(data/'profile.truth').read_bytes();gn,gk=struct.unpack('<II',truth[:8]);assert gn==n
(a.output/'query2.truth').write_bytes(struct.pack('<II',2,gk)+truth[8:8+2*gk*4]+truth[8+gn*gk*4:8+gn*gk*4+2*gk*4])
cmd=['taskset','-c','32','strace','-f','-ttt','-e','trace=openat,io_submit,io_getevents','-o',str(a.output/'syscalls.log'),str(a.root/'aisaq/bin/search_metrics'),
 '--data_type','float','--dist_fn','l2','--index_path_prefix',str(a.index),'--query_file',str(a.output/'query2.fbin'),'--gt_file',str(a.output/'query2.truth'),'--result_path',str(a.output/'results'),'-K','10','-W','4','-L','100','-T','1','--num_nodes_to_cache','0']
if a.aisaq:cmd+=['--use_aisaq','-V','2','--pq_read_page_cache_size','4M']
env=os.environ.copy();env.update(LD_LIBRARY_PATH=str(a.root/'runtime/lib'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');env.pop('BC_WARMUP_FILE',None);env.pop('BC_TRACE_STAGES',None)
with (a.root/'measurement.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with (a.output/'native.log').open('w') as log:rc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
assert rc==0,rc
s=(a.output/'syscalls.log').read_text()
opens=[l for l in s.splitlines() if 'openat(' in l and 'O_DIRECT' in l and str(a.index) in l]
submits=[l for l in s.splitlines() if 'io_submit(' in l]
completed=[int(x) for x in re.findall(r'\bres=(\d+), res2=0',s)]
assert opens and submits and completed and all(x>0 for x in completed)
assert not re.search(r'\bres=-\d+',s)
assert not re.search(r'io_(?:submit|getevents).*?= -1 ',s)
if a.aisaq:assert any('pq_compressed_rearranged.bin' in x for x in opens)
doc={'complete':True,'native_argv':cmd,'O_DIRECT_open_lines':opens,'submit_calls_observed':len(submits),'successful_read_completion_events':len(completed),'completion_result_bytes_set':sorted(set(completed)),'scope':'2-query syscall proof of native O_DIRECT requests and successful AIO completions; no device-cache/sense or throughput claim'}
(a.output/'summary.json').write_text(json.dumps(doc,indent=2)+'\n');print(json.dumps(doc,indent=2))
