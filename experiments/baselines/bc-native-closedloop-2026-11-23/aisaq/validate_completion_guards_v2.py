#!/usr/bin/env python3
"""Run under shared lock. Small native short-read fixtures and 512B AIO proof."""
from pathlib import Path
import array,hashlib,json,os,re,struct,subprocess
root=Path('/home/kec23008/bc-native-closedloop-20261123')
nvme=Path('/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123')
out=root/'aisaq/completion-guard-validation-v2';out.mkdir()
index=nvme/'aisaq/compact/sift'
binary=root/'aisaq/bin/search_control_cacheplus_v3'
env=os.environ.copy();env.update(LD_LIBRARY_PATH=str(root/'runtime/lib'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
for key in list(env):
 if key.startswith('BC_'):env.pop(key)
# First two public profile queries, and matching truth records.
with (root/'data/profile.fbin').open('rb') as f:
 n,d=struct.unpack('<II',f.read(8));payload=f.read(2*d*4)
(out/'query2.fbin').write_bytes(struct.pack('<II',2,d)+payload)
with (root/'data/profile.truth').open('rb') as f:
 n,k=struct.unpack('<II',f.read(8));ids=f.read(n*k*4);dist=f.read(n*k*4)
(out/'query2.truth').write_bytes(struct.pack('<II',2,k)+ids[:2*k*4]+dist[:2*k*4])
base=['taskset','-c','32',str(binary),'--data_type','float','--dist_fn','l2','--query_file',str(out/'query2.fbin'),'--gt_file',str(out/'query2.truth'),'-K','10','-W','4','-L','20','-T','1','--num_nodes_to_cache','0']
report={'scope':'Native completion-guard validation only; deliberately short private fixtures do not alter public index files','cases':{}}
for name,engine in [('graph-short',None),('pq-short-aio','aio'),('pq-short-uring','uring')]:
 directory=out/name;directory.mkdir();prefix=directory/'sift'
 for suffix in ['_disk.index','_pq_compressed.bin','_pq_pivots.bin']:
  src=Path(str(index)+suffix);dst=Path(str(prefix)+suffix)
  short=(name=='graph-short' and suffix=='_disk.index') or (name.startswith('pq-short') and suffix=='_pq_compressed.bin')
  if short:
   with src.open('rb') as f:payload=bytearray(f.read(4096 if suffix=='_disk.index' else 8))
   if suffix=='_disk.index':
    assert struct.unpack_from('<Q',payload,64)[0]==0 # no reorder extension
    struct.pack_into('<Q',payload,72,len(payload)) # private fixture declared file length
   dst.write_bytes(payload)
  else:dst.symlink_to(src)
 cmd=base+['--index_path_prefix',str(prefix),'--result_path',str(directory/'results')]
 if engine:cmd+=['--use_aisaq','-V','2','--pq_read_io_engine',engine]
 with (directory/'stdout.log').open('w') as fo,(directory/'stderr.log').open('w') as fe:
  completed=subprocess.run(cmd,env=env,stdout=fo,stderr=fe,timeout=60)
 error=(directory/'stderr.log').read_text()
 expected='BC graph AIO completion length/error mismatch' if engine is None else 'BC PQ '+('AIO' if engine=='aio' else 'uring')+' completion length/error mismatch'
 report['cases'][name]={'returncode':completed.returncode,'expected_guard_seen':expected in error,'stderr':error,'argv':cmd}
 if engine!='uring':assert completed.returncode!=0 and expected in error,report['cases'][name]
# Successful compact disk-PQ path issues native 512-byte PQ reads.
cmd=base+['--index_path_prefix',str(index),'--result_path',str(out/'success'),'--use_aisaq','-V','2','--pq_read_io_engine','aio']
tracecmd=['strace','-f','-ttt','-e','trace=io_submit,io_getevents','-o',str(out/'success-syscalls.log'),*cmd]
with (out/'success.stdout.log').open('w') as fo,(out/'success.stderr.log').open('w') as fe:
 completed=subprocess.run(tracecmd,env=env,stdout=fo,stderr=fe,timeout=180)
assert completed.returncode==0
trace=(out/'success-syscalls.log').read_text()
results=[int(x) for x in re.findall(r'\bres=(-?\d+), res2=0',trace)]
assert 512 in results and 4096 in results and all(x>0 for x in results),sorted(set(results))
report['successful_aio']={'returncode':0,'completion_res_bytes':sorted(set(results)),'completion_count':len(results),'argv':tracecmd}
# The guarded metrics arm must preserve exact results on the 512-byte PQ path.
metricscmd=[str(root/'aisaq/bin/search_metrics_cacheplus_v3') if x==str(binary) else str(out/'success-metrics') if x==str(out/'success') else x for x in cmd]
with (out/'metrics.stdout.log').open('w') as fo,(out/'metrics.stderr.log').open('w') as fe:
 completed=subprocess.run(metricscmd,env=env,stdout=fo,stderr=fe,timeout=180)
assert completed.returncode==0
for suffix in ['_20_idx_uint32.bin','_20_dists_float.bin']:
 assert Path(str(out/'success')+suffix).read_bytes()==Path(str(out/'success-metrics')+suffix).read_bytes()
report['paired_aio_output_equal']=True
if report['cases']['pq-short-uring']['expected_guard_seen']:
 uringcmd=[str(out/'success-uring') if x==str(out/'success') else 'uring' if i>0 and cmd[i-1]=='--pq_read_io_engine' else x for i,x in enumerate(cmd)]
 with (out/'uring.stdout.log').open('w') as fo,(out/'uring.stderr.log').open('w') as fe:
  completed=subprocess.run(uringcmd,env=env,stdout=fo,stderr=fe,timeout=180)
 assert completed.returncode==0
 for suffix in ['_20_idx_uint32.bin','_20_dists_float.bin']:
  assert Path(str(out/'success')+suffix).read_bytes()==Path(str(out/'success-uring')+suffix).read_bytes()
 report['aio_uring_output_equal']=True
report['all_negative_guards_verified']=all(x['expected_guard_seen'] for x in report['cases'].values())
report['complete']=True
(out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
