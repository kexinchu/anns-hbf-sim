"""SOURCE ONLY paired implementation control; no new quality or query cohort.
Execute only after a separate root-authorized freeze, preserving prior artifacts.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,fcntl,hashlib,json,socket,struct,subprocess,time
from pathlib import Path
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def stat(p):
 s=p.stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
def atomic(p,v):
 t=p.with_suffix('.tmp')
 with t.open('w') as f:json.dump(v,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p);fd=os.open(p.parent,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def main():
 assert socket.gethostname()=='kexin-server'
 a=argparse.ArgumentParser();a.add_argument('--freeze',required=True);fp=Path(a.parse_args().freeze);F=load(fp);fh=sha(fp)
 assert F['authorized'] is True
 assert F['policy']==dict(query_count=64,depth=8,r=50000,rmax=100000,passes=3,
  implementations=['legacy','specialized'],cache_policy='256MiB_buffer_write_before_each_call_not_proven_DRAM_cold')
 oldfreeze=O/'partial_adc64_root_freeze_v1.json';assert sha(oldfreeze)==F['old_freeze_sha256'];old=load(oldfreeze)
 def verify():
  assert sha(fp)==fh and sha(oldfreeze)==F['old_freeze_sha256']
  assert {'control_adc8_specialization.py','run_control_adc8_specialization.py'}<=set(F['source_sha256'])
  for n,h in F['source_sha256'].items():assert sha(R/n)==h
  for n,h in old['source_sha256'].items():assert sha(R/n)==h
  for p,h in old['input_sha256'].items():assert sha(p)==h
  for p,h in old['reference_sha256'].items():assert sha(p)==h
  for p,s in old['observed_input_stats'].items():assert stat(Path(p))==s
 verify()
 prior=O/'partial_adc64_v1/complete.json'
 assert sha(prior)==F['old_complete_sha256'] and load(prior)['complete']
 lock=(R/'native_validation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip()
 D=O/'adc8_specialization_control_v1';assert not D.exists();D.mkdir()
 import numpy as np,cupy as cp
 from adaptive_native_producer import ResidentProducer
 from partial_adc_fixed6 import Fixed6Arena,PARTIAL_SOURCE,PARTIAL_FULL
 def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
 specialized=cp.RawKernel('#define ACTIVE_MASK 255\n'+PARTIAL_SOURCE,'partial_full')
 specialized.compile()
 for k in PARTIAL_FULL.values():k.compile()
 cp.cuda.Device().synchronize();cp.get_default_memory_pool().free_all_blocks()
 dev=cp.cuda.runtime.getDeviceProperties(0)
 env=dict(cupy=cp.__version__,cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),cuda_driver=int(cp.cuda.runtime.driverGetVersion()),device_name=dev['name'].decode(),device_total_bytes=int(dev['totalGlobalMem']))
 assert env==old['environment']
 layout=np.load(B/'imi-layout.npz');counts=layout['counts'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
 centers=np.load(B/'imi-centers.npz')['centers'];book=np.load(O/'pq8x6_centroids_canonical.npy').reshape(8,64,16)
 routes=np.load(O/'validation2000_routes.npz');qids=old['query_ids'];assert len(qids)==len(set(qids))==64
 refs={r['qid']:r for r in load(O/'native_training1917_v1/parity.json')['rows']}
 cases={}
 with (B/'query.bin').open('rb') as f:
  assert struct.unpack('<II',f.read(8))==(10000,128)
  for qi in qids:
   f.seek(8+128*qi);q=np.frombuffer(f.read(128),'u1').astype('f4');cells=routes['probes'][qi].astype('i8')
   assert counts[cells].sum()>=100000;cases[qi]=cells,q
 flush=cp.empty(256*1024**2,'u1')
 p=ResidentProducer(6,[O/f'full_pq8x6_file{d}.bin' for d in (0,1)],book,counts,starts,centers,
   max_r=100000,reserve_bytes=8388608,expected_file_sha=load(O/'full6_complete_audit.json')['file_sha256'])
 class Control(Fixed6Arena):
  mode='legacy'
  def adc(self):
   if self.mode=='legacy':return super().adc()
   z=self.p;specialized((z.nblocks,),(256,),(z.dev[0],z.dev[1],z.meta,z.prefix,z.table,self.scores))
 s=Control(p);cp.cuda.Device().synchronize()
 atomic(D/'memory.json',dict(ledger=p.ledger,arena_bytes=s.allocation_bytes,flush_bytes=flush.nbytes,max_n=p.max_n))
 def check(qi):
  scores,pos=s.diagnostic_copy_and_check()
  assert ah(scores)==refs[qi]['actual_full_gpu_score_sha256']
  assert ah(pos)==refs[qi]['positions_sha256']
  return ah(scores),ah(pos)
 # Warm and prove both implementations for all fixed queries before timing.
 for qi in qids:
  for mode in ('legacy','specialized'):
   s.mode=mode;s.measure_wall(*cases[qi],8,50000);check(qi)
 rows=[]
 for rep in range(3):
  for i,qi in enumerate(qids):
   order=('legacy','specialized') if (rep+i)%2==0 else ('specialized','legacy')
   for mode in order:
    s.mode=mode;flush.fill(rep+1);cp.cuda.Device().synchronize()
    wall=s.measure_wall(*cases[qi],8,50000);sh,ph=check(qi)
    flush.fill(rep+2);cp.cuda.Device().synchronize()
    phases=s.diagnose_events(*cases[qi],8,50000);assert check(qi)==(sh,ph)
    row=dict(qid=qi,repeat=rep,implementation=mode,wall_ms=wall,scores_sha256=sh,positions_sha256=ph,**phases)
    rows.append(row)
    with (D/'rows.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
 verify();assert len(rows)==384
 atomic(D/'complete.json',dict(complete=True,freeze_sha256=fh,rows=384,query_units=64,
  rows_sha256=sha(D/'rows.jsonl'),scope='Paired fixed-depth implementation control; no quality reads, no HBF/E2E claim.'))
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
