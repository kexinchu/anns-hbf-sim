"""SOURCE-ONLY draft: gated fresh-directory B/C/J runner; never auto-resumes.

Requires root-reviewed freeze JSON specifying adapter argv and output schema.
No artifact export occurs before authorization, source hashes and tests pass.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,hashlib,json,socket,subprocess,time,resource,signal
from pathlib import Path
import numpy as np

ROOT=Path('/home/kec23008/ivf-shared-layout-2026-11-18')
EXPECTED={
 'map':('joint_scale_smoke_v1/map.u32','5f966f90249936ae6e74be3668affef5b4a086d91d36712624c71a2b0a9da508'),
 'queries':('joint_scale_smoke_v1/queries.u32','8bbacbddacce746a0a7210aee9d497a623a3f4326af1eaa61930454b2e0f4494'),
 'geometry':('t2i/base_pca_control/base_local_pca.npy','f518ced28bf31c4d6365e7737566e09750dc22cf52f0a918378786923a6d8e23'),
 'labels':('t2i/base_labels.npy','b8f2851156b473299916df70e99be56af59a38c2110b2d72ce2df7676af70c8d')}
CONTENT={'geometry':'8d27f29fd88b5ecf87b6d383712f06e4ed0ea401eb7f28f6dc10c095821e27c6','labels':'835b1e40c0db024fca099fed84fd3318b9e2ba35a65719248137fa0832993791'}
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def atomic(path,obj):
 assert not path.exists();tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('x') as f:json.dump(obj,f,indent=2);f.flush();os.fsync(f.fileno())
 tmp.replace(path)
def directory_bytes(path):return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())
def limits():
 resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
 resource.setrlimit(resource.RLIMIT_CPU,(1800,1800))
 resource.setrlimit(resource.RLIMIT_FSIZE,(2*1024**3,2*1024**3))
 os.setsid()
def independent_score(path,queries):
 x=np.memmap(path,dtype='<u4',mode='r');assert x.shape==(10000000,)
 assert x.min()==0 and x.max()==1999999
 assert np.all(np.bincount(x,minlength=2000000)==5)
 ticks=pages=0
 for ids in queries:
  pp=np.unique(x[ids]);b=np.bincount(pp%256,minlength=256);c=np.bincount(pp%16,minlength=16)
  ticks+=max(16320*int(b.max())+1024,16320+1024*int(c.max()));pages+=len(pp)
 return {'ticks':ticks,'pages':pages}
def main():
 assert socket.gethostname().startswith('cloudsys01')
 p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);a=p.parse_args()
 freeze=json.loads(a.freeze.read_text());freezehash=sha(a.freeze)
 assert freeze['root_authorized_full_fit'] is True
 assert freeze['adapter_contract_confirmed'] is True,'CLI/output schema not agreed'
 assert freeze['arms']==['B','C','J']
 assert freeze['limits']==dict(threads=1,address_space_bytes=8*1024**3,wall_seconds=1800,max_output_bytes=2*1024**3)
 assert freeze['wrapper_sha256']==sha(__file__)
 assert freeze['adapter_argv']==['{map}','{queries}','{geometry}','{labels}','{output}','{arm}']
 # Frozen dependencies include header, control, main, binary and config.
 assert set(freeze['dependencies'])=={'header','control','main','binary','config'}
 def check():
  assert sha(a.freeze)==freezehash and sha(__file__)==freeze['wrapper_sha256']
  for rel,h in EXPECTED.values():assert sha(ROOT/rel)==h
  for item in freeze['dependencies'].values():assert sha(ROOT/item['path'])==item['sha256']
  gate=freeze['control_tests'];assert sha(ROOT/gate['path'])==gate['sha256']
  result=json.loads((ROOT/gate['path']).read_text())
  for field in gate['required_true_fields']:assert result[field] is True
  assert gate['required_true_fields'],'must bind reviewed test PASS fields'
  provenance=gate['compile_provenance'];record_path=ROOT/provenance['path']
  assert sha(record_path)==provenance['sha256']
  assert provenance['format']=='source_bound_json'
  record=json.loads(record_path.read_text())
  # The root freeze binds both artifacts from the same reviewed test run.
  assert record_path.parent==(ROOT/gate['path']).parent
  for role in ['header','control']:
   assert record['source_sha256'][role]==freeze['dependencies'][role]['sha256'],'tests built a different source version'
  assert record['source_sha256']['test']==provenance['test_source_sha256']
  assert record['result_sha256']==gate['sha256'] and record['exit_code']==0
 check()
 D=ROOT/freeze['fresh_output_directory'];assert D.parent==ROOT and not D.exists();D.mkdir()
 atomic(D/'input_manifest.json',dict(freeze=freeze,freeze_sha256=freezehash,pid=os.getpid(),started_unix=time.time(),inputs={k:{'path':str(ROOT/v[0]),'sha256':v[1]} for k,v in EXPECTED.items()},scope='Three independent fixed-budget development arms; no holdout/selection/restart'))
 # Preparation exports are immutable source arrays, not fitted outputs.
 paths={'map':ROOT/EXPECTED['map'][0],'queries':ROOT/EXPECTED['queries'][0]}
 for name in ['geometry','labels']:
  x=np.load(ROOT/EXPECTED[name][0],mmap_mode='r');assert x.shape==(10000000,) and x.dtype==np.int32 and x.min()>=0
  if name=='geometry':assert x.max()==1999999 and np.all(np.bincount(x,minlength=2000000)==5)
  else:assert x.max()<4096
  dest=D/(name+'.u32');x.astype('<u4').tofile(dest);assert dest.stat().st_size==40000000 and sha(dest)==CONTENT[name];paths[name]=dest
 assert paths['map'].stat().st_size==40000000 and paths['queries'].stat().st_size==134217728
 queries=np.memmap(paths['queries'],dtype='<u4',mode='r',shape=(32768,1024))
 for lo in range(0,len(queries),128):
  ids=queries[lo:lo+128];assert ids.max()<10000000;s=np.sort(ids,axis=1);assert np.all(s[:,1:]!=s[:,:-1])
 initial=independent_score(paths['map'],queries)
 assert initial=={'ticks':2309554944,'pages':24888778},'must reproduce frozen full-training smoke objective'
 atomic(D/'exports.json',dict(paths={k:str(v) for k,v in paths.items()},sha256={k:sha(v) for k,v in paths.items()},initial_score=initial))
 exporthash={k:sha(v) for k,v in paths.items()}
 def check_exports():
  for name,path in paths.items():assert sha(path)==exporthash[name],name+' exported input changed'
  for name,h in CONTENT.items():assert exporthash[name]==h
 outputs={}
 for arm in freeze['arms']:
  check();check_exports();A=D/arm;A.mkdir();adapter_out=A/'adapter';assert not adapter_out.exists()
  tokens={**{k:str(v) for k,v in paths.items()},'arm':arm,'output':str(adapter_out),'config':str(ROOT/freeze['dependencies']['config']['path'])}
  # argv list from reviewed freeze; never shell interpolation or arbitrary code.
  native_command=[str(ROOT/freeze['dependencies']['binary']['path'])]+[t.format(**tokens) for t in freeze['adapter_argv']]
  assert freeze['timing_prefix']==['/usr/bin/time','-v','-o','{resource_log}']
  command=['/usr/bin/time','-v','-o',str(A/'resource.log')]+native_command
  atomic(A/'launch.json',dict(command=command,native_command=native_command,initial_score=initial,freeze_sha256=freezehash,start_unix=time.time()))
  start=time.monotonic();reason=None
  with (A/'stdout.log').open('x') as out,(A/'stderr.log').open('x') as err:
   proc=subprocess.Popen(command,stdout=out,stderr=err,preexec_fn=limits)
   atomic(A/'process.json',dict(timer_pid=proc.pid,process_group_id=proc.pid,scope='GNU time launches native child inside this new group; group killed on safety failure'))
   print('ARM_STARTED',arm,proc.pid,flush=True)
   while proc.poll() is None:
    if time.monotonic()-start>1800:reason='wall limit'
    elif directory_bytes(A)>2*1024**3:reason='output limit'
    if reason:os.killpg(proc.pid,signal.SIGKILL);proc.wait();break
    time.sleep(1)
  if reason or proc.returncode!=0:
   atomic(A/'failed.json',dict(reason=reason,returncode=proc.returncode,elapsed_s=time.monotonic()-start));raise RuntimeError(f'{arm} failed; retained, no restart')
  check();check_exports();assert directory_bytes(A)<=2*1024**3
  report=json.loads((adapter_out/'result.json').read_text());assert report['complete'] is True and report['arm']==arm and report['independent_full_audit'] is True
  assert isinstance(report['final'],list) and len(report['final'])==2 and all(type(v) is int for v in report['final'])
  final=adapter_out/'final_map.u32';assert final.stat().st_size==40000000
  score=independent_score(final,queries);assert [score['ticks'],score['pages']]==report['final']
  assert report['initial']==[initial['ticks'],initial['pages']]
  assert report['score_calls']==report['trials']+report['commits']+report['undos']<=10000000
  assert report['affected_queries']==report['trial_work']+report['commit_work']+report['undo_work']<=100000000
  assert report['passes']<=100000
  logical=np.memmap(adapter_out/'logical_map.u32',dtype='<u4',mode='r');physical=np.memmap(adapter_out/'physical_slots.u32',dtype='<u4',mode='r')
  assert logical.shape==(10000000,) and physical.shape==(2000000,) and logical.max()<2000000
  assert np.array_equal(np.sort(physical),np.arange(2000000)) and np.all(np.bincount(logical,minlength=2000000)==5)
  actual=np.memmap(final,dtype='<u4',mode='r');assert np.array_equal(physical[logical],actual)
  resource_text=(A/'resource.log').read_text();rss_lines=[line for line in resource_text.splitlines() if 'Maximum resident set size (kbytes):' in line]
  assert len(rss_lines)==1;peak_rss=int(rss_lines[0].rsplit(':',1)[1].strip());assert peak_rss<=8*1024**2
  outputs[arm]=dict(complete=True,map_sha256=sha(final),score=score,adapter_summary_sha256=sha(adapter_out/'result.json'),resource_log_sha256=sha(A/'resource.log'),native_peak_RSS_KiB=peak_rss,native_fit_seconds=report['fit_seconds'],native_total_seconds=report['total_seconds'],wall_seconds_including_independent_audit=time.monotonic()-start,output_bytes=directory_bytes(A))
  atomic(A/'independent_audit.json',outputs[arm]);print('ARM_COMPLETE',arm,flush=True)
 check();atomic(D/'summary.json',dict(complete=True,arms=outputs,freeze_sha256=freezehash,scope='Frozen training development only; no unseen evaluation or winner selection'))
if __name__=='__main__':main()
