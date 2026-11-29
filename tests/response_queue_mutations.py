"""Real DeviceDriver mutations; require successful execution, then oracle rejection."""
import gzip,hashlib,json,os,pathlib,shutil,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'tests'))
from response_queue_reference import predict
from evidence_process import capture
from turnover_events_contract import check
build=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=False)
overlay=build/'eventlab-overlay';original=(overlay/'src/runtime/device_driver.cpp').read_text()
mutations=[('late_response_release','channels_[ch]->response_busy=false; request_pump(ch);',
 'schedule(after(events_.now(),Tick{1}),EventPhase::Completion,[this,ch]{channels_[ch]->response_busy=false; request_pump(ch);});'),
 ('wrong_response_priority','const auto id=link_policy_->select(candidates);','const auto id=candidates.back().identity;')]
report=[];raw=''.join(f'{p*4096}\n' for p in list(range(16))*2)
for name,old,new in mutations:
 assert original.count(old)==1
 p=out/name;p.mkdir();mutated=original.replace(old,new);(p/'device_driver.cpp').write_text(mutated)
 shutil.copyfile(build/'eventlab/libhbf_eventlab.a',p/'lib.a')
 commands=[['c++','-std=c++20','-O2','-DHBF_DEVICE_INDEX_ORACLE=1','-I'+str(overlay/'include'),'-I'+str(overlay/'src/runtime'),'-c',str(p/'device_driver.cpp'),'-o',str(p/'device_driver.cpp.o')],
 ['ar','r',str(p/'lib.a'),str(p/'device_driver.cpp.o')],
 ['c++','-std=c++20','-O2','-I'+str(overlay/'include'),str(ROOT/'src/turnover_probe.cpp'),str(p/'lib.a'),'-o',str(p/'probe')]]
 for i,cmd in enumerate(commands):
  r=subprocess.run(cmd,capture_output=True,text=True,timeout=120);(p/f'build-{i}.txt').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
 for mode in ('service-v2','payload-v3'):
  path=p/(mode+'.events.jsonl');env=dict(os.environ);env.pop('PROFILE',None);env['TURNOVER_EVENTS']=str(path)
  r=capture([str(p/'probe'),'4096','4','16',mode],p/mode,input=raw,text=True,env=env,timeout=90)
  (p/(mode+'.stdout.gz')).write_bytes(gzip.compress(r.stdout.encode(),mtime=0));(p/(mode+'.stderr.txt')).write_text(r.stderr)
  assert r.returncode==0,r.stderr
  summary=json.loads(r.stdout.splitlines()[-1]);assert summary['requests']==32
  rows=[json.loads(l) for l in path.read_text().splitlines()]
  # Earlier stage/interval oracle must not be the detector for these mutants.
  check(rows,4096,mode,32)
  try:predict(rows,((64 if mode=='payload-v3' else 80)*1000+93)//94)
  except AssertionError as e:
   assert 'response selection or idle bubble' in str(e)
   (p/(mode+'.rejection.txt')).write_text(str(e)+'\n')
  else:raise AssertionError('real faulty implementation accepted')
  (p/(mode+'.events.jsonl.gz')).write_bytes(gzip.compress(path.read_bytes(),mtime=0));path.unlink()
  report.append({'mutation':name,'mode':mode,'exit':r.returncode,'parents':32,'older_interval_oracle_passed':True,'causal_reference_rejected':True})
 (p/'source.sha256').write_text(hashlib.sha256(mutated.encode()).hexdigest()+'\n')
(out/'verdict.json').write_text(json.dumps({'cases':report,'performance_ready':False,'hardware_calibrated':False},indent=2)+'\n')
print('PASS: two production-source mutants, four successful full-path runs, all rejected only by causal queue reference')
