"""Distinguish entry and payload capacity enforcement in real DeviceDriver."""
import gzip,hashlib,json,os,pathlib,shutil,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'tests'))
from response_resources import account
from response_queue_reference import predict
from evidence_process import capture
from turnover_events_contract import check
build=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=False)
overlay=build/'eventlab-overlay';source=(overlay/'src/runtime/device_driver.cpp').read_text()
old='egress_(description_.geometry().host_channels,config_.buffers.egress)';assert source.count(old)==1
report=[];raw=''.join(f'{p*4096}\n' for p in list(range(16))*2)
for name,entries,bytes_ in [('entry_only',1,0),('payload_only',0,64),('both',1,64)]:
 p=out/name;p.mkdir()
 new=f'egress_(description_.geometry().host_channels,BufferCapacity{{config_.buffers.egress.entries+{entries},config_.buffers.egress.payload_bytes+{bytes_}}})'
 text=source.replace(old,new);(p/'device_driver.cpp').write_text(text);shutil.copyfile(build/'eventlab/libhbf_eventlab.a',p/'lib.a')
 commands=[['c++','-std=c++20','-O2','-DHBF_DEVICE_INDEX_ORACLE=1','-I'+str(overlay/'include'),'-I'+str(overlay/'src/runtime'),'-c',str(p/'device_driver.cpp'),'-o',str(p/'device_driver.cpp.o')],['ar','r',str(p/'lib.a'),str(p/'device_driver.cpp.o')],['c++','-std=c++20','-O2','-I'+str(overlay/'include'),str(ROOT/'src/turnover_probe.cpp'),str(p/'lib.a'),'-o',str(p/'probe')]]
 for i,cmd in enumerate(commands):
  r=subprocess.run(cmd,capture_output=True,text=True,timeout=120);(p/f'build-{i}.txt').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
 for mode in ('service-v2','payload-v3'):
  path=p/f'{mode}.events.jsonl';env=dict(os.environ);env.pop('PROFILE',None);env['TURNOVER_EVENTS']=str(path)
  r=capture([str(p/'probe'),'4096','4','16',mode],p/mode,input=raw,text=True,env=env,timeout=90)
  (p/f'{mode}.stdout.gz').write_bytes(gzip.compress(r.stdout.encode(),mtime=0));(p/f'{mode}.stderr.txt').write_text(r.stderr)
  assert r.returncode==0 and json.loads(r.stdout.splitlines()[-1])['requests']==32
  rows=[json.loads(l) for l in path.read_text().splitlines()];serial=((64 if mode=='payload-v3' else 80)*1000+93)//94
  check(rows,4096,mode,32);predict(rows,serial)
  if name=='both':
   try:account(rows,serial,8)
   except AssertionError as e:assert 'egress capacity exceeded' in str(e)
   else:raise AssertionError('ninth response escaped capacity check')
   observed=account(rows,serial,9);assert max(c['egress_peak'] for c in observed)==9
  else:
   observed=account(rows,serial,8);assert max(c['egress_peak'] for c in observed)==8
   baseline=ROOT/f'calibration/turnover-events-v1/{mode}-4096'
   assert r.stdout==gzip.decompress(pathlib.Path(str(baseline)+'.stdout.jsonl.gz').read_bytes()).decode()
   assert r.stderr==pathlib.Path(str(baseline)+'.stderr.txt').read_text()
  report.append({'case':name,'mode':mode,'exit':r.returncode,'peak':max(c['egress_peak'] for c in observed),'queue_reference_passed':True,'capacity_8_passed':name!='both','baseline_exact':name!='both'})
  (p/f'{mode}.events.jsonl.gz').write_bytes(gzip.compress(path.read_bytes(),mtime=0));path.unlink()
 (p/'source.sha256').write_text(hashlib.sha256(text.encode()).hexdigest()+'\n')
(out/'verdict.json').write_text(json.dumps({'cases':report,'performance_ready':False,'hardware_calibrated':False},indent=2)+'\n')
print('PASS: four single-budget controls exact; two inflated-capacity runs complete but resource oracle rejects ninth lease; queue oracle passes all six')
