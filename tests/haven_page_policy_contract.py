"""Frozen inputs; independent policy/resource oracle and deliberately wrong policies."""
import argparse,copy,gzip,json,os,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
from haven_evidence_reference import audit_capture
parser=argparse.ArgumentParser()
parser.add_argument('exe');parser.add_argument('out');parser.add_argument('--full',action='store_true')
parser.add_argument('--host-timeout-seconds',type=int,default=180)
args_config=parser.parse_args()
assert 1<=args_config.host_timeout_seconds<=7200
exe=str(pathlib.Path(args_config.exe).resolve());out=pathlib.Path(args_config.out);out.mkdir(parents=True,exist_ok=True)
(out/'execution.json').write_text(json.dumps(dict(host_timeout_seconds=args_config.host_timeout_seconds,full=args_config.full,simulated_protocol_changed=False))+'\n')
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
full=args_config.full
source=ROOT/'calibration/haven-cache-concurrency-v1';cases=[];negative=0;distinguishing=0
for path in sorted(source.glob('*.stdout.gz')):
 name=path.name.removesuffix('.stdout.gz');base=name.rsplit('-',1)[0]
 if not full and '-8-4-8-' not in name:continue
 raw=(source/(base+'.input')).read_text();jobs=[list(map(int,l.split())) for l in raw.splitlines()]
 old=list(map(json.loads,gzip.decompress(path.read_bytes()).splitlines()));m=json.loads((source/(name+'.stderr')).read_text())['model']
 profile=dict(slots=m['slots'],qd=m['page_qd'],stage_link_model='packed-v1',stage_link_gbps=47)
 env={k:v for k,v in os.environ.items() if not k.startswith('HAVEN_')}
 env.update(HAVEN_DIAGNOSTICS='1',HAVEN_STAGE_LINK_MODEL='packed-v1',HAVEN_STAGE_LINK_GBPS='47')
 if name.endswith('-preread'):env['HAVEN_CACHE_PREP']='read-pages-v1'
 args=[exe,str(m['slots']),str(m['page_qd']),'mac32-stream-frames2-v1',base.split('-resident')[0].split('-turnover')[0]]
 def capture(label):
  try:r=subprocess.run(args,input=raw,text=True,capture_output=True,env=env,timeout=args_config.host_timeout_seconds)
  except subprocess.TimeoutExpired as err:
   def data(v):return v.encode() if isinstance(v,str) else (v or b'')
   (out/(label+'.stdout.gz')).write_bytes(gzip.compress(data(err.stdout),mtime=0))
   (out/(label+'.stderr')).write_bytes(data(err.stderr))
   (out/(label+'.status.json')).write_text('{"exit":null,"timed_out":true}\n');raise
  (out/(label+'.stdout.gz')).write_bytes(gzip.compress(r.stdout.encode(),mtime=0))
  (out/(label+'.stderr')).write_text(r.stderr)
  (out/(label+'.status.json')).write_text(json.dumps(dict(exit=r.returncode,timed_out=False))+'\n')
  return r
 # Preserve the frozen default byte for byte, including diagnostics.
 default=capture(name+'-default')
 assert default.returncode==0 and default.stdout.encode()==gzip.decompress(path.read_bytes())
 assert default.stderr==(source/(name+'.stderr')).read_text()
 env['HAVEN_PAGE_POLICY']='eligible-fifo-v1'
 run=capture(name)
 assert run.returncode==0,run.stderr
 rows=list(map(json.loads,run.stdout.splitlines()))
 audit_capture(rows,json.loads(run.stderr),dict(exit=run.returncode,timed_out=False),dict(m,page_policy='eligible-fifo-v1'))
 assert audit(rows,jobs,m['dimension'],m['element_bytes'],page_policy='eligible-fifo-v1',**profile)<=2
 answers=lambda rr:sorted((r['job'],r['topk']) for r in rr if r['event']=='result')
 assert answers(old)==answers(rows)
 for event in ('page_done','frame_release'):
  bad=copy.deepcopy(rows);r=next(r for r in bad if r['event']==event);r['job']=(r['job']+1)%len(jobs)
  try:audit(bad,jobs,m['dimension'],m['element_bytes'],page_policy='eligible-fifo-v1',**profile)
  except (AssertionError,KeyError,IndexError):negative+=1
  else:raise AssertionError('accepted corrupted frame ownership')
 # Original implementation is an actual wrong-policy implementation, not a fabricated timing oracle.
 try:audit(old,jobs,m['dimension'],m['element_bytes'],page_policy='eligible-fifo-v1',**profile)
 except (AssertionError,KeyError,IndexError):distinguishing+=1
 cases.append(dict(case=name,exact_answers=True,default_trace_unchanged=True))
assert len(cases)==(24 if full else 12) and distinguishing>0 and negative==2*len(cases)
for policy,mode in [('unknown','mac32-stream-frames2-v1'),('eligible-fifo-v1','mac32-stream-v1')]:
 env['HAVEN_PAGE_POLICY']=policy
 r=subprocess.run([exe,'2','4',mode,'u8-128'],input='0\n',text=True,capture_output=True,env=env,timeout=30)
 assert r.returncode!=0;negative+=1
try:audit([],[],128,1,page_policy='unknown')
except AssertionError as err:assert str(err)=='unknown page policy';negative+=1
else:raise AssertionError('unknown reference policy accepted')
report=dict(valid=True,cases=cases,negative_checks=negative,wrong_implementation_rejections=distinguishing,fit_performed=False,hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False)
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(f'PASS: {len(cases)} paired cases, {negative} negative checks, {distinguishing} wrong-policy rejections')
