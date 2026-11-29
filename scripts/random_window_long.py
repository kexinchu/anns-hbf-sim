"""Replay frozen v2 experiment, or independently audit all archived windows."""
import gzip,hashlib,json,pathlib,random,subprocess,sys,time
from fractions import Fraction
from random_window_audit import load,analyze

def protocol(out):
 p=json.loads((out/'protocol.json').read_text())
 fixed={'version':'random-window-diagnostic-v2','seed':271828,'pages':3072,
        'rounds':8,'tail_guard_requests':128,'qd':128,'sense_ps':2720000,
        'modes':['service-v2','payload-v3'],'request_bytes':[256,4096],
        'fit_data':[],'hardware_calibrated':False,'paper_curve_reproduced':False,'performance_ready':False,
        'frozen_before_execution':True,
        'purpose':'Independent-seed longer-stream diagnostic; no parameter fitting or hardware validation',
        'arrival':'closed loop: initial QD at zero; one replacement on each completion',
        'mapping':'same 4KiB stripe mapping and 16 channels x 4 dies x 16 banks as v1',
        'window':'3072 completions from measurement start; retain all eight windows and guard separately',
        'criterion':'max/min <= 1.05 for EVERY consecutive triple among windows 2..8, including the protected final window; no retrospective window selection',
        'validation_seed_not_used_for_fitting':True,'baseline_failures_reclassified':False}
 # Canonical JSON also rejects bool/int and int/float substitution, unlike ==.
 assert json.dumps(p,sort_keys=True)==json.dumps(fixed,sort_keys=True),'frozen protocol mismatch'
 return p

def completed_status(path):
 status=json.loads(path.read_text())
 assert type(status.get('exit')) is int and status['exit']==0,'incomplete execution'
 assert status.get('timed_out',False) is False,'timed out execution'
 return status

def audit(out):
 p=protocol(out)
 order=list(range(p['pages']));random.Random(p['seed']).shuffle(order)
 expected=[i*4096 for i in order*p['rounds']+order[:p['tail_guard_requests']]]
 addresses=list(map(int,gzip.open(out/'input.gz','rt').read().split()))
 assert addresses==expected,'frozen input mismatch'
 cases=[]
 for mode in p['modes']:
  for size in p['request_bytes']:
   stem=f'{mode}-{size}'
   completed_status(out/(stem+'.status.json'))
   rows=load(out/(stem+'.jsonl.gz'))
   observed=analyze(rows,addresses,size,p['qd'],p['rounds'])
   # Independent order-statistic window oracle; no audit window helper or floats.
   times=sorted(r['complete_ps'] for r in rows if r['kind']=='request')
   cut=[0]+[times[i-1] for i in range(p['pages'],p['pages']*p['rounds']+1,p['pages'])]
   bw=[Fraction(p['pages']*size*1000,b-a) for a,b in zip(cut,cut[1:])]
   for i,t in enumerate(observed['consecutive_triples'],1):
    ratio=max(bw[i:i+3])/min(bw[i:i+3])
    assert t['pass_5pct']==(ratio<=Fraction(105,100))
    assert t['windows']==[i+1,i+2,i+3]
   assert [w['duration_ps'] for w in observed['windows']]==[b-a for a,b in zip(cut,cut[1:])]
   cases.append({'mode':mode,'bytes':size,'audit':observed,'guard_duration_ps':times[-1]-cut[-1]})
 return {'valid':True,'cases':cases,'fit_performed':False,'baseline_failures_reclassified':False,
         'hardware_calibrated':False,'paper_curve_reproduced':False,'performance_ready':False}

def run(out,exe,wall_limit_seconds=1800):
 (out/'diagnosis.json').write_text(json.dumps({'valid':False,'performance_ready':False}))
 assert type(wall_limit_seconds) is int and 1<=wall_limit_seconds<=86400,'invalid CPU wall budget'
 execution={'version':1,'cpu_wall_limit_seconds':wall_limit_seconds,'simulation_protocol_unchanged':True}
 execution_path=out/'execution.json'
 if execution_path.exists():
  assert json.dumps(json.loads(execution_path.read_text()),sort_keys=True)==json.dumps(execution,sort_keys=True),'resume execution budget changed'
 else:execution_path.write_text(json.dumps(execution,indent=2)+'\n')
 p=protocol(out);order=list(range(p['pages']));random.Random(p['seed']).shuffle(order)
 raw=''.join(f'{i*4096}\n' for i in order*p['rounds']+order[:p['tail_guard_requests']]).encode()
 if (out/'binary.json').exists():
  assert json.loads((out/'binary.json').read_text())['sha256']==hashlib.sha256(exe.read_bytes()).hexdigest(),'resume binary changed'
 if (out/'input.gz').exists():
  assert gzip.decompress((out/'input.gz').read_bytes())==raw,'resume input changed'
 (out/'input.gz').write_bytes(gzip.compress(raw,mtime=0))
 (out/'binary.json').write_text(json.dumps({'path':str(exe),'sha256':hashlib.sha256(exe.read_bytes()).hexdigest()},indent=2))
 for mode in p['modes']:
  for size in p['request_bytes']:
   stem=f'{mode}-{size}';t=time.monotonic()
   if (out/(stem+'.status.json')).exists():
    completed_status(out/(stem+'.status.json'))
    analyze(load(out/(stem+'.jsonl.gz')),list(map(int,raw.split())),size,p['qd'],p['rounds'])
    continue
   try:
    r=subprocess.run([str(exe),str(size),str(p['qd']),str(p['pages']),mode],input=raw,capture_output=True,timeout=wall_limit_seconds)
   except subprocess.TimeoutExpired as error:
    (out/(stem+'.jsonl.gz')).write_bytes(gzip.compress(error.stdout or b'',mtime=0))
    (out/(stem+'.stderr')).write_bytes(error.stderr or b'')
    (out/(stem+'.status.json')).write_text(json.dumps({'exit':None,'timed_out':True,'wall_limit_seconds':wall_limit_seconds}))
    raise
   (out/(stem+'.jsonl.gz')).write_bytes(gzip.compress(r.stdout,mtime=0))
   (out/(stem+'.stderr')).write_bytes(r.stderr)
   (out/(stem+'.status.json')).write_text(json.dumps({'exit':r.returncode,'wall_seconds':time.monotonic()-t}))
   assert r.returncode==0,r.stderr

if __name__=='__main__':
 out=pathlib.Path(sys.argv[1])
 (out/'diagnosis.json').write_text(json.dumps({'valid':False,'performance_ready':False}))
 if len(sys.argv) in (3,4):run(out,pathlib.Path(sys.argv[2]).resolve(),int(sys.argv[3]) if len(sys.argv)==4 else 1800)
 else:assert len(sys.argv)==2,'usage: output [binary [cpu_wall_seconds]]'
 result=audit(out);(out/'diagnosis.json').write_text(json.dumps(result,indent=2))
 for c in result['cases']:
  print(c['mode'],c['bytes'],[(t['windows'],round(t['ratio'],6),t['pass_5pct']) for t in c['audit']['consecutive_triples']])
