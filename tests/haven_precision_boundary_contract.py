"""Exact integer counterexample to silently replacing binary64 scores with binary32."""
import copy,gzip,json,os,pathlib,struct,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
env={k:v for k,v in os.environ.items() if not k.startswith('HAVEN_')}
jobs=[list(range(101))];raw=' '.join(map(str,jobs[0]))+'\n';(out/'candidates.input').write_text(raw)
q=out/'query.bin';q.write_bytes(bytes(768*4));reports=[];negative=0
# Integer squared distances below 2**53 are exactly represented by the declared f64 path.
for name,extra in [('rounding_boundary',[1]),('exact_tie',[]),('lost_unit_terms',[1,1]),('representable_gap',[2])]:
 data=bytearray(1024*768*4)
 for i in range(1,100):struct.pack_into('<f',data,i*768*4,float(i))
 for i in [0,100]:struct.pack_into('<f',data,i*768*4,4096.0)
 for j,value in enumerate(extra,1):struct.pack_into('<f',data,j*4,float(value))
 path=out/(name+'.bin');path.write_bytes(data)
 exact={i:i*i for i in range(1,100)};exact.update({0:2**24+sum(x*x for x in extra),100:2**24})
 # Analytical RNE result: spacing above 2**24 is 2; +1 is the even tie.
 narrow=dict(exact);narrow[0]=2**24+(4 if extra==[2] else 0)
 # Sequentially adding either one or two unit terms loses each term independently.
 exact_top=sorted((s,i) for i,s in exact.items())[:100]
 narrow_top=sorted((s,i) for i,s in narrow.items())[:100]
 results=[]
 for mode in ['mac32-v1','mac32-stream-frames2-v1']:
  label=name+'-'+mode
  r=subprocess.run([exe,'1','4',mode,'f32-768',str(path.resolve()),str(q.resolve())],input=raw,text=True,capture_output=True,env=env,timeout=90)
  (out/(label+'.stdout.gz')).write_bytes(gzip.compress(r.stdout.encode(),mtime=0));(out/(label+'.stderr')).write_text(r.stderr)
  (out/(label+'.status.json')).write_text(json.dumps({'exit':r.returncode})+'\n');assert r.returncode==0,r.stderr
  rows=list(map(json.loads,r.stdout.splitlines()));result=next(x['topk'] for x in rows if x['event']=='result')
  assert result==[list(x) for x in exact_top];results.append(result)
  if mode.endswith('frames2-v1'):
   audit(rows,jobs,768,4,slots=1,qd=4,reference_scores=[exact])
   if exact_top!=narrow_top:
    try:audit(rows,jobs,768,4,slots=1,qd=4,reference_scores=[narrow])
    except AssertionError:negative+=1
    else:raise AssertionError('wrong precision reference accepted')
   bad=copy.deepcopy(rows);next(x for x in bad if x['event']=='result')['topk'][-1][1]=1023
   try:audit(bad,jobs,768,4,slots=1,qd=4,reference_scores=[exact])
   except AssertionError:negative+=1
   else:raise AssertionError('corrupt cutoff accepted')
 assert results[0]==results[1]
 reports.append(dict(case=name,exact_boundary=exact_top[-1],sequential_binary32_boundary=narrow_top[-1],different_membership=exact_top!=narrow_top))
report=dict(valid=True,cases=reports,negative_checks=negative,full_path_executions=8,reference='integer exact distances; analytical binary32 round-to-nearest-even per-add sensitivity, not a production fp32 mode',fit_performed=False,hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False)
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
