"""Execute a binary32-accumulator mutation; synthetic data make products exact."""
import gzip,json,pathlib,subprocess,sys,tempfile
root=pathlib.Path(__file__).resolve().parents[1];out=pathlib.Path(sys.argv[1])
report=json.loads((out/'verdict.json').read_text());assert report['valid'] is True
header=(root/'src/haven_payload.hpp').read_text();assert 'double score=0;' in header
with tempfile.TemporaryDirectory() as td:
 p=pathlib.Path(td);(p/'haven_payload.hpp').write_text(header.replace('double score=0;','float score=0;'))
 (p/'probe.cpp').write_bytes((root/'src/haven_numeric_probe.cpp').read_bytes())
 build=subprocess.run(['c++','-std=c++17','-O2','-ffp-contract=off',str(p/'probe.cpp'),'-o',str(p/'probe')],capture_output=True,text=True);assert build.returncode==0,build.stderr
 for case in report['cases']:
  name=case['case'];data=(out/(name+'.bin')).read_bytes()
  raw='101\n'+' '.join(['00000000']*768)+'\n'
  raw+=''.join(str(i)+' '+' '.join(data[(i*768+j)*4:(i*768+j+1)*4][::-1].hex() for j in range(768))+'\n' for i in range(101))
  r=subprocess.run([str(p/'probe')],input=raw,text=True,capture_output=True,timeout=30)
  (out/(name+'-fp32-accumulator.stdout.gz')).write_bytes(gzip.compress(r.stdout.encode(),mtime=0));assert r.returncode==0,r.stderr
  top=[[float(v),int(i)] for kind,i,v in map(str.split,r.stdout.splitlines()) if kind=='top']
  expected=[[i*i,i] for i in range(1,100)]+[case['sequential_binary32_boundary']]
  assert top==expected,name
  assert (top[-1]!=case['exact_boundary']) is case['different_membership']
print('PASS: actual accumulator mutation matches all four analytical cases; two changed top100 memberships, two controls unchanged')
