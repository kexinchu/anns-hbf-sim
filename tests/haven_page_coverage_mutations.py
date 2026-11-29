"""Compile actual header corruptions against the independent byte oracle."""
import json,pathlib,subprocess,sys,tempfile
root=pathlib.Path(__file__).resolve().parents[1];out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
header=(root/'src/haven_payload.hpp').read_text();probe=(root/'src/haven_page_coverage_contract.cpp').read_text();results=[]
for name,before,after in [('omit_last_page','page<=(b-1)/4096','page<(b-1)/4096'),('wrong_first_page','page=a/4096','page=a/4096+1'),('allow_unrequested','if(!std::binary_search(expected.begin(),expected.end(),page))','if(false)')]:
 assert before in header
 with tempfile.TemporaryDirectory() as td:
  p=pathlib.Path(td);(p/'haven_payload.hpp').write_text(header.replace(before,after));(p/'probe.cpp').write_text(probe)
  c=subprocess.run(['c++','-std=c++17','-O2',str(p/'probe.cpp'),'-o',str(p/'probe')],capture_output=True,text=True);assert c.returncode==0,c.stderr
  r=subprocess.run([str(p/'probe')],capture_output=True,text=True)
  (out/(name+'.txt')).write_text(r.stdout+r.stderr);assert r.returncode!=0,name
  results.append(dict(mutation=name,exit=r.returncode))
(out/'mutations.json').write_text(json.dumps(results,indent=2)+'\n')
print('PASS: three actual header mutations rejected')
