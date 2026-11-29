"""Actual implementation mutations must fail the independent sorter contract."""
import pathlib,subprocess,sys,tempfile,json
root=pathlib.Path(__file__).resolve().parents[1];out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
header=(root/'src/haven_payload.hpp').read_text();probe=(root/'src/haven_sort_work_contract.cpp').read_text();results=[]
for name,old,new in [('omit_network_layer','block<=256','block<256'),('wrong_pass_cost','return n<=256?1:1+','return n<=256?1:2+'),('drop_kept_best','auto work=kept;','auto work=std::vector<Score>{};')]:
 assert old in header
 with tempfile.TemporaryDirectory() as td:
  p=pathlib.Path(td);(p/'haven_payload.hpp').write_text(header.replace(old,new));(p/'probe.cpp').write_text(probe)
  c=subprocess.run(['c++','-std=c++17','-O2',str(p/'probe.cpp'),'-o',str(p/'probe')],capture_output=True,text=True);assert c.returncode==0,c.stderr
  r=subprocess.run([str(p/'probe')],capture_output=True,text=True,timeout=30)
  (out/(name+'.txt')).write_text(r.stdout+r.stderr);assert r.returncode!=0,name
  results.append(dict(mutation=name,exit=r.returncode))
(out/'mutations.json').write_text(json.dumps(results,indent=2)+'\n');print('PASS: three sorter implementation mutations rejected')
