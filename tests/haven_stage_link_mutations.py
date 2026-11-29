"""Actual producer defects, not only edited observations."""
import json,os,pathlib,subprocess,sys
from haven_stage_link_contract import audit
ROOT=pathlib.Path(__file__).resolve().parents[1]
build=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
source=(ROOT/'src/haven_online_probe.cpp').read_text();cases=[]
for name,old,new in [('omit-result-id','U(payload->scores.at(j).size())*12','U(payload->scores.at(j).size())*8'),('floor-time','stage_bytes(j,response)*1000+stage_gbps-1','stage_bytes(j,response)*1000')]:
 assert source.count(old)==1
 cpp=out/(name+'.cpp');exe=out/name;cpp.write_text(source.replace(old,new))
 cmd=[os.environ.get('CXX','c++'),'-std=c++20','-O2','-ffp-contract=off','-I'+str(ROOT/'src'),'-I'+str(build/'eventlab-overlay/include'),str(cpp),str(build/'eventlab/libhbf_eventlab.a'),'-o',str(exe)]
 r=subprocess.run(cmd,capture_output=True,text=True,timeout=120);(out/(name+'.build.txt')).write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
 env={k:v for k,v in os.environ.items() if not k.startswith('HAVEN_')};env.update(HAVEN_STAGE_LINK_MODEL='packed-v1',HAVEN_STAGE_LINK_GBPS='47')
 r=subprocess.run([str(exe),'2','4','mac32-stream-frames2-v1','u8-100'],input='0 1 2\n4 5 6\n',text=True,capture_output=True,env=env,timeout=60)
 (out/(name+'.stdout')).write_text(r.stdout);(out/(name+'.stderr')).write_text(r.stderr);(out/(name+'.status.json')).write_text(json.dumps({'exit':r.returncode})+'\n')
 assert r.returncode==0,r.stderr
 try:audit(list(map(json.loads,r.stdout.splitlines())),[3,3],100,47)
 except AssertionError as err:assert str(err)=='link reservation',str(err)
 else:raise AssertionError('actual faulty producer accepted')
 cases.append(dict(mutation=name,exit=0,rejected=True))
(out/'verdict.json').write_text(json.dumps(dict(valid=True,cases=cases,performance_ready=False),indent=2)+'\n')
print('PASS: both actual producer defects complete but independent accounting rejects')
