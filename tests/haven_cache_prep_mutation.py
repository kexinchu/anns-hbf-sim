"""Claiming preread without issuing reads must fail the lifecycle experiment."""
import json,os,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];build=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
source=(ROOT/'src/haven_online_probe.cpp').read_text();needle='h.submit(r);e.run();++preread_pages;';assert source.count(needle)==1
(out/'mutant.cpp').write_text(source.replace(needle,'++preread_pages;'))
cmd=[os.environ.get('CXX','c++'),'-std=c++20','-O2','-ffp-contract=off','-I'+str(ROOT/'src'),'-I'+str(build/'eventlab-overlay/include'),str(out/'mutant.cpp'),str(build/'eventlab/libhbf_eventlab.a'),'-o',str(out/'mutant')]
r=subprocess.run(cmd,capture_output=True,text=True,timeout=120);(out/'build.txt').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
r=subprocess.run([sys.executable,str(ROOT/'tests/haven_cache_prep_contract.py'),str(out/'mutant'),str(out/'run')],capture_output=True,text=True,timeout=60)
(out/'check.txt').write_text(r.stdout+r.stderr)
assert r.returncode!=0 and 'fixed-1-preread' in r.stderr and 'AssertionError' in r.stderr
assert json.loads((out/'run/fixed-1-preread.status.json').read_text())['exit']==0
(out/'verdict.json').write_text(json.dumps(dict(valid=True,producer_exit=0,missing_preread_rejected=True,performance_ready=False))+'\n')
print('PASS: actual skipped preread produces success but independent cache expectations reject')
