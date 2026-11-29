"""Actual delayed-retirement mutant must fail the immutable eligibility deadline."""
import collections,json,pathlib,subprocess,sys,os
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
build=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
source=(ROOT/'src/haven_online_probe.cpp').read_text();old='if(bounded){'
assert source.count(old)==1
source=source.replace(old,'if(bounded&&!(j==0&&candidate==95)){')
(out/'mutant.cpp').write_text(source)
cmd=[os.environ.get('CXX','c++'),'-std=c++20','-O2','-ffp-contract=off','-I'+str(ROOT/'src'),'-I'+str(build/'eventlab-overlay/include'),str(out/'mutant.cpp'),str(build/'eventlab/libhbf_eventlab.a'),'-o',str(out/'mutant')]
r=subprocess.run(cmd,capture_output=True,text=True);(out/'build.txt').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
jobs=[list(range(97)),list(range(97))[::-1]]
raw=''.join(' '.join(map(str,job))+'\n' for job in jobs)
r=subprocess.run([str(out/'mutant'),'2','4','mac32-stream-frames2-v1','u8-128'],input=raw,capture_output=True,text=True,timeout=30)
(out/'stdout.jsonl').write_text(r.stdout);(out/'stderr.txt').write_text(r.stderr);(out/'status.json').write_text(json.dumps({'exit':r.returncode})+'\n');assert r.returncode==0,r.stderr
rows=list(map(json.loads,r.stdout.splitlines()))
ns={'collections':collections};exec((ROOT/'calibration/haven-release-deadline-v1/reference-before.py').read_text(),ns)
assert ns['audit'](rows,jobs,128,1)==2
try:audit(rows,jobs,128,1,2,4)
except AssertionError:pass
else:raise AssertionError('delayed page retirement accepted')
report={'mutant_exit':0,'old_reference_accepted':True,'new_reference_rejected':True,'performance_ready':False}
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
