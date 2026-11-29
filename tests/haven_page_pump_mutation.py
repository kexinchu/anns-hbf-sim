"""Actual request-pump delay must fail the FIFO work-conserving reference."""
import collections,json,pathlib,subprocess,sys,os
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
build=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
source=(ROOT/'src/haven_online_probe.cpp').read_text();old='for(auto p:jobs[j])waiting.push_back({j,p});pump();'
assert source.count(old)==1
source=source.replace(old,'for(auto p:jobs[j])waiting.push_back({j,p});e.schedule_at(Tick{e.now().value+1},EventPhase::Arrival,[&]{pump();});')
(out/'mutant.cpp').write_text(source)
cmd=[os.environ.get('CXX','c++'),'-std=c++20','-O2','-ffp-contract=off','-I'+str(ROOT/'src'),'-I'+str(build/'eventlab-overlay/include'),str(out/'mutant.cpp'),str(build/'eventlab/libhbf_eventlab.a'),'-o',str(out/'mutant')]
r=subprocess.run(cmd,capture_output=True,text=True);(out/'build.txt').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
jobs=[list(range(97)),list(range(97))[::-1]]
raw=''.join(' '.join(map(str,job))+'\n' for job in jobs)
r=subprocess.run([str(out/'mutant'),'2','4','mac32-stream-frames2-v1','u8-128'],input=raw,capture_output=True,text=True,timeout=30)
(out/'stdout.jsonl').write_text(r.stdout);(out/'stderr.txt').write_text(r.stderr);(out/'status.json').write_text(json.dumps({'exit':r.returncode})+'\n');assert r.returncode==0,r.stderr
rows=list(map(json.loads,r.stdout.splitlines()))
ns={'collections':collections};exec((ROOT/'calibration/haven-page-pump-v1/reference-before.py').read_text(),ns)
assert ns['audit'](rows,jobs,128,1)==2
try:audit(rows,jobs,128,1,2,4)
except AssertionError:pass
else:raise AssertionError('one-ps request pump bubble accepted')
report={'mutant_exit':0,'old_reference_accepted':True,'new_reference_rejected':True,'performance_ready':False}
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
