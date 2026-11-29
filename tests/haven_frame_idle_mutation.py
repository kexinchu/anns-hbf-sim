"""Actual callback-delay mutant: old frame ledger accepts, causal reference rejects."""
import collections,json,pathlib,subprocess,sys,os
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
build=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
source=(ROOT/'src/haven_online_probe.cpp').read_text();old='if(streaming)stream_ready(j);'
assert source.count(old)==1
source=source.replace(old,'if(streaming)e.schedule_at(Tick{e.now().value+1},EventPhase::Arrival,[&,j]{stream_ready(j);});')
(out/'mutant.cpp').write_text(source)
cmd=[os.environ.get('CXX','c++'),'-std=c++20','-O2','-ffp-contract=off','-I'+str(ROOT/'src'),'-I'+str(build/'eventlab-overlay/include'),str(out/'mutant.cpp'),str(build/'eventlab/libhbf_eventlab.a'),'-o',str(out/'mutant')]
r=subprocess.run(cmd,capture_output=True,text=True);(out/'build.txt').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
r=subprocess.run([str(out/'mutant'),'1','4','mac32-stream-frames2-v1','u8-100'],input='0 40 41\n',capture_output=True,text=True,timeout=30)
(out/'stdout.jsonl').write_text(r.stdout);(out/'stderr.txt').write_text(r.stderr);(out/'status.json').write_text(json.dumps({'exit':r.returncode})+'\n');assert r.returncode==0,r.stderr
rows=list(map(json.loads,r.stdout.splitlines()));jobs=[[0,40,41]]
ns={'collections':collections};exec((ROOT/'calibration/haven-frame-audit-v1/old-reference.py').read_text(),ns)
assert ns['audit'](rows,jobs,100,1)==2
try:audit(rows,jobs,100,1,1,4)
except AssertionError:pass
else:raise AssertionError('one-ps readiness bubble accepted')
report={'mutant_exit':0,'old_reference_accepted':True,'new_reference_rejected':True,'performance_ready':False}
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
