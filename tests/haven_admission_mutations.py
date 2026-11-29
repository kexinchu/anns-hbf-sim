"""Real initial/refill admission delays must be rejected independently."""
import json,pathlib,subprocess,sys,os
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
build=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
source=(ROOT/'src/haven_online_probe.cpp').read_text()
ns={};exec((ROOT/'calibration/haven-admission-v1/reference-before.py').read_text(),ns)
jobs=[[0,40,41],[41,40,0]];raw=''.join(' '.join(map(str,job))+'\n' for job in jobs)
results=[]
for mode,old,new in [
 ('initial','measuring=true;admit();e.run();','measuring=true;e.schedule_at(Tick{e.now().value+1},EventPhase::Arrival,[&]{admit();});e.run();'),
 ('refill','log("release",j);admit();','log("release",j);e.schedule_at(Tick{e.now().value+1},EventPhase::Arrival,[&]{admit();});')]:
 assert source.count(old)==1
 folder=out/mode;folder.mkdir(exist_ok=True);cpp=folder/'mutant.cpp';cpp.write_text(source.replace(old,new))
 cmd=[os.environ.get('CXX','c++'),'-std=c++20','-O2','-ffp-contract=off','-I'+str(ROOT/'src'),'-I'+str(build/'eventlab-overlay/include'),str(cpp),str(build/'eventlab/libhbf_eventlab.a'),'-o',str(folder/'mutant')]
 r=subprocess.run(cmd,capture_output=True,text=True);(folder/'build.txt').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
 r=subprocess.run([str(folder/'mutant'),'1','4','mac32-stream-frames2-v1','u8-128'],input=raw,capture_output=True,text=True,timeout=30)
 (folder/'stdout.jsonl').write_text(r.stdout);(folder/'stderr.txt').write_text(r.stderr);(folder/'status.json').write_text(json.dumps({'exit':r.returncode})+'\n');assert r.returncode==0,r.stderr
 rows=list(map(json.loads,r.stdout.splitlines()));assert ns['audit'](rows,jobs,128,1,1,4)==2
 try:audit(rows,jobs,128,1,1,4)
 except AssertionError:pass
 else:raise AssertionError(mode+' one-ps admission delay accepted')
 results.append({'mode':mode,'mutant_exit':0,'old_reference_accepted':True,'new_reference_rejected':True})
report={'cases':results,'performance_ready':False};(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
