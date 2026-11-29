"""A real delayed media marker must be rejected without changing payload answers."""
import gzip,json,os,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
build=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
source=(ROOT/'src/haven_online_probe.cpp').read_text();old='log("media_done",j);'
assert source.count(old)==1
source=source.replace(old,'e.schedule_at(Tick{e.now().value+1},EventPhase::Completion,[&,j]{log("media_done",j);});')
(out/'mutant.cpp').write_text(source)
cmd=[os.environ.get('CXX','c++'),'-std=c++20','-O2','-ffp-contract=off','-I'+str(ROOT/'src'),'-I'+str(build/'eventlab-overlay/include'),str(out/'mutant.cpp'),str(build/'eventlab/libhbf_eventlab.a'),'-o',str(out/'mutant')]
r=subprocess.run(cmd,capture_output=True,text=True,timeout=120);(out/'build.txt').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
ns={};exec((ROOT/'calibration/haven-media-deadline-v1/reference-before.py').read_text(),ns)
# Re-audit all held-out bounded traces without rerunning or fitting any model.
matrix=ROOT/'calibration/haven-probe-memo-v1/matrix';positive=0
for path in sorted(matrix.glob('*-mac32-stream-frames2-v1.jsonl.gz')):
 name=path.name.removesuffix('-mac32-stream-frames2-v1.jsonl.gz')
 jobs=[list(map(int,line.split())) for line in (matrix/(name+'.input')).read_text().splitlines()]
 layout='-'.join(name.split('-')[:2]);dim,element={'u8-100':(100,1),'u8-128':(128,1),'f32-768':(768,4)}[layout]
 status=json.loads(path.with_name(name+'-mac32-stream-frames2-v1.status.json').read_text());assert status['exit']==0
 audit([json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()],jobs,dim,element,status['slots'],status['page_qd']);positive+=1
assert positive==12
results=[]
for layout,dim,element in [('u8-100',100,1),('u8-128',128,1),('f32-768',768,4)]:
 jobs=[[0,1,2],[5,2,1]];raw=''.join(' '.join(map(str,j))+'\n' for j in jobs)
 r=subprocess.run([str(out/'mutant'),'2','4','mac32-stream-frames2-v1',layout],input=raw,text=True,capture_output=True,timeout=60)
 (out/(layout+'.input')).write_text(raw);(out/(layout+'.jsonl')).write_text(r.stdout);(out/(layout+'.stderr')).write_text(r.stderr)
 (out/(layout+'.status.json')).write_text(json.dumps({'exit':r.returncode})+'\n');assert r.returncode==0,r.stderr
 rows=list(map(json.loads,r.stdout.splitlines()));ns['audit'](rows,jobs,dim,element,2,4)
 try:audit(rows,jobs,dim,element,2,4)
 except AssertionError as err:assert str(err)=='media completion deadline',str(err)
 else:raise AssertionError('delayed marker accepted')
 results.append({'layout':layout,'exit':0,'old_reference_accepted':True,'new_reference_rejected':True})
report={'valid':True,'cases':results,'archived_matrix_positives':positive,'performance_ready':False}
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
