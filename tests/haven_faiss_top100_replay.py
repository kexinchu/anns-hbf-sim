"""Stdlib-only replay of native candidate sets against a separately built runtime."""
import gzip,hashlib,json,os,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
exe=str(pathlib.Path(sys.argv[1]).resolve());source=pathlib.Path(sys.argv[2]);candidates=pathlib.Path(sys.argv[3]);out=pathlib.Path(sys.argv[4]);out.mkdir(parents=True,exist_ok=True)
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
provenance=json.loads((candidates/'provenance.json').read_text())['inputs']
for name in ['base.u8.gz','queries.u8.gz']:
 expected=[v for k,v in provenance.items() if pathlib.Path(k).name==name];assert len(expected)==1
 assert hashlib.sha256((source/name).read_bytes()).hexdigest()==expected[0], 'source bytes changed'
base=gzip.decompress((source/'base.u8.gz').read_bytes());queries=gzip.decompress((source/'queries.u8.gz').read_bytes())
assert len(base)==1024*128 and len(queries)==2*128
(out/'base.bin').write_bytes(base);(out/'queries.bin').write_bytes(queries)
all_scores=[{i:sum((base[i*128+x]-queries[j*128+x])**2 for x in range(128)) for i in range(1024)} for j in range(2)]
assert json.loads((candidates/'ground-truth-top100.json').read_text())==[sorted([v,i] for i,v in row.items())[:100] for row in all_scores], 'ground truth changed'
passed=[]
env={k:v for k,v in os.environ.items() if not k.startswith('HAVEN_')};env.update(HAVEN_STAGE_LINK_MODEL='packed-v1',HAVEN_STAGE_LINK_GBPS='47')
for count in [128,512]:
 stem=f'top100-candidates-{count}';raw=(candidates/(stem+'.input')).read_text();jobs=[list(map(int,line.split())) for line in raw.splitlines()]
 assert len(jobs)==2 and all(len(row)==len(set(row))==count and all(0<=i<1024 for i in row) for row in jobs)
 assert jobs==json.loads((candidates/(stem+'-pq.json')).read_text())['ids'], 'candidate input differs from native search'
 refs=[{i:all_scores[j][i] for i in row} for j,row in enumerate(jobs)]
 r=subprocess.run([exe,'2','4','mac32-stream-frames2-v1','u8-128',str(out/'base.bin'),str(out/'queries.bin'),'--per-job-queries'],input=raw,text=True,capture_output=True,timeout=180,env=env)
 (out/(stem+'.stdout')).write_text(r.stdout);(out/(stem+'.stderr')).write_text(r.stderr)
 (out/(stem+'.status.json')).write_text(json.dumps(dict(exit=r.returncode))+'\n');assert r.returncode==0,r.stderr
 audit(list(map(json.loads,r.stdout.splitlines())),jobs,128,1,reference_scores=refs,stage_link_model='packed-v1',stage_link_gbps=47)
 assert r.stdout==(candidates/(stem+'.stdout')).read_text()
 assert r.stderr==(candidates/(stem+'.stderr')).read_text()
 passed.append(count)
report=dict(valid=True,candidate_counts=passed,complete_trace_exact=True,fresh_faiss_training=False,performance_ready=False)
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
