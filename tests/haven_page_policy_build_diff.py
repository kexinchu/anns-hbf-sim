"""Complete explicit-build comparison; independent lifecycle checks remain mandatory."""
import gzip,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
from haven_evidence_reference import audit_capture
source=ROOT/'calibration/haven-cache-concurrency-v1'
left,right=map(pathlib.Path,sys.argv[1:3]);count=0
for path in sorted(source.glob('*.stdout.gz')):
 name=path.name.removesuffix('.stdout.gz');base=name.rsplit('-',1)[0]
 jobs=[list(map(int,l.split())) for l in (source/(base+'.input')).read_text().splitlines()]
 m=json.loads((source/(name+'.stderr')).read_text())['model']
 outputs=[]
 for directory in (left,right):
  status=json.loads((directory/(name+'.status.json')).read_text())
  raw=gzip.decompress((directory/path.name).read_bytes());stderr=(directory/(name+'.stderr')).read_bytes()
  audit_capture(list(map(json.loads,raw.splitlines())),json.loads(stderr),status,dict(m,page_policy='eligible-fifo-v1'))
  audit(list(map(json.loads,raw.splitlines())),jobs,m['dimension'],m['element_bytes'],m['slots'],m['page_qd'],stage_link_model='packed-v1',stage_link_gbps=47,page_policy='eligible-fifo-v1')
  outputs.append((raw,stderr))
 assert outputs[0]==outputs[1],name
 count+=1
assert count==24
print('PASS: 24 complete traces and diagnostics byte-identical; frozen model, lifecycle and independent summary accounting verified')
