"""Archive only this experiment's artifacts after all replay cases complete."""
import json,hashlib,shutil,subprocess
from pathlib import Path
from trace_io import P
ram=Path('/dev/shm/trace-page-layout-latency-20261203');assert json.loads((P/'runs/COMPLETE.json').read_text())['pass_'];bundle=ram/'bundle';bundle.mkdir(exist_ok=True)
new=json.loads((P/'runs/manifest.json').read_text());old=json.loads((ram/'runs_before_io_guard/manifest.json').read_text());prov={}
for done in (P/'runs').glob('*/PASS.json'):
 case=done.parent.name;earlier=(ram/'runs_before_io_guard'/case/'PASS.json').exists();m=old if earlier else new
 pr=dict(binary_sha256=m['source_hashes']['replay'],source_sha256=m['source_hashes']['replay.cpp'],cost_sha256=m['source_hashes']['costs.txt'],validated_before_io_guard=earlier,io_guard_single_query_ledger_identical=True)
 (done.parent/'provenance.json').write_text(json.dumps(pr,indent=2));prov[case]=pr
(bundle/'case_provenance.json').write_text(json.dumps(prov,indent=2))
s=(P/'replay.cpp').read_text();s=s.replace('std::ofstream out,log;out.exceptions(std::ios::badbit|std::ios::failbit);out.open(argv[3]);log.exceptions(std::ios::badbit|std::ios::failbit);bool logging=','std::ofstream out(argv[3]),log;bool logging=');s=s.replace('admit();U steps=0;while(e.run_next()){if(++steps%1000000==0)std::cerr<<"PROGRESS events="<<steps<<" time_ps="<<e.now().value<<" read_frames="<<credits<<"\\n";}account();','admit();e.run();account();');s=s.replace('out.flush();if(logging)log.flush();\n','')
assert hashlib.sha256(s.encode()).hexdigest()==old['source_hashes']['replay.cpp'],'cannot reconstruct old source'
(bundle/'replay_before_io_guard.cpp').write_text(s)
for pat in ['*.py','*.cpp','*.sh','*.md','*.json','*.txt','*.csv','*.jsonl']:
 for f in P.glob(pat):
  if f.is_file():shutil.copy2(f,bundle/f.name)
for name in ['small','timing','merge_boundary','io_checks','analysis','include']:
 shutil.copytree(P/name,bundle/name,dirs_exist_ok=True)
shutil.copy2(P.parent/'inputs.json',bundle/'parent_inputs.json')
for name in ['queries.npy','gt.npz']:shutil.copy2(P.parent/'followup'/name,bundle/('followup_'+name))
manifest={str(f.relative_to(bundle)):hashlib.sha256(f.read_bytes()).hexdigest() for f in bundle.rglob('*') if f.is_file()};(bundle/'SHA256.json').write_text(json.dumps(manifest,indent=2))
archive=ram/'event_evidence.tgz';subprocess.run(['nice','-n','19','tar','-czf',str(archive),'-C',str(ram),'runs','runs_before_io_guard','INVALID_linear_merge','debug_c8','bundle'],check=True)
with archive.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
(ram/'event_evidence.sha256').write_text(digest+'  event_evidence.tgz\n');print(digest,archive.stat().st_size,flush=True)
