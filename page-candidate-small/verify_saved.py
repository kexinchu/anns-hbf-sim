#!/usr/bin/env python3
"""Re-audit retained evidence without executing the simulator."""
import copy,hashlib,json,pathlib,sys
from fixture import make_fixture
from oracle import audit
root=pathlib.Path(sys.argv[1]);f,b=make_fixture();results={};rejections={}
for path in sorted(root.glob('*.trace.json')):
    ev=json.loads(path.read_text());prefix=str(path)[:-len('.trace.json')]
    rows=[json.loads(x) for x in pathlib.Path(prefix+'.bridge.jsonl').read_text().splitlines()]
    results[path.stem]=audit(f,b,ev,rows)
base=json.loads((root/'default-B.trace.json').read_text());br=[json.loads(x) for x in (root/'default-B.bridge.jsonl').read_text().splitlines()]
for path in root.glob('*.counterexample.json'):
    if path.name=='C-before-score.counterexample.json':continue
    try:audit(f,b,json.loads(path.read_text()),br)
    except AssertionError as exc:rejections[path.name]=str(exc)
    else:raise AssertionError('mutation survived '+path.name)
# Specifically move a C eager activation before its score is available.
c=json.loads((root/'default-C.trace.json').read_text());cr=[json.loads(x) for x in (root/'default-C.bridge.jsonl').read_text().splitlines()]
a=next(x for x in c if x['event']=='activate' and x['reason']=='eager')
mut=copy.deepcopy(c);idx=next(i for i,x in enumerate(mut) if x['event']=='score' and x['page']==a['page']);bad=copy.deepcopy(a);bad['t']=mut[idx]['t'];mut.insert(idx,bad)
path=root/'C-before-score.counterexample.json'
# This mutation uses the C bridge trace; exclude it from B replay on repeat runs.
if not path.exists():path.write_text(json.dumps(mut,indent=2)+'\n')
try:audit(f,b,mut,cr)
except AssertionError as exc:rejections[path.name]=str(exc)
else:raise AssertionError('early C activation survived')
(root/'reaudit.json').write_text(json.dumps({'status':'PASS','cases':results,'rejections':rejections,'oracle_sha256':hashlib.sha256(pathlib.Path(__file__).with_name('oracle.py').read_bytes()).hexdigest()},indent=2)+'\n')
print('PASS',len(results),'case replays;',len(rejections),'negative replays')
