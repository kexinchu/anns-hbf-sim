import sys,pathlib,subprocess,json,hashlib
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from resource_probe_v5 import cases,guard
from resource_probe_analysis import overlap,summarize
root=pathlib.Path(__file__).resolve().parents[1];p=root/'calibration/c5-blind-v1/protocol.json';cfg=json.loads(p.read_text())
assert hashlib.sha256(p.read_bytes()).hexdigest()==p.with_suffix('.sha256').read_text().split()[0]
assert set(cfg['seeds']['development']).isdisjoint(cfg['seeds']['blind']);assert cfg['fit_allowed'] is False
assert len(cases(cfg,84))==118
# Hand-constructed physical timeline; two CTAs on different SMs do not count as local contention.
def row(sm,a,b):return [sm,a,a+1,a+2,1,a+3,a+4,1,sm,b,0,0]
a=row(0,10,30);b=row(1,10,30);c=row(0,20,40);d=row(0,30,50)
assert overlap([a,b])['max_observed_cta_overlap']==1
assert overlap([a,c])['max_observed_cta_overlap']==2
assert overlap([a,d])['max_observed_cta_overlap']==1
assert overlap([a,c])['physical_outstanding_limit'] is None
n=0
def reject(fn,typ):
 global n
 try:fn()
 except typ:n+=1
 else:raise AssertionError('invalid observation accepted')
bad=a.copy();bad[8]=3;reject(lambda:overlap([bad]),ValueError)
bad=a.copy();bad[3]=50;reject(lambda:overlap([bad]),ValueError)
reject(lambda:summarize(dict(samples=[])),ValueError)
for value in ['GPU-test, 999999, python\n','GPU-test, 999999\n']:
 with patch('subprocess.check_output',return_value=value):reject(lambda:guard('GPU-test'),RuntimeError)
with patch('subprocess.check_output',return_value='GPU-other, 999999\n'):assert guard('GPU-test')
print(json.dumps(dict(protocol_hash_verified=True,cases_per_seed=118,overlap_oracles=3,negative_tests=n,contract_reads_blind_results=False)))
