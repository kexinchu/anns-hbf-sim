"""Metadata-only predeclared development selection; no new query/GPU work."""
import hashlib,json,os,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');D=R/'resident6/selector_dev_screen_v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
summary=load(D/'summary.json');complete=load(D/'complete.json')
terminal=load(R/'resident6/selector_dev_screen_watchdog_v2/terminal.json')
freeze=R/'resident6/selector_dev_root_freeze_v2.json';F=load(freeze)
assert summary['complete'] and complete['complete'] and terminal['complete'] and terminal['returncode']==0
assert summary['producer_complete_sha256']==sha(D/'complete.json')==terminal['complete_sha256']
assert complete['freeze_sha256']==sha(freeze)
for name,h in F['source_sha256'].items():assert sha(R/name)==h
main=summary['exact']['timing_winner'];bare=summary['native']['timing_winner']
maincost=summary['exact']['summary'][main]['mean_24_query_width_median_wall_us']
assert summary['native']['summary'][bare]['mean_24_query_width_median_wall_us']>=maincost, 'Bare faster: requires quality decision before policy freeze'
feature=summary['features']['timing_winner'];assert feature.startswith('air')
policy=dict(complete=True,qualified_development_only=True,main_method=main,
 feature_algorithm=int(feature[-1]),selection_semantics='exact_score_index',
 dev_complete_sha256=sha(D/'complete.json'),dev_summary_sha256=sha(D/'summary.json'),
 dev_root_freeze_path=str(freeze),dev_root_freeze_sha256=sha(freeze),
 adapter_sha256=sha(R/'strong_selector.py'),candidate_source_sha256=sha(R/'strong_selector_candidates_v2.py'),
 common_selector_cap_bytes=1024**3,rmm_cap_bytes=512*1024**2,
 selection_rule=F['selection_rule'],
 scope='Fastest measured compatible exact selector on eight exposed development queries; bare AIR controls slower even before quality qualification. Not global strongest or independent-test claim. Combined adapter interface remains gated by extractor preflight.')
out=R/'resident6/strong_selector_policy_v1.json';assert not out.exists()
with out.open('x') as f:json.dump(policy,f,indent=2);f.flush();os.fsync(f.fileno())
print(json.dumps(dict(path=str(out),sha256=sha(out),policy=policy)))
