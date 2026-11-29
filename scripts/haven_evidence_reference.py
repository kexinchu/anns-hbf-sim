"""Frozen full-page read fixture accounting, independent of diagnostic totals."""
import json

def audit_capture(rows,diagnostic,status,expected_model):
 assert set(status) in ({'exit'},{'exit','timed_out'}), 'unknown execution status schema'
 assert type(status['exit']) is int and status['exit']==0, 'not a successful process exit'
 assert status.get('timed_out',False) is False, 'timed out execution'
 assert set(diagnostic)=={'kind','executed_events','elapsed_ps','actions','model','performance_ready'}, 'unknown diagnostic schema'
 assert diagnostic['kind']=='haven_diagnostic_v1'
 assert diagnostic['performance_ready'] is False, 'performance gate changed'
 assert json.dumps(diagnostic['model'],sort_keys=True)==json.dumps(expected_model,sort_keys=True), 'frozen model drift'
 # For this protocol all timing is relative to measured origin; every job must
 # release before the summary. Lifecycle/order correctness is checked separately.
 times=[r['t'] for r in rows if 't' in r]
 assert times and all(type(t) is int and t>=0 for t in times)
 assert type(diagnostic['elapsed_ps']) is int and diagnostic['elapsed_ps']==max(times), 'elapsed disagrees with trace'
 assert type(diagnostic['executed_events']) is int and diagnostic['executed_events']>0
 actions=diagnostic['actions']
 assert isinstance(actions,dict) and all(type(k) is str and type(v) is int and v>=0 for k,v in actions.items())
 # The frozen driver splits each aligned 4096-byte page into 64 64-byte reads.
 # Initialization and optional preread are outside both trace and counters.
 commands=64*sum(r['event']=='submit' for r in rows)
 for key in ('accepted','delivered','response-issue','rx-arrival','handoff','egress-ready'):
  assert actions.get(key,0)==commands, 'read command conservation: '+key
 senses=actions.get('sense-issue',0)
 assert senses+actions.get('cache-hit',0)==commands, 'sense/cache accounting'
 assert actions.get('sense-media-finish',0)==actions.get('sense-finish',0)==senses, 'undrained sense accounting'
 assert actions.get('program-issue',0)==0, 'initialization included in read measurement'
 return commands
