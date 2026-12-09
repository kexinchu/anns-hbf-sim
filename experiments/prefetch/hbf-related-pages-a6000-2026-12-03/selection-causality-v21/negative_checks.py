"""Negative controls for causal-prefix reconstruction; CPU only."""
import analyze_selection as a
import copy,json
q=144;mode=8;name='full-b1-r0-p0'
ws=[w for w in a.rows(a.SRC/(name+'-waves.jsonl')) if w['query']==q and w['mode']==mode]
r=next(r for r in a.rows(a.SRC/(name+'.jsonl')) if r['query']==q and r['mode']==mode)
states,accepted=a.ledger_state(a.SRC/f'{name}-ledger-b1-q144-m8.jsonl',ws,q)
checks={}
for mutation in ('unread_page','wrong_signal_source','wrong_final_ids','wrong_active_slots'):
 ww=copy.deepcopy(ws);rr=copy.deepcopy(r);st=copy.deepcopy(states)
 if mutation=='unread_page':
  b=next(w for w in ww if w['event']=='score_batch');b['pages'][0]=3333332
 elif mutation=='wrong_signal_source':next(w for w in ww if w['event']=='score_batch' and w['nd']>=0)['nd']=9999999
 elif mutation=='wrong_final_ids':rr['ids'][0]=-1
 else:
  b=next(w for w in ww if w['event']=='score_batch');st[0,b['t_ps']]=set(range(64))
 try:a.features(ww,rr,st,accepted,q)
 except AssertionError:checks[mutation]='rejected'
 else:raise AssertionError('negative control accepted: '+mutation)
(a.P/'NEGATIVE_CHECKS.json').write_text(json.dumps(checks,indent=2));print(checks)
