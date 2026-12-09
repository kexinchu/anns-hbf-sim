from checks import *
# Baseline intentionally defers consumption until batch completion; same state protocol.
rows=[]
for m in ['A','Ac','B','C']:
 dest=P/'small'/f'{m}_batch_control';r=run(V/'events_small'/f'{m}-0.bin',V/'events_small/inverse.bin',P/'small/cost.txt',dest,0,4,4,16,early=0,lead=P/'small/lead.txt');rows.append(dest.name)
dest=P/'small/Ac_f4_g4_s0';es=[json.loads(l) for l in (dest/'ledger.jsonl').open()];t=read_trace(V/'events_small/Ac-0.bin');inv=np.memmap(V/'events_small/inverse.bin','u4',mode='r');neg=[]
for name in ['early_frame_reuse','double_observation','slot_collision']:
 bad=copy.deepcopy(es)
 if name=='early_frame_reuse':
  idx=next(i for i,e in enumerate(bad) if e['event']=='frame_release');rel=bad.pop(idx);j=next(i for i,e in enumerate(bad) if e['event']=='cta_done' and e['id']==rel['id']);rel['t']=bad[j]['t'];bad.insert(j,rel)
 elif name=='double_observation':
  i=next(i for i,e in enumerate(bad) if e['event']=='observe_done');bad.insert(i,dict(bad[i]))
 else:
  rs=[i for i,e in enumerate(bad) if e['event']=='reserve_start'];bad[rs[1]]['value']=bad[rs[0]]['value']
 try:validate(bad,t,inv,4,16,0,4)
 except (AssertionError,KeyError,IndexError,TypeError):neg.append(name)
 else:raise AssertionError('accepted '+name)
gate=json.loads((P/'EVENT_GATE.json').read_text());gate['batch_controls']=rows;gate['extra_negative']=neg;(P/'EVENT_GATE.json').write_text(json.dumps(gate,indent=2));print('EXTRA PASS',rows,neg)
