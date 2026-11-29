"""Independent event-ledger ownership and constrained-egress causal reference."""
import collections,copy,json,pathlib,subprocess,sys

def check(case,rows):
 slots=case['slots'];assert slots in (1,2) and case['v3'] in (0,1)
 leases={};egress=set();filling=0;miss=False;hits=[];starts=[];ends=[];deliveries=[];ready=[]
 events=[r for r in rows if r['kind']=='event']
 for r in events:
  action=r['action'];identity=r['id']
  if action=='cache-hit':
   assert identity not in leases;leases[identity]=r['page'];hits.append(r)
  elif action=='sense-issue':
   assert not miss and filling==0;miss=True;filling=1;starts.append(r)
  elif action=='sense-finish':
   assert miss and filling==1;filling=0;ends.append(r)
  elif action=='egress-ready':
   assert identity not in egress and len(egress)<slots
   if identity in leases:del leases[identity]
   else:assert miss and filling==0;miss=False
   egress.add(identity);ready.append(r)
  elif action=='delivered':
   assert identity in egress;egress.remove(identity);deliveries.append(r)
  assert r['protected']==len(set(leases.values()))+int(miss),'pin ledger mismatch'
  assert r['filling']==filling and r['egress']==len(egress) and r['egress_bytes']==64*len(egress),'resource ledger mismatch'
 assert collections.Counter(r['page'] for r in hits)=={0:2,1:1}
 assert len(starts)==len(ends)==1 and starts[0]['page']==ends[0]['page']==2
 assert ends[0]['ps']-starts[0]['ps']==2720000
 assert len(ready)==len(deliveries)==4
 # Derive normal read serialization independently from integer byte budgets.
 req=(16000+(128 if case['v3'] else 94)-1)//(128 if case['v3'] else 94)
 reply=((64 if case['v3'] else 80)*1000+93)//94
 assert [r['ps'] for r in hits]==[100+req*i for i in (1,2,3)]
 assert ready[0]['ps']==hits[0]['ps']+100
 assert deliveries[0]['ps']==ready[0]['ps']+reply+10000000
 if slots==1:
  assert any(r['protected']==2 and r['egress']==1 and r['filling']==0 and r['ps']<deliveries[0]['ps'] for r in events)
  assert starts[0]['ps']==ready[1]['ps']==deliveries[0]['ps']
  assert starts[0]['ps']<deliveries[1]['ps'] # release at egress transfer, not its delivery
 else:
  assert starts[0]['ps']==100+4*req<deliveries[0]['ps']
 assert not leases and not egress and not miss and not filling
 done=[r for r in rows if r['kind']=='complete'];assert sorted(r['id'] for r in done)==[100,101,102]
 assert rows[-1]=={'kind':'done','protected':0,'filling':0,'egress':0,'egress_bytes':0}

def parse(raw):
 cases=[]
 for line in raw.splitlines():
  r=json.loads(line)
  if r['kind']=='case':cases.append((r,[]))
  else:cases[-1][1].append(r)
 assert [(c['v3'],c['slots']) for c,_ in cases]==[(0,1),(0,2),(1,1),(1,2)]
 return cases
if __name__=='__main__':
 r=subprocess.run([sys.argv[1]],capture_output=True,text=True,timeout=60)
 if len(sys.argv)>2:
  p=pathlib.Path(sys.argv[2]);p.mkdir(parents=True,exist_ok=True);(p/'stdout.jsonl').write_text(r.stdout);(p/'stderr.txt').write_text(r.stderr)
 assert r.returncode==0,r.stderr
 negatives=0
 for case,rows in parse(r.stdout):
  check(case,rows)
  for action,key in [('cache-hit','protected'),('egress-ready','protected'),('egress-ready','egress'),('egress-ready','egress_bytes'),('sense-issue','ps'),('sense-finish','ps'),('delivered','id')]:
   bad=copy.deepcopy(rows);next(x for x in bad if x.get('action')==action)[key]+=1
   try:check(case,bad)
   except (AssertionError,KeyError):negatives+=1
   else:raise AssertionError('corrupt event accepted')
 print(f'PASS: four complete-driver egress cases, {negatives} corrupt traces rejected; timing is declared model only')
