"""Reset publication/resource oracle for the complete pressured read pipeline."""
import copy,json,pathlib,subprocess,sys

def parse(raw):
 cases=[]
 for line in raw.splitlines():
  row=json.loads(line)
  if row['kind']=='case':cases.append((row,[]))
  else:cases[-1][1].append(row)
 assert [(c['v3'],c['sensing'],c['power']) for c,_ in cases]==[(v,s,p) for v in (0,1) for s in (0,1) for p in (0,1)]
 return cases

def check(case,rows):
 resets=[r for r in rows if r['kind']=='reset'];assert len(resets)==1
 reset=resets[0];assert reset['protected']==2 and reset['egress']==1 and reset['filling']==case['sensing']
 req=(16000+(128 if case['v3'] else 94)-1)//(128 if case['v3'] else 94)
 reply=((64 if case['v3'] else 80)*1000+93)//94
 expected=100+req+100+reply+10000000 if case['sensing'] else 100+4*req
 assert reset['ps']==expected
 done=[r for r in rows if r['kind']=='done'];assert done==[{'kind':'done','protected':0,'filling':0,'egress':0,'egress_bytes':0}]
 completions=[r for r in rows if r['kind']=='complete']
 assert sorted(r['id'] for r in completions)==[100,101,102,200,201,202]
 for r in completions:
  assert type(r['success']) is int and r['success']==int(r['id']>=200)
  assert r['ps']>=reset['ps']
  assert (rows.index(r)<rows.index(done[0]))==(r['id']<200)
 media=[r for r in rows if r['kind']=='media'];assert media==[{'kind':'media','tokens':[((7*0x9e3779b97f4a7c15)&((1<<64)-1))^(p*64) for p in range(3)]}]
 assert rows[-1]=={'kind':'recovered','protected':0,'egress':0,'filling':0}
 # No recovery marker can hide a still-live cache/egress snapshot at the end.
 last_event=[r for r in rows if r['kind']=='event'][-1]
 assert all(last_event[k]==0 for k in ('protected','filling','egress','egress_bytes'))

if __name__=='__main__':
 r=subprocess.run([sys.argv[1]],capture_output=True,text=True,timeout=60)
 if len(sys.argv)>2:
  p=pathlib.Path(sys.argv[2]);p.mkdir(parents=True,exist_ok=True);(p/'stdout.jsonl').write_text(r.stdout);(p/'stderr.txt').write_text(r.stderr)
 assert r.returncode==0,r.stderr
 negatives=0
 for case,rows in parse(r.stdout):
  check(case,rows)
  for kind,key in [('reset','ps'),('reset','filling'),('done','protected'),('complete','success'),('complete','id'),('recovered','egress')]:
   bad=copy.deepcopy(rows);next(x for x in bad if x['kind']==kind)[key]+=1
   try:check(case,bad)
   except AssertionError:negatives+=1
   else:raise AssertionError('bad reset result accepted')
  bad=copy.deepcopy(rows);next(x for x in bad if x['kind']=='media')['tokens'][1]^=1
  try:check(case,bad)
  except AssertionError:negatives+=1
  else:raise AssertionError('wrong recovered page token accepted')
 print(f'PASS: eight full-path reset-pressure cases, {negatives} corrupt observations rejected; no power-cut timing claim')
