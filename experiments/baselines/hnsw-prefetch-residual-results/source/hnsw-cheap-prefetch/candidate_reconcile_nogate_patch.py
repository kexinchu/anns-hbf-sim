from pathlib import Path
p=Path(__file__).resolve().parent/'candidate_final_reconcile.py';s=p.read_text()
s=s.replace('D=None;P=None;S=None','D=None;P=None;PNO=None;S=None;PP=None;PNOP=None')
s=s.replace("l,s=a;return l,s,evaluate(D,'validation',l,s,P,S)","l,s=a;no=s.get('no_gate',False);r=evaluate(D,'validation',l,s,PNO if no else P,S);r['profile_path']=str(PNOP if no else PP);return l,s,r")
s=s.replace("pp=Path(sys.argv[1]);P=json.loads(pp.read_text());D=load('validation');S=load_scores('validation','pq8t')","pp=Path(sys.argv[1]);PP=pp;PNOP=Path(sys.argv[2]);P=json.loads(pp.read_text());PNO=json.loads(PNOP.read_text());D=load('validation');S=load_scores('validation','pq8t')")
s=s.replace("specs[l]={json.dumps(v['spec'],sort_keys=True):v['spec'] for v in rows}","specs[l]={json.dumps(v['spec'],sort_keys=True):v['spec'] for v in rows}\n  best=json.loads((R/'candidate_prequeue_provisional_selection.json').read_text())['selections'][l]['spec'];no=dict(best,no_gate=True,gate=1e9);specs[l][json.dumps(no,sort_keys=True)]=no")
s=s.replace("'profile_path':str(pp),'validation_us':ranked[0]","'profile_path':ranked[0]['profile_path'],'validation_us':ranked[0]")
s=s.replace("'profile_sha256':sha(pp),","'profile_sha256':sha(pp),'additional_profiles':{str(PNOP):sha(PNOP)},")
p.write_text(s)
