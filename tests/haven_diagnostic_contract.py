"""Observational sidecar must leave primary trace and answers byte-identical."""
import json,os,pathlib,subprocess,sys
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
env={k:v for k,v in os.environ.items() if k not in ('HAVEN_DIAGNOSTICS','HAVEN_PAYLOAD_FAULT')};cases=[]
for mode in ['10000','mac32-v1','mac32-stream-v1','mac32-stream-frames2-v1']:
 args=[exe,'2','4',mode,'u8-100'];raw='0 40 41 81\n81 41 40 0\n'
 a=subprocess.run(args,input=raw,text=True,capture_output=True,timeout=30,env=env)
 b=subprocess.run(args,input=raw,text=True,capture_output=True,timeout=30,env=dict(env,HAVEN_DIAGNOSTICS='1'))
 for label,r in [('off',a),('on',b)]:
  (out/(mode+'-'+label+'.stdout')).write_text(r.stdout);(out/(mode+'-'+label+'.stderr')).write_text(r.stderr)
  (out/(mode+'-'+label+'.status.json')).write_text(json.dumps({'exit':r.returncode})+'\n')
 assert a.returncode==b.returncode==0 and a.stdout==b.stdout and a.stderr==''
 rows=list(map(json.loads,b.stdout.splitlines()));d=json.loads(b.stderr)
 assert d['kind']=='haven_diagnostic_v1' and d['performance_ready'] is False
 assert d['elapsed_ps']==max(row.get('t',0) for row in rows)
 assert d['executed_events']>sum(1 for r in rows if r['event']=='page_done')
 c=d['actions'];assert c['handoff']==c['rx-arrival']==c['accepted']==c['delivered']==c['response-issue']==c['egress-ready']
 assert c['sense-issue']==c['sense-media-finish']==c['sense-finish']
 assert c['sense-issue']+c.get('cache-hit',0)==c['accepted']
 assert 'program-issue' not in c and 'erase-issue' not in c, 'initialization leaked into measurement'
 cases.append({'mode':mode,'trace_identical':True,'diagnostics':d})
r=subprocess.run([exe,'1','1','mac32-v1','u8-100'],input='0\n',text=True,capture_output=True,env=dict(env,HAVEN_DIAGNOSTICS='true'))
assert r.returncode!=0 and 'summary' not in r.stdout
(out/'invalid.stderr').write_text(r.stderr)
report={'valid':True,'cases':cases,'invalid_option_rejected':True,'performance_ready':False};(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
