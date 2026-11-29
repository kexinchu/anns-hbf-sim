"""Cold initialization versus explicit preread, including finite-cache turnover."""
import copy,json,os,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
env={k:v for k,v in os.environ.items() if not k.startswith('HAVEN_')};env['HAVEN_DIAGNOSTICS']='1'
cases=[]
for link in ['fixed','packed-v1']:
 for pages in [1,2,3]:
  jobs=[[64*p for p in range(pages)]];raw=' '.join(map(str,jobs[0]))+'\n'
  profile={} if link=='fixed' else dict(stage_link_model='packed-v1',stage_link_gbps=47)
  settings={} if link=='fixed' else dict(HAVEN_STAGE_LINK_MODEL='packed-v1',HAVEN_STAGE_LINK_GBPS='47')
  measurements=[]
  for warm in [False,True]:
   label=f'{link}-{pages}-'+('preread' if warm else 'cold')
   r=subprocess.run([exe,'1','1','mac32-stream-frames2-v1','u8-128'],input=raw,text=True,capture_output=True,timeout=30,env=dict(env,**settings,**({'HAVEN_CACHE_PREP':'read-pages-v1'} if warm else {})))
   (out/(label+'.stdout')).write_text(r.stdout);(out/(label+'.stderr')).write_text(r.stderr);(out/(label+'.status.json')).write_text(json.dumps(dict(exit=r.returncode))+'\n')
   assert r.returncode==0,r.stderr
   rows=list(map(json.loads,r.stdout.splitlines()));audit(rows,jobs,128,1,slots=1,qd=1,**profile)
   d=json.loads(r.stderr);counts=d['actions'];senses=counts.get('sense-issue',0)
   # 4096B DLU is striped across two banks; page 0/2/4 maps to bank 0.
   # Frozen bank has two cached page slots.
   # Distinct ordered reads fit for 1/2 pages; cycling 3 pages misses every time.
   expected=0 if warm and pages<=2 else pages
   assert senses==expected,(label,counts)
   assert counts.get('sense-finish',0)==senses
   assert counts['accepted']==pages*64 and counts['delivered']==pages*64
   assert counts.get('cache-hit',0)+senses==pages*64
   assert counts.get('program-issue',0)==0
   assert rows[0]['t']==0
   if warm:
    assert d['model']['timing_origin']=='after-page-preread' and d['model']['preread_pages']==pages
   else:assert d['model']['timing_origin']=='after-initialization'
   measurements.append(dict(senses=senses,elapsed_ps=d['elapsed_ps'],result=[x['topk'] for x in rows if x['event']=='result']))
  assert measurements[0]['result']==measurements[1]['result']
  if pages<=2:assert measurements[0]['elapsed_ps']-measurements[1]['elapsed_ps']==pages*(2720000-100)
  cases.append(dict(link=link,pages=pages,measurements=measurements))
r=subprocess.run([exe,'1','1','1000'],input='0\n',text=True,capture_output=True,env=dict(env,HAVEN_CACHE_PREP='hot'))
assert r.returncode!=0 and not r.stdout
report=dict(valid=True,cases=cases,unknown_preparation_rejected=True,hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False)
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
