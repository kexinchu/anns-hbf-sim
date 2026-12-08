from pathlib import Path
import json,subprocess,os,hashlib
p=Path(__file__).resolve().parent;os.chdir(p)
for name,n in [('smoke-b1',4),('smoke-b8',32)]:assert json.load(open(name+'-AUDIT.json'))['matched_queries']==n
src=Path('/dev/shm/hbf-fused-top8-v23-20261207');manifest=json.load(open(src/'MANIFEST.json'))
libhash=hashlib.sha256((src/'libbackend.so').read_bytes()).hexdigest();assert libhash==manifest['libbackend.so']['sha256']
(p/'BACKEND_PROVENANCE.json').write_text(json.dumps({'library_sha256':libhash,'unchanged_v23_library':True,'quality_beam':256,'width':64,'input_directory':str(src),'models_source':'/dev/shm/hbf-node-frontier-v22-20261207/models.joblib'},indent=2))
for B in [8,1]:
 name=f'full-b{B}';env=dict(os.environ,TRACE_ALL='1',FULL_WARM='1',PRESSURE_NORMAL_FIRST='0',ORDER_SEED='0')
 with open(name+'.log','w') as log:subprocess.run(['python3','guard.py','./cosim_hbxim',str(B),'5000','5032','0','15',name],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
 print('MEASURED',name,flush=True)
# Avoid CPU audits concurrently with GPU timing.
for B in [8,1]:
 name=f'full-b{B}'
 with open(name+'-audit.log','w') as log:subprocess.run(['python3','audit_replay.py',name],stdout=log,stderr=subprocess.STDOUT,check=True)
 print('AUDITED',name,flush=True)
print('ALL_PASS',flush=True)
