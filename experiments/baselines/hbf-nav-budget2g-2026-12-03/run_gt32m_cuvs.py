"""Remote offline GT sequence; run only after dataset32m completion notification."""
import argparse,json,os,socket,subprocess,time
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys01','REMOTE ONLY'
os.environ['NVIDIA_TF32_OVERRIDE']='0'
p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
m=json.loads(a.manifest.read_text());assert m['complete'] is True and m['rows']==32000000
root=Path(__file__).resolve().parent;python='/dev/shm/hbf-nav-budget2g-kec23008-20261203/cuvs2610/bin/python'
tiny=json.loads((a.manifest.parent/'gt32m_cuvs_tiny.json').read_text());assert tiny['passed'] and tiny['NVIDIA_TF32_OVERRIDE']=='0'
common=['--base',m['base_path'],'--query',m['query_path'],'--dataset-manifest',str(a.manifest.resolve()),'--base-sha256',m['base_sha256'],'--query-sha256',m['query_sha256'],'--out',str(a.out.resolve()),'--expected-rows','32000000','--gpu','0']
assert not a.out.exists(),'Use a fresh GT output directory'
for stage in ['preflight','build','tie-audit']:
    cmd=[python,str(root/'prepare_gt32m_cuvs.py'),'--stage',stage]+common
    if stage=='build':cmd+=['--run-offline-gpu']
    print(json.dumps(dict(stage=stage,event='start',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),command=cmd)),flush=True)
    subprocess.run(cmd,check=True)
for split,start,count in [('training',0,4096),('calibration',4096,512),('test',4608,4096)]:
    subprocess.run([python,str(root/'validate_gt25m.py'),'--gt-dir',str(a.out),'--base',m['base_path'],'--query',m['query_path'],'--expected-rows','32000000','--split',split,'--query-start',str(start),'--query-count',str(count)],check=True)
print(json.dumps(dict(complete=True,out=str(a.out.resolve()),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))),flush=True)
