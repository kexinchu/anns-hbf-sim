#!/usr/bin/env python3
"""Verify the authorized frozen public-data deployment on the NVMe host."""
import fcntl,hashlib,json,os,subprocess,socket
from pathlib import Path
root=Path('/home/kec23008/bc-native-closedloop-20261123')
page=root/'pagesearch'
index=Path('/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pagesearch/indexes')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
with (root/'measurement.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    files=[]
    for manifest,directory in [('index-runtime.sha256',index),('binary-runtime.sha256',page/'bin'),('training-runtime.sha256',page/'training')]:
        for line in (page/manifest).read_text().splitlines():
            expected,rel=line.split(maxsplit=1);p=directory/Path(rel).name
            actual=sha(p);assert actual==expected,(str(p),expected,actual)
            files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=actual))
    env=dict(os.environ,LD_LIBRARY_PATH=str(root/'runtime/lib'))
    links={}
    for method in ['starling','octopus']:
        output=subprocess.check_output(['ldd',str(page/'bin'/f'{method}-search')],env=env,text=True)
        assert 'not found' not in output,output
        links[method]=output
    st=os.statvfs(index)
    doc=dict(complete=True,host=socket.gethostname(),files=files,link_dependencies=links,
        nvme_available_bytes=st.f_bavail*st.f_frsize,adapter_sha256=sha(page/'run_case.py'),
        scope='Frozen index/binary/training hashes verified at authorized isolated destination; no search-performance conclusion.')
    (page/'DEPLOYMENT.json').write_text(json.dumps(doc,indent=2)+'\n')
print(json.dumps({'complete':True,'files':len(files),'nvme_available_bytes':doc['nvme_available_bytes']}))
