from pathlib import Path
import tarfile,hashlib,shutil,json,os,time
r=Path('/home/kec23008/bc-native-closedloop-20261123');stage=r/'staging/pipeann';rt=r/'runtimes/pipeann'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=stage/'pipeann-cqe-guard-v1.tar.gz';assert sha(a)=='57cd826dc343f0a3cd45c9a6a972475296a3e21b763667c10246bff3a2b08000'
d=stage/'cqe-guard-v1';d.mkdir(exist_ok=True)
with tarfile.open(a) as t:t.extractall(d)
build=json.loads((d/'CQE_GUARD_BUILD.json').read_text());backup=rt/'versions/pre-cqe-guard-v1';backup.mkdir(parents=True,exist_ok=True)
adapter_before=sha(rt/'run_case.py');changes={}
for kind in ['timing','instrumented']:
 name='search_disk_index_'+kind;src=d/name;target=rt/name
 assert sha(src)==build[kind]['sha256']
 old=backup/name;assert not old.exists()
 shutil.copy2(target,old);assert sha(old)==sha(target)
 temp=rt/(name+'.guard-v1-new');shutil.copy2(src,temp)
 changes[kind]={'old_sha256':sha(old),'new_sha256':sha(temp),'backup':str(old)}
for kind in ['timing','instrumented']:
 name='search_disk_index_'+kind;os.replace(rt/(name+'.guard-v1-new'),rt/name)
 assert sha(rt/name)==build[kind]['sha256']
assert sha(rt/'run_case.py')==adapter_before
out={'activated':True,'wall_time_ns':time.time_ns(),'binaries':changes,'adapter_sha256':adapter_before,'scope':'Activated under shared measurement lock; old binaries retained; adapter/libraries unchanged.'}
(rt/'CQE_GUARD_ACTIVATED.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
