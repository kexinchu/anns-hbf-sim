from pathlib import Path
import os,subprocess,hashlib,json,tarfile,struct
p=Path('/home/kec23008/bc-native-closedloop-20261123/pipeann');d=p/'nav50'
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='1')
cmd=['/usr/bin/time','-v','taskset','-c','16-23',str(p/'instrumented/build-static/tests/build_memory_index'),'float',str(d/'sample_data.bin'),str(d/'sample_ids.bin'),str(d/'sift1m_r64pq32_mem.index'),'32','64','1.2','8','l2','','0','1500','rabitq8']
with (p/'nav50-build.log').open('w') as out,(p/'nav50-build.stderr').open('w') as err:subprocess.run(cmd,env=env,stdout=out,stderr=err,check=True)
def record(f):return {'path':f.name,'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
files=sorted(d.glob('sift1m_r64pq32_mem.index*'));assert len(files)==5
manifest={'native_commit':'9fc73d09a1d6536ed4b6a58654c29225293b092d','sample_count':struct.unpack('<II',(d/'sample_ids.bin').read_bytes()[:8])[0],'sample_probability':.5,'seed':'native random_device seed not exposed; sample IDs/data frozen. Old nav1/nav10 seeds also unavailable. Not a same-seed causal ablation.','samples':[record(d/'sample_data.bin'),record(d/'sample_ids.bin')],'command':cmd,'files':[record(f) for f in files],'scope':'Additional compatible resident-navigation allocation; public SIFT base only; no query training or test selection.'}
(d/'NAV50_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
with tarfile.open(p/'pipeann-nav50.tar.gz','w:gz') as t:
 for f in files+[d/'NAV50_MANIFEST.json']:t.add(f,arcname=f.name)
print(json.dumps({'regular_runtime_bytes':sum(f.stat().st_size for f in files),'bundle':record(p/'pipeann-nav50.tar.gz')},indent=2))
