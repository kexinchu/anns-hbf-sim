#!/usr/bin/env python3
"""Verify frozen IDs preserve query outputs and reject malformed inputs."""
import hashlib,json,os,resource,shutil,struct,subprocess
from pathlib import Path
page=Path('/home/kec23008/bc-native-closedloop-20261123/pagesearch');out=page/'cachefreeze'
(out/'bin').mkdir(exist_ok=True);checks=out/'checks';checks.mkdir(exist_ok=True)
report={'scope':'HDD functional export/import parity, not performance; 32 disjoint training fixtures and 32 profile queries.','methods':{}}
def no_core():resource.setrlimit(resource.RLIMIT_CORE,(0,0))
for method in ['starling','octopus']:
    binary=out/'bin'/f'{method}-search-cachefreeze';shutil.copy2(page/method/'build-native/tests/search_disk_index',binary)
    reference=page/'cachefix/checks'/f'{method}-fixed-cache128'
    cmd=json.loads((reference/'command.json').read_text())['command'];cmd[3]=str(binary)
    env=dict(os.environ,LD_LIBRARY_PATH='/home/kec23008/miniconda3/lib',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='4',BC_CACHE_TRAIN_FILE=str(page/'cachefix/cachetrain-first32.fbin'))
    for key in ['BC_CACHE_IDS_IN','BC_CACHE_IDS_OUT','BC_CACHE_TRAIN_ONLY','BC_STATS_PREFIX','BC_PROFILE_IO_PREFIX','BC_WARMUP_FILE']:env.pop(key,None)
    build=checks/f'{method}-build';build.mkdir();cmd[cmd.index('--result_path')+1]=str(build/'unused')
    env.update(BC_CACHE_IDS_OUT=str(build/'cache_ids.bin'),BC_CACHE_TRAIN_ONLY='1',BC_CACHE_AUDIT_FILE=str(build/'frequencies.csv'))
    with (build/'stdout.log').open('w') as so,(build/'stderr.log').open('w') as se:subprocess.run(cmd,env=env,stdout=so,stderr=se,check=True,timeout=600)
    raw=(build/'cache_ids.bin').read_bytes();assert struct.unpack('<II',raw[:8])==(0x31434342,128)
    env.pop('BC_CACHE_IDS_OUT');env.pop('BC_CACHE_TRAIN_ONLY');env.pop('BC_CACHE_AUDIT_FILE')
    env.update(BC_CACHE_IDS_IN=str(build/'cache_ids.bin'),BC_CACHE_TRAIN_FILE='/this-file-must-not-be-read',OMP_NUM_THREADS='1')
    cmd[cmd.index('-T')+1]='1'
    serving=checks/f'{method}-import';serving.mkdir();cmd[cmd.index('--result_path')+1]=str(serving/'native')
    with (serving/'stdout.log').open('w') as so,(serving/'stderr.log').open('w') as se:subprocess.run(cmd,env=env,stdout=so,stderr=se,check=True,timeout=600)
    for suffix in ['idx_uint32.bin','dists_float.bin']:
        assert (serving/f'native_100_{suffix}').read_bytes()==(reference/f'native_100_{suffix}').read_bytes()
    bad={ 'duplicate':raw[:12]+raw[8:12]+raw[16:], 'out_of_range':raw[:8]+struct.pack('<I',1000000)+raw[12:], 'truncated':raw[:12] }
    rejected={}
    for label,data in bad.items():
        path=checks/f'{method}-{label}.bin';path.write_bytes(data);env['BC_CACHE_IDS_IN']=str(path)
        with (checks/f'{method}-{label}.stdout').open('w') as so,(checks/f'{method}-{label}.stderr').open('w') as se:ret=subprocess.run(cmd,env=env,stdout=so,stderr=se,timeout=600,preexec_fn=no_core)
        assert ret.returncode!=0,label;rejected[label]=ret.returncode
    report['methods'][method]={'train_export_import_output_byte_parity':True,'import_succeeded_without_training_file':True,'training_threads':4,'serving_threads':1,'malformed_inputs_rejected':rejected,'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'cache_ids_sha256':hashlib.sha256(raw).hexdigest()}
    print(method,report['methods'][method],flush=True)
(out/'CACHEFREEZE_CORRECTNESS.json').write_text(json.dumps(report,indent=2)+'\n')
