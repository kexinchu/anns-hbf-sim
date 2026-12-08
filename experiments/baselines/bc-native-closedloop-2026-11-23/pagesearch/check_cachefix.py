#!/usr/bin/env python3
"""HDD-host functional checks only; never a throughput comparison."""
import csv,hashlib,json,os,shutil,struct,subprocess,time
from pathlib import Path
import numpy as np
root=Path('/home/kec23008/bc-native-closedloop-20261123');page=root/'pagesearch';out=page/'cachefix'
(out/'bin').mkdir(exist_ok=True);results=out/'checks';results.mkdir(exist_ok=True)
def matrix(path,dtype):
    with path.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
    return np.memmap(path,dtype=dtype,mode='r',offset=8,shape=(n,d))
train=matrix(root/'data/cachetrain.fbin','<f4')[:32]
fixture=out/'cachetrain-first32.fbin';fixture.write_bytes(struct.pack('<II',*train.shape)+train.tobytes())
base=matrix(root/'data/base.fbin','<f4');query=matrix(root/'data/profile.fbin','<f4');truth=matrix(root/'data/profile.truth','<u4')
report={'scope':'Functional verification on rotational HDD; 32 disjoint training fixtures, 32 profile queries. No performance or full-cache-budget claims.','cases':{}}
for method in ['starling','octopus']:
    fixed=out/'bin'/f'{method}-search-cachefix';shutil.copy2(page/method/'build-native/tests/search_disk_index',fixed)
    for cache in [0,128]:
      for version,binary in [('upstream',page/'bundle/bin'/f'{method}-search'),('fixed',fixed)]:
        name=f'{method}-{version}-cache{cache}';dest=results/name;dest.mkdir()
        env=dict(os.environ,LD_LIBRARY_PATH='/home/kec23008/miniconda3/lib',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='4',BC_STATS_PREFIX=str(dest/'native'),BC_CACHE_TRAIN_FILE=str(fixture))
        env.pop('BC_WARMUP_FILE',None);env.pop('BC_PROFILE_IO_PREFIX',None)
        if version=='fixed' and cache:env['BC_CACHE_AUDIT_FILE']=str(dest/'cache-training.csv')
        cmd=['taskset','-c','8-11',str(binary),'--data_type','float','--dist_fn','l2','--index_path_prefix',str(page/'indexes/sift1m'),'--disk_file_path',str(page/'indexes/sift1m_disk.index'),'--query_file',str(root/'data/profile.fbin'),'--gt_file',str(root/'data/profile.truth'),'--result_path',str(dest/'native'),'-K','10','-L','100','-W','16','-T','4','--num_nodes_to_cache',str(cache),'--mem_L','16','--mem_index_path',str(page/'indexes/sift1m_nav10_index'),'--use_page_search','1','--use_ratio','1']
        with (dest/'stdout.log').open('w') as stdout,(dest/'stderr.log').open('w') as stderr:
            subprocess.run(cmd,env=env,stdout=stdout,stderr=stderr,check=True,timeout=600)
        (dest/'command.json').write_text(json.dumps({'command':cmd,'training_fixture_sha256':hashlib.sha256(fixture.read_bytes()).hexdigest(),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest()},indent=2)+'\n')
        ids=matrix(dest/'native_100_idx_uint32.bin','<u4');dist=matrix(dest/'native_100_dists_float.bin','<f4')
        assert ids.shape==dist.shape==(32,10) and ids.max()<1000000
        exact=np.stack([np.sum((np.asarray(base[row],dtype='f8')-np.asarray(query[i],dtype='f8'))**2,axis=1) for i,row in enumerate(ids)])
        assert np.array_equal(exact,np.asarray(dist,dtype='f8'))
        result={'fp64_distances_exact':True,'distances_checked':320,'recall_at_10':sum(len(set(map(int,row))&set(map(int,gt[:10]))) for row,gt in zip(ids,truth))/320}
        if version=='fixed' and cache:
            with (dest/'cache-training.csv').open() as f:rows=list(csv.DictReader(f))
            selected=[r for r in rows if int(r['selected'])]
            assert len(selected)==cache and all(0<=int(r['node_id'])<1000000 and int(r['visits'])>0 for r in selected)
            result.update(training_total_count=sum(int(r['visits']) for r in rows),positive_nodes=sum(int(r['visits'])>0 for r in rows),selected_all_positive=True)
        report['cases'][name]=result
        print(name,result,flush=True)
    for suffix in ['idx_uint32.bin','dists_float.bin']:
        assert (results/f'{method}-upstream-cache0'/f'native_100_{suffix}').read_bytes()==(results/f'{method}-fixed-cache0'/f'native_100_{suffix}').read_bytes()
report['cache0_upstream_fixed_byte_parity']=True
(out/'CACHEFIX_CORRECTNESS.json').write_text(json.dumps(report,indent=2)+'\n')
