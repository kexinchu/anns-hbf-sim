#!/usr/bin/env python3
"""32-query build-host correctness only; intentionally no SSD performance claim."""
import os,subprocess
from pathlib import Path
r=Path(__file__).resolve().parent;data=r.parent/'data'
for method in ['starling','octopus']:
    prefix=r/'correctness'/f'{method}-profile-v3'
    assert not Path(str(prefix)+'.log').exists()
    env=dict(os.environ,LD_LIBRARY_PATH='/home/kec23008/miniconda3/lib',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='4',
       BC_STATS_PREFIX=str(prefix),BC_PROFILE_IO_PREFIX=str(r/'correctness'/f'{method}-timeline-v3'))
    env.pop('BC_WARMUP_FILE',None)
    cmd=['taskset','-c','8-11',str(r/'bundle/bin'/f'{method}-search'),
      '--data_type','float','--dist_fn','l2','--index_path_prefix',str(r/'indexes/sift1m'),
      '--disk_file_path',str(r/'indexes/sift1m_disk.index'),'--query_file',str(data/'profile.fbin'),
      '--gt_file',str(data/'profile.truth'),'--result_path',str(prefix),'-K','10','-L','100',
      '-W','8','-T','4','--num_nodes_to_cache','0','--mem_L','10',
      '--mem_index_path',str(r/'indexes/sift1m_nav_index'),'--use_page_search','1','--use_ratio','1']
    with Path(str(prefix)+'.log').open('wb') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300)
print('Both final native drivers completed actual profile queries.')
