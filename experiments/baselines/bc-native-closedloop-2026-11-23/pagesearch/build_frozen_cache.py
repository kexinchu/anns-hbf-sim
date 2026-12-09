#!/usr/bin/env python3
"""Construct a native static cache-ID artifact under the common device lock."""
import argparse,csv,hashlib,json,os,struct,subprocess,sys
from pathlib import Path
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/home/kec23008/bc-native-closedloop-20261123'))
p.add_argument('--index',type=Path,default=Path('/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pagesearch/indexes'))
p.add_argument('--output',type=Path,required=True);p.add_argument('--method',choices=['starling','octopus'],required=True)
p.add_argument('--nav-percent',type=int,choices=[1,10,25],required=True);p.add_argument('--mem-L',type=int,default=16)
p.add_argument('--cache-nodes',type=int,required=True);p.add_argument('--cache-train',choices=['common','native'],default='native')
p.add_argument('--threads',type=int,default=8);p.add_argument('--cpus',default='32-39');a=p.parse_args()
assert 0<a.cache_nodes<=1000000 and not a.output.exists()
binary=a.root/'pagesearch/cachefreeze/bin'/f'{a.method}-search-cachefreeze'
training=a.root/'data/cachetrain.fbin' if a.cache_train=='common' else a.root/'pagesearch/training/sift1m_sample_data.bin'
with training.open('rb') as f:training_shape=struct.unpack('<II',f.read(8))
nav='sift1m_nav_index' if a.nav_percent==1 else f'sift1m_nav{a.nav_percent}_index'
env=dict(os.environ,LD_LIBRARY_PATH=str(a.root/'runtime/lib')+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else ''),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS=str(a.threads),
 BC_CACHE_TRAIN_FILE=str(training),BC_CACHE_IDS_OUT=str(a.output/'cache_ids.bin'),BC_CACHE_AUDIT_FILE=str(a.output/'cache-training.csv'),BC_CACHE_TRAIN_ONLY='1')
for key in ['BC_CACHE_IDS_IN','BC_WARMUP_FILE','BC_STATS_PREFIX','BC_PROFILE_IO_PREFIX']:env.pop(key,None)
cmd=['taskset','-c',a.cpus,str(binary),'--data_type','float','--dist_fn','l2','--index_path_prefix',str(a.index/'sift1m'),'--disk_file_path',str(a.index/'sift1m_disk.index'),'--query_file',str(a.root/'data/cachetrain.fbin'),'--gt_file',str(a.root/'data/cachetrain.truth'),'--result_path',str(a.output/'unused'),'-K','10','-L','100','-W','16','-T',str(a.threads),'--num_nodes_to_cache',str(a.cache_nodes),'--mem_L',str(a.mem_L),'--mem_index_path',str(a.index/nav),'--use_page_search','1','--use_ratio','1']
subprocess.run([sys.executable,str(a.root/'monitor_native.py'),'--output',str(a.output),'--lock',str(a.root/'measurement.lock'),'--',*cmd],env=env,check=True)
raw=(a.output/'cache_ids.bin').read_bytes();magic,count=struct.unpack('<II',raw[:8]);ids=struct.unpack('<'+'I'*count,raw[8:])
assert magic==0x31434342 and count==a.cache_nodes and len(set(ids))==count and max(ids)<1000000
with (a.output/'cache-training.csv').open() as f:rows=list(csv.DictReader(f))
run=json.loads((a.output/'run.json').read_text())
doc=dict(format='BCC1 little-endian uint32 count and ranked node IDs',method=a.method,nav_percent=a.nav_percent,mem_L=a.mem_L,cache_nodes=count,
 training_kind=a.cache_train,training_shape=training_shape,training_file_sha256=sha(training),training_parameters={'L':15,'width':6,'use_ratio':1,'threads':a.threads},
 cache_ids_sha256=sha(a.output/'cache_ids.bin'),binary_sha256=sha(binary),
 index_manifest_sha256=sha(a.root/'pagesearch/index-runtime.sha256'),
 positive_nodes=sum(int(r['visits'])>0 for r in rows),selected_zero_count=sum(int(r['visits'])==0 and int(r['selected']) for r in rows),
 construction_wall_seconds=run['launch_to_exit_seconds'],construction_peak_rss_kib=run['gnu_time_peak_rss_kib'],
 scope='Static cache-list construction only; corpus and navigation loaded for training, no serving benchmark. Later serving imports IDs with official load_cache_list, charges its complete process RSS, and must preserve data/method/navigation identity.')
(a.output/'cache_artifact.json').write_text(json.dumps(doc,indent=2)+'\n');print(json.dumps(doc,indent=2))
