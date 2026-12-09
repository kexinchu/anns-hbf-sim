#!/usr/bin/env python3
"""One native page-search case; common cooperative lock and memory telemetry."""
import argparse,csv,hashlib,json,os,statistics,struct,subprocess,sys
from pathlib import Path

def matrix_u32(path):
    with open(path,'rb') as f:
        n,d=struct.unpack('<II',f.read(8))
        raw=f.read(n*d*4)
    assert len(raw)==n*d*4
    values=struct.unpack('<'+'I'*(n*d),raw)
    return [values[i*d:(i+1)*d] for i in range(n)]

def percentile(xs,q):
    xs=sorted(xs);p=q*(len(xs)-1);i=int(p);j=min(i+1,len(xs)-1)
    return xs[i]+(xs[j]-xs[i])*(p-i)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/home/kec23008/bc-native-closedloop-20261123'))
    p.add_argument('--index',type=Path,default=Path('/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pagesearch/indexes'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--split',choices=['tune','test','profile'],required=True)
    p.add_argument('--kind',choices=['timing','instrumented'],default='timing')
    p.add_argument('--method',choices=['starling','octopus'],default='octopus')
    p.add_argument('--threads',type=int,default=8);p.add_argument('--cpus',default='32-39')
    p.add_argument('--width',type=int,default=8);p.add_argument('--L',type=int,required=True)
    p.add_argument('--budget-mib',type=int,required=True);p.add_argument('--cold',action='store_true')
    p.add_argument('--cache-artifact',type=Path);p.add_argument('--page-cache-artifact',type=Path);p.add_argument('--page-cache-pages',type=int,default=0);p.add_argument('--cache-nodes',type=int,default=0);p.add_argument('--mem-L',type=int,default=16)
    p.add_argument('--nav-percent',type=int,choices=[1,10,25],default=1)
    p.add_argument('--cache-train',choices=['common','native'],default='common')
    p.add_argument('--use-ratio',type=float,default=1.0);p.add_argument('--target-recall',type=float,default=.95)
    a=p.parse_args();a.root=a.root.resolve();a.index=a.index.resolve();a.output=a.output.resolve()
    assert not a.output.exists() and a.L>=10 and a.threads>0 and a.width>0
    assert a.kind!='instrumented' or a.split=='profile','Timeline capture is limited to the 32-query profile split'
    assert 0<=a.cache_nodes<=1000000
    node_artifact=None
    if a.cache_nodes:
      assert a.cache_artifact
      node_artifact=json.loads(a.cache_artifact.read_text())
      nodefile=a.cache_artifact.parent/'cache_ids.bin'
      assert node_artifact['method']==a.method and node_artifact['nav_percent']==a.nav_percent
      assert a.cache_nodes<=node_artifact['cache_nodes']
      assert hashlib.sha256(nodefile.read_bytes()).hexdigest()==node_artifact['cache_ids_sha256']
      assert hashlib.sha256((a.root/'pagesearch/index-runtime.sha256').read_bytes()).hexdigest()==node_artifact['index_manifest_sha256']
    binary=a.root/'pagesearch/distinct/bin'/f'{a.method}-search-distinct'
    page_artifact=None
    if a.page_cache_pages:
      assert a.page_cache_artifact
      page_artifact=json.loads(a.page_cache_artifact.read_text())
      pagefile=a.page_cache_artifact.parent/'page_offsets.bin'
      assert page_artifact['method']==a.method and page_artifact['nav_percent']==a.nav_percent
      assert 0<a.page_cache_pages<=page_artifact['page_count']
      assert hashlib.sha256(pagefile.read_bytes()).hexdigest()==page_artifact['page_offsets_sha256']
      assert hashlib.sha256((a.root/'pagesearch/index-runtime.sha256').read_bytes()).hexdigest()==page_artifact['index_manifest_sha256']
    nav_prefix='sift1m_nav_index' if a.nav_percent==1 else f'sift1m_nav{a.nav_percent}_index'
    cache_training=a.root/'data/cachetrain.fbin' if a.cache_train=='common' else a.root/'pagesearch/training/sift1m_sample_data.bin'
    env=os.environ.copy()
    env.update(LD_LIBRARY_PATH=str(a.root/'runtime/lib')+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else ''),
      OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS=str(a.threads),
      BC_STATS_PREFIX=str(a.output/'native'),BC_CACHE_TRAIN_FILE=str(cache_training))
    for key in ['BC_CACHE_IDS_IN','BC_CACHE_IDS_OUT','BC_CACHE_TRAIN_ONLY','BC_CACHE_AUDIT_FILE','BC_PAGE_CACHE_FILE','BC_PAGE_CACHE_PAGES']:env.pop(key,None)
    if node_artifact:env['BC_CACHE_IDS_IN']=str(nodefile)
    if page_artifact:env.update(BC_PAGE_CACHE_FILE=str(pagefile),BC_PAGE_CACHE_PAGES=str(a.page_cache_pages))
    if not a.cold:env['BC_WARMUP_FILE']=str(a.root/'data/cachetrain.fbin')
    else:env.pop('BC_WARMUP_FILE',None)
    if a.kind=='instrumented':env['BC_PROFILE_IO_PREFIX']=str(a.output/'timeline')
    else:env.pop('BC_PROFILE_IO_PREFIX',None)
    cmd=['taskset','-c',a.cpus,str(binary),'--data_type','float','--dist_fn','l2',
      '--index_path_prefix',str(a.index/'sift1m'),'--disk_file_path',str(a.index/'sift1m_disk.index'),
      '--query_file',str(a.root/'data'/f'{a.split}.fbin'),'--gt_file',str(a.root/'data'/f'{a.split}.truth'),
      '--result_path',str(a.output/'native'),'-K','10','-L',str(a.L),'-W',str(a.width),'-T',str(a.threads),
      '--num_nodes_to_cache',str(a.cache_nodes),'--mem_L',str(a.mem_L),
      '--mem_index_path',str(a.index/nav_prefix),'--use_page_search','1','--use_ratio',str(a.use_ratio)]
    monitor=[sys.executable,str(a.root/'monitor_native.py'),'--output',str(a.output),
      '--lock',str(a.root/'measurement.lock'),'--budget-mib',str(a.budget_mib),'--',*cmd]
    ret=subprocess.run(monitor,env=env)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config['environment']={k:env.get(k) for k in ['BC_STATS_PREFIX','BC_CACHE_TRAIN_FILE','BC_WARMUP_FILE','BC_PROFILE_IO_PREFIX','BC_PAGE_CACHE_FILE','BC_PAGE_CACHE_PAGES','BC_CACHE_IDS_IN','LD_LIBRARY_PATH']}
    config['binary_sha256']=hashlib.sha256(binary.read_bytes()).hexdigest()
    config['adapter_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (a.output/'case.json').write_text(json.dumps(config,indent=2)+'\n')
    if ret.returncode:raise SystemExit(ret.returncode)
    run=json.loads((a.output/'run.json').read_text())
    meta=json.loads((a.output/f'native_L{a.L}.json').read_text())
    with (a.output/f'native_L{a.L}.csv').open() as f:rows=list(csv.DictReader(f))
    ids=matrix_u32(a.output/f'native_{a.L}_idx_uint32.bin')
    truth=matrix_u32(a.root/'data'/f'{a.split}.truth')
    assert len(ids)==len(truth)==len(rows)==meta['queries']
    assert all(len(row)==10 and len(set(row))==10 and max(row)<1000000 for row in ids)
    recalls=[len(set(row)&set(gt[:10]))/10 for row,gt in zip(ids,truth)]
    times=[float(r['wrapper_us']) for r in rows]
    reads=[int(r['n_4k'])*4096 for r in rows]
    waves=[int(r['nonempty_io_batches']) for r in rows]
    result=dict(method=a.method,split=a.split,kind=a.kind,queries=len(rows),
      recall_at_10=statistics.mean(recalls),native_recall_at_10=meta['native_recall_percent']/100,
      qps=meta['loop_qps'],mean_wrapper_us=statistics.mean(times),p99_wrapper_us=percentile(times,.99),
      logical_requested_bytes_mean=statistics.mean(reads),nonempty_io_batches_mean=statistics.mean(waves),
      p99_nonempty_io_batches=percentile(waves,.99),measured_budget_pass=run['measured_budget_pass'],
      gnu_time_peak_rss_kib=run['gnu_time_peak_rss_kib'],sampled_tree_peak_rss_kib=run['sampled_tree_peak_rss_kib'],
      target_recall_met=statistics.mean(recalls)>=a.target_recall,
      cold_semantics='Skip explicit warmup only; no device-cache reset is claimed' if a.cold else 'Same 512 disjoint native warmup queries at same configuration',
      scopes=['Complete native search invocation, not reranking a frozen shortlist',
       'QPS is wall throughput of the native closed-loop batch; not open-loop queue-inclusive serving',
       'Nonempty I/O batches are native page-search waves, not cross-algorithm semantic DAG depth',
       'Logical 4KiB requests include RAM page-cache hits; only physical_requested_bytes_mean counts submitted storage traffic, neither represents NAND sense events',
       'Timeline-enabled kind is diagnostic and must not supply formal performance comparisons',
       'Recall is independently computed strict top-10 ID intersection with frozen exact truth; native tie-aware recall also retained'])
    physical=[int(r['physical_pages']) for r in rows]
    completed=[int(r['completed_pages']) for r in rows]
    hits=[int(r['page_cache_hits']) for r in rows]
    assert physical==completed and all(p+h==int(r['n_4k']) for p,h,r in zip(physical,hits,rows))
    result.update(physical_requested_bytes_mean=statistics.mean(physical)*4096,physical_completed_bytes_mean=statistics.mean(completed)*4096,page_cache_hits_mean=statistics.mean(hits),physical_nonempty_io_batches_mean=statistics.mean(int(r['physical_io_batches']) for r in rows),page_cache_payload_bytes=a.page_cache_pages*4096,page_cache_artifact=page_artifact,cache_training_mem_L=page_artifact['mem_L'] if page_artifact else None,serving_mem_L=a.mem_L)
    result['scopes'].append('Whole-page cache keeps native search/companion expansion control flow unchanged; logical requests include cache hits, physical bytes count actual aio submissions after hits are copied. All cache data/maps count in serving RSS.')
    if a.kind=='instrumented':
      with (a.output/f'timeline_L{a.L}.csv').open() as f:events=list(csv.DictReader(f))
      for e in events:
        t=[int(e[k]) for k in ['submit_begin_ns','submit_end_ns','compute_end_ns','wait_end_ns']]
        assert t==sorted(t) and int(e['read_bytes'])==4096
      for i,row in enumerate(rows):
        es=[e for e in events if int(e['query_local_id'])==i]
        assert len(es)==int(row['n_4k'])
        assert len(set(int(e['io_wave']) for e in es))==int(row['nonempty_io_batches'])
      result['timeline_read_and_wave_parity']=True
    result['node_cache_artifact']=node_artifact
    result['scopes'].append('Joint native node cache plus reader page cache: node caching may change search flow, so compare quality and outputs independently; all memory counted.')
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
