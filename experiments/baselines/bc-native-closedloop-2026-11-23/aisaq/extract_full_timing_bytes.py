#!/usr/bin/env python3
"""Narrow offline byte certificate for frozen AiSAQ full-inline SIFT128/R64."""
import argparse,csv,hashlib,json,re,statistics
from pathlib import Path
CONTROL='91139492fc476a82ce61d864e7304f1f859d16829a221e786c3c1f71b404f89e'
METRICS='0bc718e0b8a901c5d2bc9cb4d82a8b7a25b65a0f59fffdca48cdba9229732645'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
 config=json.loads((a.case/'config.json').read_text());args=config['args'];run=json.loads((a.case/'run.json').read_text());summary=json.loads((a.case/'summary.json').read_text());cmd=config['native_argv']
 assert args['method'] in ['full-resident','full-aisaq'],'Only full-resident/full-aisaq float128/R64/inline64 is certified'
 method=args['method']
 assert config['binary_sha256']=={'timing':CONTROL,'instrumented':METRICS}[args['kind']],'Uncertified binary'
 assert run['exit_code']==0 and not run.get('timed_out') and summary['complete'] and summary.get('read_completion_guard')
 assert cmd[cmd.index('--data_type')+1]=='float' and cmd[cmd.index('--dist_fn')+1]=='l2' and cmd[cmd.index('-K')+1]=='10'
 assert not any(x in cmd for x in ['--use_reorder_data','--query_filters','--filter_label'])
 logpath=a.case/'native/stdout.log';log=logpath.read_text()
 layout=re.findall(r'Disk-Index File Meta-data: # nodes per sector: (\d+), max node len \(bytes\): (\d+), max node degree: (\d+), inline vectors: (\d+), rearranged index: (\d+), rearrange during search: (\d+)',log)
 assert layout==[('1','2820','64','64','0','0')],layout
 assert ('--use_aisaq' in cmd)==(method=='full-aisaq')
 assert ('search-mode: aisaq' if method=='full-aisaq' else 'search-mode: diskann') in log
 assert 'Disk index uses PQ data compressed down to' not in log
 assert re.search(r'Loaded PQ centroids and in-memory compressed vectors\. #points: 1000000 #dim: 128 #aligned_dim: 128 #chunks: 32',log)
 L=args['L'];wrapper=a.case/f'results_{L}_wrapper.csv';rows=list(csv.DictReader(wrapper.open()))
 assert len(rows)==summary['queries'] and [int(r['query_row']) for r in rows]==list(range(len(rows)))
 output=[]
 for r in rows:
  n=int(r['n_ios']);assert n>=0
  output.append({'query_row':int(r['query_row']),'native_graph_requests':n,'graph_requested_bytes':n*4096,'graph_completed_bytes':n*4096})
 counter=a.case/f'results_{L}_bcstats.csv';parity=None
 if counter.exists():
  detailed=list(csv.DictReader(counter.open()));assert len(detailed)==len(rows)
  for count,r in zip(detailed,output):
   assert int(count['query_row'])==r['query_row'] and int(count['pq_bytes'])==0 and int(count['pq_ios'])==0
   assert int(count['graph_ios'])==r['native_graph_requests'] and int(count['graph_bytes'])==r['graph_requested_bytes'] and int(count['n_ios'])==r['native_graph_requests']
  parity=True
 a.output.mkdir(parents=True)
 with (a.output/'per_query.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
 report={'complete':True,'queries':len(output),'method':method,'kind':args['kind'],'graph_requested_bytes_mean':statistics.fmean(r['graph_requested_bytes'] for r in output),'graph_completed_bytes_mean':statistics.fmean(r['graph_completed_bytes'] for r in output),'native_request_mean':statistics.fmean(r['native_graph_requests'] for r in output),'instrumented_counter_parity_if_present':parity,
  'derivation':'Frozen full-inline path only: loader confirms 1 graph node/sector, float128 R64, 2820-byte record, inline64 and no rearrangement/disk-PQ/reorder. Resident mode reads PQ from RAM. AiSAQ mode covers all neighbors with inline PQ, so agg_nnbrs=0 and external PQ compute_dists is never called; entry-point PQ is initialized in RAM. Both paths use num_sectors_per_node=1; each frontier AlignedRead is 4096 bytes and increments n_ios exactly once. Cache/frontier hits do not increment n_ios. V3 graph completion guard requires res==original_iocb.nbytes and res2==0; successful run therefore completes every counted request fully.',
  'scope':'Native per-query graph host-I/O bytes for this exact certified mode. Excludes index/cache initialization and warmup, which do not use these query stats. Not NAND bytes, unique pages, sense operations, or a formula for auto/external-PQ/different-dimension layouts.',
  'source_provenance':{'upstream_commit':'32881764fad3d2a56b337f17d26cbdd2dca4b554','frozen_control_patch':'cacheplus-v3-control.patch','path':'src/pq_flash_index.cpp: cached_beam_search:1835-1850,2035-2043; aisaq_cached_beam_search:2286-2287,2420-2455,2553-2554,2589-2605,2669-2705,2753-2762; src/linux_aligned_file_reader.cpp: execute_io completion guard; apps/search_disk_index.cpp: wrapper export'},
  'binary_sha256':config['binary_sha256'],'inputs':{str(p.name):sha(p) for p in [a.case/'config.json',a.case/'run.json',a.case/'summary.json',logpath,wrapper]},'extractor_sha256':sha(Path(__file__))}
 (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
