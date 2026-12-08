"""One A6000 process: same resident PQ index, real producer, bounded GPU page replay."""
import os,sys,socket,time,json,hashlib,argparse,importlib.util
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--repetitions',type=int,default=2);a=ap.parse_args()
sys.argv=[str(P/'producer_bench.py'),'--library']
spec=importlib.util.spec_from_file_location('producer_bench',P/'producer_bench.py');prod=importlib.util.module_from_spec(spec);spec.loader.exec_module(prod)
import numpy as np,cupy as cp
from page_engine import Engine
engine=Engine(prod.ALL_POS,prod.cells,prod.counts,prod.offsets);prod.RAW_PRESENT=True
outdir=P/('integrated_smoke' if a.smoke else 'integrated');outdir.mkdir(exist_ok=False)
protocol=dict(index_sha256=prod.audit['file_sha256'],query_ids=[4000,8095],queries=4096,R=20000,raw_budget_bytes=8*1024**3,cache_bytes=7*1024**3,staging_bytes=1024**3,total_gpu_cap_bytes=32*1024**3,producer_method=prod.SELECT_METHOD,cpu_route_threads=32,faiss=prod.faiss.__version__,simd='AVX2',simd_level=int(prod.faiss.SIMDConfig.get_level()),page_window=65536,fragment_window=1024**2,scope=['A6000 real producer + GPU grouping/cache admission/gather/distance/top10; same exact candidates and answers checked.','Real HBF is absent. Recorded vector bytes reconstruct only demanded page fragments before timed kernels. Reconstruction, validation and cache perturbation are outside HBF model stages and retained as replay overhead.','Raw page cache and two staging allocations are physically allocated and sum to8GiB. Original uint8 vectors are not expanded into a larger corpus.','CUDA event spans include host launch gaps; are not exclusively SM-active time. CPU route/descriptor preparation recorded separately.','Actual full replay wall time includes offline reconstruction and is not HBF serving latency. End-to-end HBF numbers require separate dependency/resource model.'],source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in [P/'producer_bench.py',P/'page_engine.py',P/'page_kernels.cu',P/'full_driver.py',P/'producer_api.cu',P/'producer_lex.cu',P/'select.cu']})
(outdir/'protocol.json').write_text(json.dumps(protocol,indent=2))
def produce_batch(start,B):
 t=time.perf_counter_ns();labels=prod.route(prod.queries[start:start+B]);route_ms=(time.perf_counter_ns()-t)/1e6
 actual=(((labels&1023)<<10)+(labels>>10)).astype('u4');assert np.array_equal(actual,prod.cells[start:start+B])
 t=time.perf_counter_ns();prod.cells[start:start+B]=actual;prod.N[start:start+B]=prod.counts[actual].sum(axis=1);prod.NB[start:start+B]=((prod.counts[actual]+255)//256).sum(axis=1);gg=prod.groups(np.arange(start,start+B));metadata_ms=(time.perf_counter_ns()-t)/1e6
 rr=[prod.one(ix) for ix in gg]
 return dict(route_ms=route_ms,metadata_ms=metadata_ms,groups=rr)
# Warm every runtime path before formal timing; all output validation remains enabled.
produce_batch(0,64)
for mode in ['query','page']:engine.reset();engine.batch(0,64,mode)
rows=[]
for rep in range(1 if a.smoke else a.repetitions):
 batches=[64] if a.smoke else ([64,128,256,512,1024,2048,4096] if rep%2==0 else [4096,2048,1024,512,256,128,64])
 for B in batches:
  for mode in (['query','page'] if rep%2==0 else ['page','query']):
   engine.reset();engine.answer_tag=f'r{rep}_'
   for start in range(0,64 if a.smoke else 4096,B):
    begin=time.perf_counter_ns();pr=produce_batch(start,B);rr=engine.batch(start,B,mode);wall=(time.perf_counter_ns()-begin)/1e6
    row=dict(rep=rep,**rr,producer=pr,replay_wall_ms=wall)
    name=f'r{rep}_{mode}_B{B}_{start}.json';(outdir/name).write_text(json.dumps(row,indent=2));rows.append(name)
    (outdir/'progress.json').write_text(json.dumps(dict(complete=False,completed_batches=len(rows),last=name)))
   print('COMPLETE',rep,mode,B,flush=True)
(outdir/'manifest.json').write_text(json.dumps(dict(complete=True,rows=rows,protocol='protocol.json',scope='Complete measured component experiment, not physical HBF end-to-end measurement.'),indent=2));print('INTEGRATED COMPLETE',flush=True)
