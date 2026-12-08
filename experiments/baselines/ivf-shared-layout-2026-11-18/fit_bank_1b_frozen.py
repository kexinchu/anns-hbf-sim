"""SOURCE ONLY: one fixed ordinary compact selection and greedy bank placement.
No evaluation entrypoint. Parent run_bank_1b_frozen.py supplies hard watchdog.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,gc,hashlib,json,resource,signal,socket,time
from pathlib import Path
import numpy as np
assert socket.gethostname() in ('kexin-server','cloudsys01') or socket.gethostname().startswith('cloudsys01.')
LIB_SHA='b9e7ae1f87ea35c623e5d2419e7ea643286604186ad90a626e4bbbba5d207fc2'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def atomic(p,x):
 t=p.with_suffix('.tmp')
 with t.open('x') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p);fd=os.open(p.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
def snap():return dict(peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,monotonic=time.monotonic())
a=argparse.ArgumentParser();a.add_argument('--freeze',required=True);args=a.parse_args();fp=Path(args.freeze);F=load(fp);fh=sha(fp)
assert F['authorized_fit'] is True and F['policy']=='ordinary_compact_union_then_unchanged_greedy_v1'
assert F['cpu_threads']==1 and F['memory_bytes'] in (16*1024**3,24*1024**3) and 0<F['wall_seconds']<=21600 and F['output_bytes']>=512*1024**2
resource.setrlimit(resource.RLIMIT_AS,(F['memory_bytes'],F['memory_bytes']));resource.setrlimit(resource.RLIMIT_CPU,(F['wall_seconds'],F['wall_seconds']));signal.alarm(F['wall_seconds'])
root=Path(__file__).resolve().parent
assert set(F['sources'])=={'fit_bank_1b_frozen.py','run_bank_1b_frozen.py','bank_page_incidence.py'}
for n,h in F['sources'].items():assert sha(root/n)==h
assert F['sources']['bank_page_incidence.py']==LIB_SHA
for p,h in F['inputs'].items():assert sha(p)==h
paths={k:Path(v) for k,v in F['paths'].items()};required={'b_complete','b_launch','b_audit','membership','inventory','preflight','tiny_provenance','tiny_result','csr_offsets','csr_ids','csr_pages'};assert set(paths)==required and set(map(str,paths.values()))<=set(F['inputs'])
c=load(paths['b_complete']);la=load(paths['b_launch']);audit=load(paths['b_audit']);m=load(paths['membership']);inv=load(paths['inventory']);pre=load(paths['preflight'])
assert c['complete'] and audit['complete'] and audit['adapter_complete_sha256']==sha(paths['b_complete'])
assert (c['queries'],c['train_queries'],c['eval_queries'])==(1981,1917,64)
assert all(audit[k] for k in ('all_candidate_inverse_order_checks','all_ordered_csr_masks_checks','all_stored_native_score_digest_matches','all64_prior_quality_service_parity'))
assert len(m['train_query_ids'])==1917 and len(m['uniform64'])==64 and len(set(m['train_query_ids']+m['uniform64']))==1981
assert la['query_ids']==m['train_query_ids']+m['uniform64'] and la['roles']==['train']*1917+['eval']*64
assert pre['complete'] and pre['fit_authorized'] is False and pre['legacy_cost_sentinel_safe'] and pre['Q']==1917
for k,p in [('complete',paths['b_complete']),('launch',paths['b_launch']),('membership',paths['membership']),('inventory',paths['inventory'])]:assert pre['bindings'][k]==sha(p)
assert pre['future_fit_allowance']['total_bytes']<=F['memory_bytes']
# Exact prior tiny output/provenance hashes are approved in root freeze; no rerun.
assert F['tiny_pass_reviewed'] is True
tiny=load(paths['tiny_result']);tp=load(paths['tiny_provenance'])
assert all(tiny[k] is True for k in ('complete','legacy_exact_map_parity','two_file_crossing_payload','compact_permutations')) and tp['returncode']==0
assert {Path(p).name:h for p,h in tp['source_sha256'].items()}['bank_page_incidence.py']==LIB_SHA
assert inv['extent_audit']['complete'] and inv['file_bytes']==[4096*x for x in inv['file_pages']]
for p in ('csr_offsets','csr_ids','csr_pages'):assert sha(paths[p])==c['outputs'][paths[p].name]
from bank_page_incidence import Slots,csr_from_page_keys,choose_compact,greedy,check_permutation,score
slots=Slots(tuple(inv['file_pages']));assert slots.total==inv['total_slots']==pre['S']
out=Path(F['output'])/'fit';assert not out.exists();out.mkdir();start=time.monotonic();phase={};atomic(out/'launch.json',dict(freeze_sha256=fh,source_sha256=F['sources'],input_sha256=F['inputs'],training_queries=m['train_query_ids'],policy=F['policy'],memory_bytes=F['memory_bytes'],wall_seconds=F['wall_seconds'],scope='Training only. Whole CSR file hash includes eval bytes for integrity; no eval outcomes or per-query NPZ opened.'))
t=time.monotonic();off=np.fromfile(paths['csr_offsets'],dtype='<u8');ids=np.fromfile(paths['csr_ids'],dtype='<u4');assert len(off)==1982 and np.array_equal(ids,la['query_ids']) and off[0]==0 and np.all(off[1:]>=off[:-1]);I=int(off[1917]);assert I==pre['I']
# Only the training prefix is mapped/decoded; evaluation pages and masks absent.
keys=np.memmap(paths['csr_pages'],dtype='<u8',mode='r',shape=(I,));fitoff,fitpages,ordered=csr_from_page_keys(slots,off[:1918],keys);del keys,ordered,off,ids;gc.collect();phase['csr_conversion']=dict(seconds=time.monotonic()-t,**snap())
assert len(fitpages)==I and int(np.diff(fitoff).max())==pre['max_row_pages']
atomic(out/'phase_status.json',phase)
t=time.monotonic();winner,compact=choose_compact(slots,fitoff,fitpages);assert len([r for r in compact['candidates'] if 'score_ticks' in r])<=15;phase['compact_selection']=dict(seconds=time.monotonic()-t,**snap());atomic(out/'compact_frozen.json',dict(complete=True,winner=winner,report=compact,freeze_sha256=fh,scope='Selected on1917 training only; no evaluation outcome opened'))
atomic(out/'phase_status.json',phase)
t=time.monotonic();directory,report=greedy(slots,fitoff,fitpages);phase['greedy_including_library_bijection']=dict(seconds=time.monotonic()-t,**snap());assert report['touched_pages']==pre['P'] and report['bank_quotas']==pre['decoded_bank_touched_quotas'] and report['assigned']==report['bank_quotas']
# Check complete permutation and untouched identity independently from greedy loops.
t=time.monotonic();check_permutation(slots,directory);touched=np.zeros(slots.total,dtype=bool);touched[fitpages]=True
for lo in range(0,slots.total,262144):
 hi=min(lo+262144,slots.total);segment=directory[lo:hi];assert np.array_equal(segment[~touched[lo:hi]],np.arange(lo,hi,dtype='u4')[~touched[lo:hi]])
assert np.count_nonzero(touched)==pre['P'];del touched;gc.collect();phase['postfit_permutation_identity']=dict(seconds=time.monotonic()-t,**snap())
t=time.monotonic();greedy_proxy=score(slots,fitoff,fitpages,lambda p:int(directory[p]));phase['greedy_training_proxy']=dict(seconds=time.monotonic()-t,**snap());dest=out/'trained_directory.u32'
with dest.open('xb') as f:directory.astype('<u4',copy=False).tofile(f);f.flush();os.fsync(f.fileno())
assert dest.stat().st_size==4*slots.total
for n,h in F['sources'].items():assert sha(root/n)==h
for p,h in F['inputs'].items():assert sha(p)==h
assert sha(fp)==fh and sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<=F['output_bytes']
atomic(out/'complete.json',dict(complete=True,freeze_sha256=fh,source_sha256=F['sources'],input_sha256=F['inputs'],directory_sha256=sha(dest),directory_bytes=dest.stat().st_size,compact_frozen_sha256=sha(out/'compact_frozen.json'),training_queries=1917,training_incidents=I,touched_pages=pre['P'],greedy_report=report,greedy_training_proxy_ticks=greedy_proxy,phases=phase,wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Ordinary fixed compact family and unchanged greedy placement, offline wholepage permutation. No evaluation, physical rewrite, online directory allocation, GPU, E2E or novelty evidence.'))
print('COMPLETE',flush=True)
