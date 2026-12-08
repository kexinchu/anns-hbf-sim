"""Remote CPU-only page-mask command accounting; no scheduling or GPU work."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import socket,json,hashlib,time
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
ROOT=Path('/home/kexin/ivf-shared-layout-2026-11-18')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(v):
 x=np.asarray(v,dtype='f8');return dict(mean=float(x.mean()),p95=float(np.quantile(x,.95)),p99=float(np.quantile(x,.99)),min=float(x.min()),max=float(x.max()))
base=ROOT/'resident8/custom64_receive_bytes_accounting'; previous=json.loads((base/'per_query.json').read_text())
m=np.load('/data/bigann1b-gate/imi-layout.npz');counts,offsets=m['counts'],m['offsets']
start=time.monotonic();allrows={};summaries={}
for bits in (6,8):
 rows=[]; hist=np.zeros(65,dtype='i8');D=ROOT/f'resident{bits}'/f'ordinary_serving_sample64_{bits}_custom_v1'
 for old in previous[str(bits)]:
  q=old['qid'];p=D/f'q{q}_pass0.npz';assert sha(p)==old['npz_sha256']
  with np.load(p) as z: pos,cells,ends=z['positions'],z['cells'],z['ends']
  assert hashlib.sha256(pos.tobytes()).hexdigest()==old['positions_sha256']
  assert np.array_equal(ends,np.r_[0,np.cumsum(counts[cells])])
  group=np.searchsorted(ends,pos,side='right')-1;c=cells[group]
  addr=(c%2).astype('i8')*(1<<50)+offsets[c].astype('i8')*4096+(pos-ends[group])*132
  first,last=addr//64,(addr+131)//64
  sectors=np.unique(np.concatenate([(first+j)[first+j<=last] for j in range(4)]))
  pages,occupancy=np.unique(sectors//64,return_counts=True)
  assert len(pages)==old['raw_pages'] and len(sectors)*64==old['unique_64B_sector_bytes']
  # Page boundary always starts a new command even for consecutive addresses.
  starts=np.r_[True,(np.diff(sectors)!=1)|(np.diff(sectors//64)!=0)]
  runs=int(starts.sum());assert len(pages)<=runs<=len(sectors)
  full=int(np.sum(occupancy==64));partial=len(pages)-full
  hist+=np.bincount(occupancy,minlength=65)
  rows.append(dict(qid=q,positions_sha256=old['positions_sha256'],npz_sha256=old['npz_sha256'],raw_addresses_i64_sha256=hashlib.sha256(addr.astype('<i8').tobytes()).hexdigest(),page_mask_sectors_i64_sha256=hashlib.sha256(sectors.astype('<i8').tobytes()).hexdigest(),full_page_burst_commands=len(pages),S64_commands=len(sectors),conditional_maximal_burst_run_commands=runs,full_pages=full,partial_pages=partial,full_page_fraction=full/len(pages),partial_page_fraction=partial/len(pages),sector_density=len(sectors)/(64*len(pages)),partial_page_sector_density=float(occupancy[occupancy<64].mean()/64) if partial else 0.,runs_per_page=runs/len(pages),S64_commands_per_page=len(sectors)/len(pages)))
 allrows[str(bits)]=rows
 keys=[k for k in rows[0] if k not in ['qid','positions_sha256','npz_sha256','raw_addresses_i64_sha256','page_mask_sectors_i64_sha256']]
 summaries[str(bits)]=dict(queries=len(rows),per_query_distributions={k:stats([r[k] for r in rows]) for k in keys},page_weighted_occupancy_histogram_0_to_64=hist.tolist(),sum_commands={k:sum(r[k] for r in rows) for k in ['full_page_burst_commands','S64_commands','conditional_maximal_burst_run_commands']},page_weighted_sector_density=sum(r['S64_commands'] for r in rows)/(64*sum(r['full_page_burst_commands'] for r in rows)))
out=ROOT/'resident8/custom64_sector_command_accounting';out.mkdir(exist_ok=False)
(out/'per_query.json').write_text(json.dumps(allrows,indent=2))
summary=dict(scope='Same custom64 selected-address page masks. Exact S64 command count assumes one64B sector per command; maximal contiguous sector runs are counted separately within each4KiB page and file namespace. Burst-run command count is conditional on BCS variable-length contiguous-burst capability, not established hardware behavior, latency, scheduling or quality evidence. Full-page bytes/H is response/receive rate under legacy full-output; GDDR write rate only if full pages materialize in GDDR. Direct L2/SM consumption or streaming compaction could avoid full GDDR writes and are not implemented here.',source_sha256=sha(__file__),prior_per_query_sha256=sha(base/'per_query.json'),prior_summary_sha256=sha(base/'summary.json'),elapsed_s=time.monotonic()-start,results=summaries)
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
