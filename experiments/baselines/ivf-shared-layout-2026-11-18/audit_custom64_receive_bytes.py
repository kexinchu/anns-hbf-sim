"""Remote-only accounting; no GPU, score generation, quality rerun or model edits."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import socket, json, hashlib, time
from pathlib import Path
import numpy as np
assert socket.gethostname() == 'kexin-server'
ROOT = Path('/home/kexin/ivf-shared-layout-2026-11-18')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest = ROOT/'resident8/ordinary_entrypoint_performance_membership.json'
assert sha(manifest) == '3e23745508090c364f3852081120fea51738619e088c5fde8b5425c985bb1020'
qids = json.loads(manifest.read_text())['uniform_query_ids']
auditpath = ROOT/'resident8/ordinary_uniform64_audit_custom6_custom8/per_query.json'
audits = json.loads(auditpath.read_text())
metadata = Path('/data/bigann1b-gate/imi-layout.npz')
m = np.load(metadata); counts, offsets = m['counts'], m['offsets']
model = ROOT/'legacy_simulate.py'
assert sha(model) == 'bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'
start = time.monotonic(); details = {}; summary = {}
def stats(v):
    x = np.asarray(v, dtype='f8')
    return dict(mean=float(x.mean()), p95=float(np.quantile(x, .95)), p99=float(np.quantile(x, .99)), min=float(x.min()), max=float(x.max()))
for bits in (6,8):
    name = f'ordinary_serving_sample64_{bits}_custom_v1'
    directory = ROOT/f'resident{bits}'/name
    a = audits[name]; assert sha(directory/'results.json') == a['result_sha256']
    r = json.loads((directory/'results.json').read_text()); assert r['complete']
    rows = []
    for q in qids:
        prior = [v for v in a['rows'] if v['qid'] == q]
        assert len(prior) == 3 and len({v['positions_sha256'] for v in prior}) == 1
        with np.load(directory/f'q{q}_pass0.npz') as z:
            pos, cells, ends = z['positions'], z['cells'], z['ends']
        assert hashlib.sha256(pos.tobytes()).hexdigest() == prior[0]['positions_sha256']
        assert np.array_equal(ends, np.r_[0, np.cumsum(counts[cells])])
        group = np.searchsorted(ends, pos, side='right')-1
        c = cells[group]; local = pos-ends[group]
        addr = (c%2).astype('i8')*(1<<50)+offsets[c].astype('i8')*4096+local*132
        s = np.sort(addr); assert np.all(np.diff(s) >= 132)
        # Namespaces are multiples of both page and sector sizes. Ranges are
        # inclusive through byte131, retaining ID plus vector and crossings.
        first, last = addr//64, (addr+131)//64
        sectors = np.unique(np.concatenate([(first+j)[first+j <= last] for j in range(4)]))
        pages = np.unique(np.r_[addr//4096, (addr+131)//4096])
        assert len(pages) == prior[0]['raw_pages']
        assert len(np.unique(sectors//64)) == len(pages)
        H = prior[0]['hbf_service_us']; assert H > 0
        bytecounts = dict(full_page_bytes=int(len(pages)*4096), unique_record_bytes=int(len(addr)*132), unique_64B_sector_bytes=int(len(sectors)*64))
        assert bytecounts['unique_record_bytes'] <= bytecounts['unique_64B_sector_bytes'] <= bytecounts['full_page_bytes']
        rows.append(dict(qid=q, selected_records=len(addr), raw_pages=len(pages), record_page_crossings=int(np.sum(addr//4096 != (addr+131)//4096)), hbf_service_us=H, positions_sha256=prior[0]['positions_sha256'], npz_sha256=sha(directory/f'q{q}_pass0.npz'), **bytecounts, required_receive_write_B_per_s={k:v/(H*1e-6) for k,v in bytecounts.items()}))
    details[str(bits)] = rows
    summary[str(bits)] = dict(queries=len(rows), repeats_collapsed_only_after_same_set_guard=True, hbf_service_us=stats([r['hbf_service_us'] for r in rows]), bytes={k:stats([r[k] for r in rows]) for k in bytecounts}, required_receive_write_B_per_s={k:stats([r['required_receive_write_B_per_s'][k] for r in rows]) for k in bytecounts}, ratio_of_summed_bytes_to_summed_service_B_per_s={k:sum(r[k] for r in rows)/(sum(r['hbf_service_us'] for r in rows)*1e-6) for k in bytecounts}, total_record_page_crossings=sum(r['record_page_crossings'] for r in rows))
out = ROOT/'resident8/custom64_receive_bytes_accounting'; out.mkdir(exist_ok=False)
(out/'per_query.json').write_text(json.dumps(details, indent=2))
result = dict(scope='Uniform64 custom actual addresses; byte accounting only, no measured GPU ingress bandwidth. Full-page bytes are unchanged HBF model output; records/sectors are hypothetical filtered payload accounting, not asserted physical transactions or rerun latency. Per-query rates use the SAME unchanged full-page HBF duration. No GPU context or raw read.', source_sha256=sha(__file__), manifest_sha256=sha(manifest), prior_audit_sha256=sha(auditpath), metadata_sha256=sha(metadata), unchanged_model_sha256=sha(model), elapsed_s=time.monotonic()-start, results=summary)
(out/'summary.json').write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2))
