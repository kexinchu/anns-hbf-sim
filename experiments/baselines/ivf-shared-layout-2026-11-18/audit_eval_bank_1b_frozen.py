"""SOURCE ONLY: independent completed-fit audit and fixed64 cold full-page replay.

No fitting, tuning, raw-vector reads, GPU calls or execution before fit terminal.
Freeze keys: authorized_audit_eval, sources{filename:sha}, inputs{path:sha},
paths{fit_freeze,fit_terminal,fit_complete,compact,directory,b_complete,b_launch,
b_audit,membership,inventory,preflight,csr_offsets,csr_ids,csr_pages,csr_masks,
query_journal,layout,legacy_model,original_trace_dir}, output (fresh directory).
All paths except original_trace_dir must occur in inputs. Original qID_pass0.npz
hashes are additionally bound by B query journal source_trace_sha256.
"""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse
import hashlib
import importlib.util
import json
import math
import resource
import signal
import socket
import time
from pathlib import Path
import numpy as np

CHUNK = 262144


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 ** 2), b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def ah(a):
    return hashlib.sha256(np.asarray(a, dtype='<u8').tobytes()).hexdigest()


def decode(keys, lengths):
    keys = np.asarray(keys, dtype=np.uint64)
    f, p = keys >> 38, keys & ((1 << 38) - 1)
    need(np.all(f < 2), 'file namespace')
    for i in (0, 1):
        need(np.all(p[f == i] < lengths[i]), 'page extent')
    return p + np.where(f == 1, lengths[0], 0).astype(np.uint64)


def physical(keys, lengths):
    keys = np.asarray(keys, dtype=np.uint64)
    f = keys >= lengths[0]
    p = keys - np.where(f, lengths[0], 0).astype(np.uint64)
    return (f.astype(np.uint64) << 38) + p


def bank(keys, lengths):
    return (physical(keys, lengths) % 256).astype(np.int64)


def cmap(keys, c, lengths):
    """Independent vectorized implementation of the frozen finite families."""
    out = np.asarray(keys, dtype=np.uint64).copy()
    for f, L in enumerate(lengths):
        base = lengths[0] if f else 0
        take = (keys >= base) & (keys < base + L)
        p = np.asarray(keys[take], dtype=np.uint64) - base
        if c['family'] == 'affine':
            p = (p * c['a'][f] + c['b'][f]) % L
        else:
            row = p // 256
            h = (np.zeros_like(row), row & 255, (row >> 8) & 255, (row & 255) ^ ((row >> 8) & 255))[c['k']]
            h = h ^ (c['phase'] if f else 0)
            p = np.where(p < L // 256 * 256, row * 256 + ((p % 256) ^ h), p)
        out[take] = p + base
    return out


def candidates(lengths):
    cs = [dict(family='affine', a=[1, 1], b=[0, 0], name='identity')]
    cs += [dict(family='affine', a=[1, 1], b=[0, b], name='shift1_' + str(b)) for b in (1, 64, 128)]
    cs += [dict(family='affine', a=list(a), b=[0, 0], name='stride_' + str(a)) for a in ((1, 3), (1, 17), (3, 17), (17, 3))]
    cs += [dict(family='xor', k=k, phase=phase, name='xor_' + str(k) + '_' + str(phase)) for k in range(4) for phase in (0, 128)]
    valid, rejected = [], []
    for c in cs:
        (rejected if c['family'] == 'affine' and any(L and math.gcd(a, L) != 1 for a, L in zip(c['a'], lengths)) else valid).append(c)
    return valid, rejected


def bounds(dest, lengths):
    loads = np.bincount(bank(dest, lengths), minlength=256)
    channels = loads.reshape(16, 16).sum(axis=0)
    mb, mc = int(loads.max(initial=0)), int(channels.max(initial=0))
    tick = max(16320 * mb + 1024, 16320 + 1024 * mc) if len(dest) else 0
    return dict(resource_lb_ticks=tick, resource_lb_us=tick / 6000., max_bank=mb, max_channel=mc)


def original_masks(z, offsets):
    cells, ends, pos = z['cells'], z['ends'], z['positions']
    need(len(pos) == 50000 and np.all(pos[1:] > pos[:-1]), 'original candidate order')
    j = np.searchsorted(ends, pos, side='right') - 1
    address = (cells[j] % 2).astype(np.uint64) * (1 << 50) + offsets[cells[j]].astype(np.uint64) * 4096 + (pos - ends[j]).astype(np.uint64) * 132
    result = {}
    for a in map(int, address):
        left = 132
        while left:
            page, off = divmod(a, 4096)
            take = min(left, 4096 - off)
            bits = ((1 << ((off + take + 63) // 64)) - 1) ^ ((1 << (off // 64)) - 1)
            result[page] = result.get(page, 0) | bits
            left -= take
            a += take
    return np.asarray(list(result), dtype='<u8'), np.asarray(list(result.values()), dtype='<u8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--freeze', type=Path, required=True)
    args = ap.parse_args()
    need(socket.gethostname().startswith(('kexin-server', 'cloudsys01')), 'remote only')
    F, fh, selfhash = read(args.freeze), sha(args.freeze), sha(__file__)
    need(F['authorized_audit_eval'] is True, 'separate root authorization required')
    resource.setrlimit(resource.RLIMIT_AS, (16 * 1024 ** 3, 16 * 1024 ** 3))
    signal.alarm(7200)
    start = time.monotonic()
    root = Path(__file__).resolve().parent
    for n, h in F['sources'].items():
        need(sha(root / n) == h, 'source hash')
    need(F['sources'][Path(__file__).name] == selfhash, 'self source binding')
    paths = {k: Path(v) for k, v in F['paths'].items()}
    required = set('fit_freeze fit_terminal fit_complete compact directory b_complete b_launch b_audit membership inventory preflight csr_offsets csr_ids csr_pages csr_masks query_journal layout legacy_model original_trace_dir'.split())
    need(set(paths) == required, 'path schema')
    for k, p in paths.items():
        if k != 'original_trace_dir':
            need(str(p) in F['inputs'], 'unbound input ' + k)
    for p, h in F['inputs'].items():
        need(sha(p) == h, 'input hash ' + p)
    terminal, fc = read(paths['fit_terminal']), read(paths['fit_complete'])
    fitfreeze = read(paths['fit_freeze'])
    need(terminal['complete'] is True and terminal['returncode'] == 0 and terminal['reason'] is None
         and terminal['fit_complete_sha256'] == sha(paths['fit_complete']), 'fit terminal')
    need(fc['complete'] is True and fc['freeze_sha256'] == sha(paths['fit_freeze']) == terminal['freeze_sha256'], 'fit freeze')
    need(fc['source_sha256'] == fitfreeze['sources'] and fc['input_sha256'] == fitfreeze['inputs'], 'fit manifests')
    for n, h in fitfreeze['sources'].items():
        need(sha(root / n) == h, 'fit source changed')
    for k, p in paths.items():
        if k in fitfreeze['paths']:
            need(str(p) == fitfreeze['paths'][k], 'audit input differs from fit: ' + k)
    for p, h in fitfreeze['inputs'].items():
        need(sha(p) == h, 'fit input mutated')
    compact = read(paths['compact'])
    need(fc['directory_sha256'] == sha(paths['directory']) and fc['compact_frozen_sha256'] == sha(paths['compact']), 'fit outputs')
    need(compact['complete'] and compact['freeze_sha256'] == fc['freeze_sha256'], 'compact freeze')
    c, la, audit, mem, inv, pre = [read(paths[k]) for k in ('b_complete', 'b_launch', 'b_audit', 'membership', 'inventory', 'preflight')]
    need(c['complete'] and audit['complete'] and audit['adapter_complete_sha256'] == sha(paths['b_complete']), 'B audit')
    for key in ('all_candidate_inverse_order_checks','all_ordered_csr_masks_checks','all_stored_native_score_digest_matches','all64_prior_quality_service_parity'):
        need(audit[key] is True, 'B audit gate')
    qids = mem['train_query_ids'] + mem['uniform64']
    need(len(mem['train_query_ids']) == 1917 and len(mem['uniform64']) == 64 and len(set(qids)) == 1981
         and la['query_ids'] == qids and la['roles'] == ['train'] * 1917 + ['eval'] * 64, 'membership')
    for k in ('csr_offsets', 'csr_ids', 'csr_pages', 'csr_masks', 'query_journal'):
        need(sha(paths[k]) == c['outputs'][paths[k].name], 'B CSR/journal hash')
    lengths = inv['file_pages']; S = sum(lengths)
    need(S == pre['S'] and inv['extent_audit']['complete'], 'inventory')
    need(pre['complete'] is True and pre['Q'] == 1917 and pre['fit_authorized'] is False
         and pre['legacy_cost_sentinel_safe'] is True and pre['P'] == fc['touched_pages']
         and fc['training_queries'] == 1917, 'preflight completion/count/sentinel')
    need(sha(paths['layout']) == inv['extent_audit']['layout_sha256'], 'layout extent binding')
    for k, pk in (('complete', 'b_complete'), ('launch', 'b_launch'), ('membership', 'membership'), ('inventory', 'inventory')):
        need(pre['bindings'][k] == sha(paths[pk]), 'preflight binding')
    off = np.fromfile(paths['csr_offsets'], dtype='<u8'); ids = np.fromfile(paths['csr_ids'], dtype='<u4')
    need(len(off) == 1982 and off[0] == 0 and np.all(off[1:] >= off[:-1]) and ids.tolist() == qids, 'CSR shape')
    need(int(off[1917]) == pre['I'] == fc['training_incidents'], 'train incidence binding')
    need(paths['csr_pages'].stat().st_size == paths['csr_masks'].stat().st_size == 8 * int(off[-1]), 'CSR sizes')
    pages = np.memmap(paths['csr_pages'], dtype='<u8', mode='r'); masks = np.memmap(paths['csr_masks'], dtype='<u8', mode='r')
    need(paths['directory'].stat().st_size == 4 * S, 'directory size')
    directory = np.memmap(paths['directory'], dtype='<u4', mode='r')
    seen = np.zeros(S, dtype=bool)
    for lo in range(0, S, CHUNK):
        values = np.asarray(directory[lo:lo + CHUNK])
        need(np.all(values < S) and len(np.unique(values)) == len(values), 'directory range/local duplicate')
        need(not np.any(seen[values]), 'directory crosschunk duplicate')
        seen[values] = True
    need(np.all(seen), 'directory missing slot')
    seen[:] = False
    greedy_score = 0
    for q in range(1917):
        dense = decode(pages[int(off[q]):int(off[q + 1])], lengths)
        need(len(np.unique(dense)) == len(dense), 'training row duplicate')
        seen[dense] = True
        greedy_score += bounds(np.asarray(directory[dense]), lengths)['resource_lb_ticks']
    need(greedy_score == fc['greedy_training_proxy_ticks'], 'independent greedy training score')
    quota_src = np.zeros(256, dtype=np.int64); quota_dst = quota_src.copy()
    for lo in range(0, S, CHUNK):
        src = np.arange(lo, min(lo + CHUNK, S), dtype=np.uint64)
        selected = seen[lo:lo + len(src)]; dst = np.asarray(directory[lo:lo + len(src)])
        need(np.array_equal(src[~selected], dst[~selected]), 'untouched identity')
        quota_src += np.bincount(bank(src[selected], lengths), minlength=256)
        quota_dst += np.bincount(bank(dst[selected], lengths), minlength=256)
    need(int(seen.sum()) == pre['P'] and quota_src.tolist() == quota_dst.tolist() == pre['decoded_bank_touched_quotas'], 'decoded touched quotas')
    del seen
    valid, rejected = candidates(lengths)
    report = compact['report']
    need(report['rejected'] == rejected and len(report['candidates']) == len(valid), 'finite compact family')
    hashes = {}; winner = None; best = None
    for spec, recorded in zip(valid, report['candidates']):
        need(spec == recorded['candidate'], 'compact candidate order/spec')
        digest = hashlib.sha256()
        for lo in range(0, S, CHUNK):
            digest.update(cmap(np.arange(lo, min(lo + CHUNK, S), dtype=np.uint64), spec, lengths).astype('<u4').tobytes())
        h = digest.hexdigest()
        if h in hashes:
            need(recorded['duplicate_of'] == hashes[h], 'compact duplicate identity')
            continue
        hashes[h] = spec['name']; total = 0
        for q in range(1917):
            dense = decode(pages[int(off[q]):int(off[q + 1])], lengths)
            total += bounds(cmap(dense, spec, lengths), lengths)['resource_lb_ticks']
        need(recorded['mapping_sha256'] == h and recorded['score_ticks'] == total, 'independent compact score/fingerprint')
        if best is None or total < best:
            best, winner = total, spec
    need(winner == compact['winner'] and best == report['selected_score_ticks'], 'train-only winner/tie')
    out = Path(F['output']); need(not out.exists(), 'fresh output'); out.mkdir()
    with (out / 'fit_audit.json').open('x') as f:
        json.dump(dict(complete=True, full_bijection=True, untouched_identity=True, decoded_quotas=True,
                       independent_train_compact_winner=True, freeze_sha256=fh), f, indent=2)
    # Import the frozen cold model only after independent fit integrity succeeds.
    spec = importlib.util.spec_from_file_location('frozen_legacy_model', paths['legacy_model'])
    model = importlib.util.module_from_spec(spec); spec.loader.exec_module(model)
    layout = np.load(paths['layout']); raw_offsets = layout['offsets']
    journal = [json.loads(s) for s in paths['query_journal'].read_text().splitlines()]
    need([r['qid'] for r in journal] == qids, 'journal order')
    results = []
    for q in range(1917, 1981):
        r = journal[q]; qid = qids[q]
        need(r['role'] == 'eval', 'eval role')
        p = np.asarray(pages[int(off[q]):int(off[q + 1])]); m = np.asarray(masks[int(off[q]):int(off[q + 1])])
        need(ah(p) == r['ordered_page_sha256'] and ah(m) == r['ordered_mask_sha256'] and np.all(m != 0), 'same actual coorder order/masks')
        dense = decode(p, lengths); need(len(np.unique(dense)) == len(dense), 'eval unique')
        original_path = paths['original_trace_dir'] / ('q' + str(qid) + '_pass0.npz')
        need(sha(original_path) == r['source_trace_sha256'], 'original same-query trace SHA')
        with np.load(original_path) as z:
            op, om = original_masks(z, raw_offsets)
        need(ah(op) == r['fixed_original']['ordered_page_sha256'] and ah(om) == r['fixed_original']['ordered_mask_sha256'], 'original page/mask reconstruction')
        arms = dict(originalstripe=(decode(op, lengths), om), geometrystripe=(dense, m),
                    geometryxor_1_0=(cmap(dense, dict(family='xor', k=1, phase=0, name='xor_1_0'), lengths), m),
                    geometrycompactselected=(cmap(dense, winner, lengths), m), geometrygreedy=(np.asarray(directory[dense]), m))
        row = dict(qid=qid, scope='Fixed64 development set, not newly unseen validation',
                   quality_original=r['original_quality'], quality_coorder=r['coorder_quality'], arms={})
        for name, (dst, mask) in arms.items():
            wire = physical(dst, lengths)
            need(len(np.unique(wire)) == len(dst), 'mapping must preserve distinct pages')
            req = {int(k): int(bits).bit_count() * 64 for k, bits in zip(wire, mask)}
            value = model.simulate([req], banks=256, channels=16, tr=2.72, cbw=24000., slots=2, full=True, outstanding=32)
            value.update(bounds(dst, lengths)); need(value['senses'] == len(dst), 'cold senses')
            row['arms'][name] = value
        for name, reference in (('originalstripe', r['fixed_original']), ('geometrystripe', r['actual_coorder'])):
            for metric in ('service_us', 'lb_us', 'pages', 'senses', 'bytes', 'max_bank'):
                need(abs(row['arms'][name][metric] - reference['full_output_model'][metric]) < 1e-7, 'B same-model parity ' + metric)
        need(len({row['arms'][name]['senses'] for name in arms if name != 'originalstripe'}) == 1, 'equal geometry senses')
        results.append(row)
    for p, h in F['inputs'].items():
        need(sha(p) == h, 'input changed during audit/eval')
    for n, h in F['sources'].items():
        need(sha(root / n) == h, 'source changed during audit/eval')
    need(sha(args.freeze) == fh and sha(__file__) == selfhash, 'freeze/source changed')
    aggregate = {name: {metric: float(np.mean([r['arms'][name][metric] for r in results]))
                        for metric in ('service_us', 'lb_us', 'resource_lb_us', 'senses', 'pages')}
                 for name in results[0]['arms']}
    with (out / 'result.json').open('x') as f:
        json.dump(dict(complete=True, freeze_sha256=fh, rows=results, means=aggregate,
                       wall_seconds=time.monotonic() - start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       scope='Cold full4096 virtual page replay, fixed64 development. No physical directory/sector endpoint or end-to-end claim.'), f, indent=2)


if __name__ == '__main__':
    main()
