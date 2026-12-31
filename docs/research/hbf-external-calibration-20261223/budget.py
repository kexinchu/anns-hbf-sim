"""Arithmetic on archived counts only. No simulator, no generated trace, no fitted rates."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
E36 = ROOT / 'experiments/E036_detailed-hbf-p0'
PAGE, CH, TR = 4096, 16, 20_000_000  # bytes, channels, ps
TARGET, LINK = 3000, 188  # decimal GB/s, aggregate and per channel
RAW32 = ROOT / 'experiments/E032_ocp-bank-submit/results/replay-confirm-001/raw/passes.csv'
RAW_HASH = '32c14d78005b1b1997ce78056a20b944eb63182ec899d460602ebc52a5b0fa9c'
TRACE = '59f23e79dc143eeb3ddb661e84594d18909763754b792ff33d25d20b56409366'


def ceildiv(n, d):
    return (n + d - 1) // d


def tx(size, rate=LINK):
    return ceildiv(size * 1000, rate)


def per_ch(target, duration):
    return ceildiv(target * duration, CH * PAGE * 1000)


def gbps(size, time_ps):
    return round(size * 1000 / time_ps, 9)


def response_bound(widths, split):
    def cost(i):
        size = (i + 1) * 1024
        return size // 64 * tx(64) if split else tx(size)
    return max(sum(count * cost(i) for i, count in enumerate(widths[j:j+4]))
               for j in range(0, 4 * CH, 4))


def trace_counts():
    data = json.loads((E36 / 'configs/loads.json').read_text())
    assert data['sha256'] == TRACE
    passes = [g for g in data['groups'] if g['kind'] == 'pass']
    assert [p['idx'] for p in passes] == [0, 1]
    widths = [p['width'] for p in passes]
    assert all(len(w) == 4 * CH for w in widths)
    n = sum(map(sum, widths))
    wire = sum(c * (i % 4 + 1) * 1024 for w in widths for i, c in enumerate(w))
    # Cached projection of E032 passes.csv (local archive, ignored by git).
    useful = 69640472576
    assert (n, wire) == (31143678, 70922326016)
    if RAW32.is_file():
        assert hashlib.sha256(RAW32.read_bytes()).hexdigest() == RAW_HASH
        with RAW32.open() as stream:
            totals = [tuple(int(r[k]) for k in ('pages', 'wire_bytes', 'useful_bytes', 'queries'))
                      for r in csv.DictReader(stream) if r['rep'] == 'both']
        assert totals == [(n, wire, useful, 2048)] * 4
    cold_ps = sum(g['maxima']['bank_4_16'] for g in passes) * (TR + tx(PAGE, 16))
    bounds = {}
    for mode in ['split', 'burst']:
        min_ps = sum(response_bound(w, mode == 'split') for w in widths)
        bounds[mode] = dict(response_ps=min_ps, wire_GBps=gbps(wire, min_ps),
                            useful_GBps=gbps(useful, min_ps))
    return dict(trace_sha256=TRACE, passes_csv_sha256=RAW_HASH, pages=n, wire_B=wire,
                useful_B=useful, cold_core_B=n*PAGE, mean_range_B=wire/n,
                wire_over_cold_core=wire/(n*PAGE), cold_bank_min_ms=cold_ps/1e9,
                cold_wire_max_GBps=gbps(wire, cold_ps), cold_qps_max=2048e12/cold_ps,
                link_only_bounds=bounds, core_GBps_for_wire_3TBps=TARGET*n*PAGE/wire,
                senses_for_wire_3TBps=ceildiv(TARGET*n*TR, wire*1000),
                wire_GBps_for_useful_3TBps=TARGET*wire/useful,
                wire_GBps_at_34k=wire*34000/2048e9, cold_core_GBps_at_34k=n*PAGE*34000/2048e9,
                cold_senses_at_34k=ceildiv(n*34000*TR, 2048*10**12))


def prior_window():
    rows = {}
    for f in ('summary', 'sensitivity'):
        for key, r in json.loads((E36 / f'pressure/{f}.json').read_text()).items():
            if r['requests'] != 20000:
                continue
            # E036 counts returned range bytes here, not E032 vector lane bytes.
            assert r['useful_bytes'] == r['beats']*64 == 45975552
            assert r['core_bytes'] == r['senses']*PAGE == 81920000 and r['drained']
            rows[key] = dict(wire_GBps=gbps(r['beats']*64, r['elapsed_ps']),
                             elapsed_ms=r['elapsed_ps']/1e9, peak_senses=r['peak_sensing'])
    assert len(rows) == 5
    return rows


def main():
    h = TR + tx(PAGE, 16)
    # 163 ps for a 16-byte control request, 100 ps fixed response, payload serialized.
    min_burst_ps = TR + tx(PAGE, 64) + 163 + 100 + tx(PAGE)
    out = dict(
        link=dict(raw_GBps=CH*32*8, table_GBps=CH*192, module_GBps=CH*LINK,
                  split_GBps=gbps(CH*64, tx(64)), burst_GBps=gbps(CH*PAGE, tx(PAGE)),
                  aou_min_response_flits={pages: ceildiv(pages*64*14, 48) for pages in (1, 3)}),
        senses_per_channel_at_20us={b: per_ch(b, TR) for b in (3000, 3008, 3072, 4096)},
        e036_cold=dict(bank_hold_ps=h, sense_GBps=gbps(CH*64*PAGE, TR),
                       bank_GBps=gbps(CH*64*PAGE, h), core_GBps=CH*16,
                       qd64_hold_GBps=gbps(64*PAGE, h),
                       grouped_split_mocs16384_sense_GBps=gbps(CH*(16384//64)*PAGE, TR),
                       capacity_GiB_by_banks_per_channel={b: CH*b*256*512*PAGE//2**30
                                                         for b in (16, 64, 1024, 1250)}),
        hypothetical_4x64=dict(services_per_channel=per_ch(TARGET, TR+tx(PAGE, 64)),
                               balanced_4_routes=4*ceildiv(per_ch(TARGET, TR+tx(PAGE, 64)), 4),
                               tr_max_ns_64_services=CH*64*PAGE/TARGET-tx(PAGE, 64)/1000,
                               burst_QD_min=ceildiv(TARGET*min_burst_ps, PAGE*1000),
                               burst_commands_per_channel_min=per_ch(TARGET, min_burst_ps)),
        hypothetical_2x128=dict(services_per_channel_at_tr_us={
            t: per_ch(TARGET, t*10**6+tx(PAGE, 128)) for t in (2, 3, 4, 5, 15, 20)}),
        e032=trace_counts(), e036_window=prior_window())
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
