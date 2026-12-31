"""Check paired traces at every batch size and export timing + correctness evidence."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path('build/cube_scale/stages')


def summarize():
    rows = []
    for n, maxbatch in [(1,128), (10,128), (30,32)]:
        count = 0
        for b in (1,2,4,8,16,32,64,128):
            if b > maxbatch:
                break
            totals = []
            for mode in ('fixed','feedback'):
                with np.load(ROOT/f'{n}m.{mode}.b{b}.npz') as f:
                    bounds = f['wave_offsets']
                    times = f['gpu_ms']
                    ws = bounds[:, :, 1] - bounds[:, :, 0]
                    assert bounds[0,0,0] == 0 and bounds[-1,-1,1] == len(f['pages'])
                    np.testing.assert_array_equal(bounds.reshape(-1,2)[1:,0], bounds.reshape(-1,2)[:-1,1])
                    assert np.all(ws >= 0) and np.all(times >= 0)
                    assert np.all(times.sum(axis=1) > 0)
                    assert times.shape == (1024//b, ws.shape[1]+1)
                    assert f['peak_gib'] <= 7 and f['exact_order_rows'] == f['exact_set_rows'] == 1024
                    assert f['recall'] == {1:.9587890625,10:.96923828125,30:.965625}[n]
                    assert int(f['foreign_samples']) > 0
                    assert int(f['max_slot_page_buffer_bytes']) == 4096*int(ws.max())
                    assert float(np.abs(f['accounting_error_ms']).max()) < .5
                    totals.append(ws.sum(axis=1))
                    cold = np.sum(ws[:,f['kinds']==0])/1024
                    raw = np.sum(ws[:,f['kinds']==1])/1024
                    rows.append(dict(n=n,b=b,mode=mode,batches=1024//b,
                        mean_gpu_sw_ms=times.sum(axis=1).mean(),median_gpu_sw_ms=np.median(times.sum(axis=1)),
                        gpu_sw_by_stage_ms=','.join(f'{x:.6f}' for x in times.mean(axis=0)),
                        pages_per_wave=','.join(f'{x:.3f}' for x in ws.mean(axis=0)),
                        cold_pages_per_query=cold,raw_pages_per_query=raw,recall=float(f['recall']),
                        exact_top10_order_matches=int(f['exact_order_rows']),peak_gib=float(f['peak_gib']),
                        max_accounting_error_ms=float(np.abs(f['accounting_error_ms']).max()),
                        max_slot_page_buffer_bytes=int(f['max_slot_page_buffer_bytes']),
                        stage_buffer_bytes=int(f['stage_buffer_bytes']),slot_metadata_bytes=int(f['slot_metadata_bytes']),
                        gpu_monitor_polls=int(f['foreign_samples']),top256_sha256=str(f['ids_sha256'])))
                    count += 1
            np.testing.assert_array_equal(*totals)
        assert count == (12 if n == 30 else 16)
    with (ROOT/'summary.csv').open('w', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    summarize()
