#!/usr/bin/env python3
"""Small synthetic accounting checks, explicitly not ANNS measurements."""
import csv,hashlib,json,struct,tempfile
from pathlib import Path
from analyze_page_profile import analyze

def write_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with tempfile.TemporaryDirectory(prefix='bc-profile-accounting-') as tmp:
    root=Path(tmp);case=root/'case';case.mkdir()
    offsets=root/'page_offsets.bin';offsets.write_bytes(struct.pack('<IIQQ',0x31504342,2,4096,16384))
    (case/'case.json').write_text(json.dumps({'L':100,'method':'synthetic','page_cache_pages':1,'page_cache_artifact':'unused.json'}))
    (case/'native_L100.json').write_text(json.dumps({'queries':2}))
    (case/'summary.json').write_text(json.dumps({'page_cache_artifact':{'page_offsets_sha256':hashlib.sha256(offsets.read_bytes()).hexdigest()}}))
    stats=[dict(query_local_id=0,wrapper_us=250,total_us=240,n_4k=4,nonempty_io_batches=2,n_cache_hits=4,physical_pages=2,completed_pages=2,page_cache_hits=2,physical_io_batches=1),
           dict(query_local_id=1,wrapper_us=50,total_us=45,n_4k=0,nonempty_io_batches=0,n_cache_hits=3,physical_pages=0,completed_pages=0,page_cache_hits=0,physical_io_batches=0)]
    write_csv(case/'native_L100.csv',stats)
    events=[]
    for offset in [4096,8192,12288]:
        events.append(dict(query_local_id=0,io_wave=0,read_offset=offset,read_bytes=4096,submit_begin_ns=100000,submit_end_ns=110000,compute_end_ns=130000,wait_end_ns=170000))
    events.append(dict(query_local_id=0,io_wave=1,read_offset=4096,read_bytes=4096,submit_begin_ns=200000,submit_end_ns=205000,compute_end_ns=208000,wait_end_ns=209000))
    write_csv(case/'timeline_L100.csv',events)
    result=analyze(case,root/'out',offsets)
    assert result['wait_interval_us_mean']==20.5 # (40+1+0)/2; not (3*40+1)/2.
    assert result['actual_submitted_bytes_mean']==4096
    assert result['logical_bytes_mean']==8192
    assert result['physical_nonempty_waves_mean']==0.5
    assert result['potential_overlap_compute_interval_us_mean']==10
    assert result['all_hit_wait_call_overhead_us_mean']==0.5
    assert result['outside_traced_wave_spans_us_mean']==110.5
    assert result['query_begin_timestamp_available'] is False
    stats[0]['completed_pages']=1;write_csv(case/'native_L100.csv',stats)
    try:analyze(case,root/'invalid',offsets)
    except AssertionError:pass
    else:raise AssertionError('Did not reject counter/completion mismatch')
print(json.dumps({'passed':True,'checks':['Per-page repeated timestamps count once per wave','wait=end-compute, not end-submit','All-hit call overhead separated from miss waits','No-event query preserved','Wrong completion counters rejected'],'scope':'Synthetic offline accounting checks only; no NVMe execution or performance claim.'},indent=2))
