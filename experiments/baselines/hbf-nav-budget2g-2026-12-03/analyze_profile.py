"""Remote-only Nsight analysis. CPU ranges and GPU spans are not additive."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import socket
import sqlite3

assert socket.gethostname().split('.')[0] in {'cloudsys01', 'cloudsys02'}


def union_ns(intervals):
    merged = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(b-a for a, b in merged)


p = argparse.ArgumentParser()
p.add_argument('directory', type=Path)
a = p.parse_args()
db = a.directory / 'timeline.sqlite'
c = sqlite3.connect(db)
c.row_factory = sqlite3.Row
tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
strings = {r['id']: r['value'] for r in c.execute('select * from StringIds')}
ranges = []
for row in c.execute('select * from NVTX_EVENTS where end is not null'):
    r = dict(row)
    r['label'] = r['text'] or strings.get(r['textId'], '')
    ranges.append(r)
captures = [r for r in ranges if r['label'] == 'capture_region']
assert len(captures) == 1
cap = captures[0]
ranges = [r for r in ranges if cap['start'] <= r['start'] < r['end'] <= cap['end']]
service_end = max(r['end'] for r in ranges if r['label'] == 'output_D2H')
service_start = cap['start']
known = {'navigation_mixed','navigation_official_ivf','candidate_D2H','cache_lookup','CPU_gather','H2D','refine_distance','exact_topk','output_D2H'}
phases = [r for r in ranges if r['label'] in known and r['end'] <= service_end]
host = defaultdict(list)
for r in phases:
    host[r['label']].append((r['start'], r['end']))
apis = defaultdict(list)
for table in ['CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER']:
    if table in tables:
        for r in c.execute('select * from ' + table):
            apis[r['correlationId']].append(dict(r))


def phase_for(correlation):
    matches = []
    for api in apis.get(correlation, []):
        matches.extend(r for r in phases if r['globalTid'] == api.get('globalTid') and r['start'] <= api['start'] <= r['end'])
    return min(matches, key=lambda r: r['end']-r['start'])['label'] if matches else 'unattributed'


kernel_by_phase = defaultdict(list)
kernel_by_name = defaultdict(list)
kernel_intervals = []
copy_intervals = []
copy_by_phase = defaultdict(list)
copy_bytes = defaultdict(int)
for row in c.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL'):
    r = dict(row)
    if r['end'] <= service_start or r['start'] >= service_end:
        continue
    interval = (max(service_start,r['start']), min(service_end,r['end']))
    kernel_intervals.append(interval)
    kernel_by_phase[phase_for(r['correlationId'])].append(interval)
    kernel_by_name[strings[r['shortName']]].append(interval)
for row in c.execute('select * from CUPTI_ACTIVITY_KIND_MEMCPY'):
    r = dict(row)
    if r['end'] <= service_start or r['start'] >= service_end:
        continue
    interval = (max(service_start,r['start']), min(service_end,r['end']))
    phase = phase_for(r['correlationId'])
    copy_intervals.append(interval)
    copy_by_phase[phase].append(interval)
    copy_bytes[str(r['copyKind'])] += r['bytes']
summary = json.loads((a.directory/'run/summary.json').read_text())
record = summary['records'][0]
configuration = summary.get('config', summary.get('configuration', {}))
refine_chunks = configuration['R'] // configuration.get('chunk', 256)
result = dict(complete=True, scope='One first-heldout B128 batch after calibration-query warmup; profiler diagnostic, not steady-state ranking',
              arm=configuration.get('arm', 'official_ivf_ip48'), queries=summary['queries'],
              measured_service_ms=record['service_wall_ns']/1e6,
              nvtx_approx_service_ms=(service_end-service_start)/1e6,
              host_phase_range_ms={k:union_ns(v)/1e6 for k,v in host.items()},
              gpu_kernel_active_union_ms=union_ns(kernel_intervals)/1e6,
              gpu_copy_active_union_ms=union_ns(copy_intervals)/1e6,
              gpu_kernel_or_copy_union_ms=union_ns(kernel_intervals+copy_intervals)/1e6,
              gpu_kernel_union_by_phase_ms={k:union_ns(v)/1e6 for k,v in kernel_by_phase.items()},
              gpu_copy_union_by_phase_ms={k:union_ns(v)/1e6 for k,v in copy_by_phase.items()},
              gpu_kernel_union_by_name_ms={k:union_ns(v)/1e6 for k,v in kernel_by_name.items()},
              explicit_copy_bytes_by_cuda_kind=dict(copy_bytes), raw_provider_traffic=record['traffic'],
              data_ready_refine_intervals_ms_capture_only=summary['data_ready_refine_event_intervals_ms'][-refine_chunks:],
              data_ready_topk_interval_ms_capture_only=summary['data_ready_topk_event_intervals_ms'][-1:],
              limitations=['Navigation GPU activity contains mapped-memory stalls and is not pure compute',
                           'Host NVTX ranges measure elapsed time including blocking and are not CPU-active time',
                           'GPU and host ranges overlap; never add them to form end-to-end time',
                           'Explicit CUDA copies exclude implicit mapped-memory traffic',
                           'This first-heldout profile has different raw-memory warmness than repeated full-test medians'],
              database_sha256=hashlib.sha256(db.read_bytes()).hexdigest())
if result['arm'] == 'official_ivf_ip48':
    launch = json.loads((a.directory/'launch.json').read_text())
    result['scope'] = launch['scope']
    result['limitations'][0] = 'Official IVF index is device resident; navigation kernels include GPU computation and device-memory access, not mapped-host index reads'
    result['limitations'].append('External GPU0 and archive/model activity may affect this diagnostic; host wall is ineligible for cross-arm ranking')
(a.directory/'phase_analysis.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k not in ['data_ready_refine_intervals_ms_capture_only','gpu_kernel_union_by_name_ms']}))
