"""Independent cache/read-slot budget challenge; no edits to existing drivers.

Only --plan-only may run without importing the remote GPU service. Executing a
screen/confirm workload requires kexin-server and a separate explicit invocation.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import queue
import resource
import shutil
import socket
import time
from types import SimpleNamespace

MIB = 1024 ** 2
NATIVE_CACHE_AND_BUFFER_MIB = 1056
DEPTHS = (32, 64, 128)
ACTIVES = (4, 8)
GAPS = (2, 8, 32)


def config(depth, active, gap=8):
    assert depth in DEPTHS and active in ACTIVES and gap in GAPS
    # The historical C API calls this "workers" and requires workers>=inflight.
    # For backend4 it is a slot-construction cap, NOT an actual thread count.
    return dict(active=active, workers=depth, backend=4, inflight=depth,
                cache_mb=NATIVE_CACHE_AND_BUFFER_MIB-depth, gap=gap, extent=256 if gap == 32 else 64)


def make_cases(args):
    if args.phase == 'screen':
        configs = [config(d, active, gap) for active in ACTIVES for d in DEPTHS for gap in GAPS]
        return [dict(name=f'b4_d{c["inflight"]}_c{c["cache_mb"]}_a{c["active"]}_g{c["gap"]}_e{c["extent"]}_r{rep}',
                     config=c.copy(), start=0, count=64)
                for rep in range(2)
                for c in (configs if rep == 0 else configs[::-1])]
    if args.single_confirm:
        configs = [config(args.inflight, args.active, args.gap)]
        repeats = 1
    else:
        # Original best anchor, same-active/same-gap depth32 control, selected arm.
        # Deduplicate coincident controls while preserving declared order.
        configs = []
        for c in [config(32, 4, 8), config(32, args.active, args.gap),
                  config(args.inflight, args.active, args.gap)]:
            if c not in configs:
                configs.append(c)
        repeats = 2
    return [dict(name=f'b4_d{c["inflight"]}_c{c["cache_mb"]}_a{c["active"]}_g{c["gap"]}_e{c["extent"]}_r{rep}',
                 config=c.copy(), start=2000, count=1024)
            for rep in range(repeats)
            for c in (configs if rep == 0 else configs[::-1])]


def declared_ledger(c):
    depth = c['inflight']
    assert c['backend'] == 4 and c['workers'] == depth
    assert c['cache_mb'] + depth == NATIVE_CACHE_AND_BUFFER_MIB
    return dict(
        native_cache_budget_bytes=c['cache_mb']*MIB,
        read_buffer_bytes=depth*MIB,
        native_cache_plus_read_buffer_cap_bytes=NATIVE_CACHE_AND_BUFFER_MIB*MIB,
        actual_native_ring_threads=2,
        native_api_workers_argument=c['workers'],
        native_api_workers_meaning='Constructor slot cap; not actual CPU threads for backend4.',
        total_read_slots=depth, per_disk_read_slots=depth//2,
        max_queued_jobs_per_disk=4*(depth//2),
        preallocated_host_slots=8, active_queries=c['active'],
        python_io_caller_pool_max_workers=8,
        outside_reallocated_budget=[
            'Identical resident GPU index and GPU scratch.',
            'Identical eight preallocated host staging/output/event slots.',
            'Ring mappings: measured separately; may grow with depth.',
            'Kernel registered-resource metadata/io-wq: unknown, not zero.',
            'Context/queue/caller metadata and allocator overhead: not an exact total-memory equality claim.'
        ],
        scope='Equal configured cache+read-buffer sub-budget; fixed actual native thread count. Not equal total kernel/host memory.')


def thread_snapshot():
    result = {}
    for p in Path('/proc/self/task').iterdir():
        try:
            raw = (p/'stat').read_text()
            end = raw.rfind(')')
            v = raw[end+2:].split()
            hz = os.sysconf('SC_CLK_TCK')
            result[p.name] = dict(name=raw[raw.find('(')+1:end],
                                  user_s=int(v[11])/hz, system_s=int(v[12])/hz)
        except FileNotFoundError:
            pass
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--phase', choices=['screen', 'confirm'], required=True)
    ap.add_argument('--inflight', type=int, choices=DEPTHS, default=64,
                    help='Selected confirm depth; screen always tests all three depths.')
    ap.add_argument('--active', type=int, choices=ACTIVES, default=4,
                    help='Confirm concurrency; screen always tests four and eight.')
    ap.add_argument('--gap', type=int, choices=GAPS, default=8,
                    help='Confirm gap; extent is 64 for gap2/8, 256 for gap32. Screen tests all three.')
    ap.add_argument('--single-confirm', action='store_true',
                    help='Only the selected 1024-query cohort; default includes same-gap/same-active depth32 control and old depth32/active4/gap8 anchor, then reverse order.')
    ap.add_argument('--profile', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--plan-only', action='store_true',
                    help='Print the plan without importing native_service or starting any GPU/I/O workload.')
    args = ap.parse_args()
    if args.single_confirm and args.phase != 'confirm':
        ap.error('--single-confirm only applies to confirm')
    if not args.tag or Path(args.tag).name != args.tag or args.tag in ('.', '..'):
        ap.error('--tag must be a plain directory-name prefix')
    cases = make_cases(args)
    plan = dict(args=vars(args), cases=cases,
                resource_ledger=[dict(name=c['name'], **declared_ledger(c['config'])) for c in cases],
                scope='New ordinary-compatible budget reallocation challenge. Depth32 was an experiment cap, not the NVMe limit. Screen does not establish stable capacity; preserve slow states, verify outputs and run independent confirmation.')
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return
    assert socket.gethostname() == 'kexin-server', 'Workloads execute remotely only'
    # Deliberately delayed: inspecting a plan never initializes CUDA or loads the native library.
    from native_service import Engine, NativeIO, ROOT, write, sha, np
    assert not (ROOT/(args.tag+'_summary.json')).exists(), 'Refuse to overwrite an existing suite'
    assert not (ROOT/(args.tag+'_plan.json')).exists(), 'Refuse to overwrite an existing plan'
    assert all(not (ROOT/(args.tag+'_'+c['name'])).exists() for c in cases)
    driver_hash = sha(__file__)
    a = SimpleNamespace(tag=args.tag+'_init', bits=8, k=20000, active=8,
                        workers=32, backend=4, inflight=32, cache_mb=1024,
                        gap=8, extent=64, start=0, count=8, rate=0,
                        duration=120, seed=20261121, verify=0, trace=False,
                        trace_queries=8, demands=False, profile=args.profile)
    engine = Engine(a)
    # Preserve the new independent driver without changing protected old sources.
    engine.source_hashes[str(Path(__file__).resolve())] = driver_hash
    shutil.copy2(__file__, engine.out/'source'/Path(__file__).name)
    engine.manifest['source_sha256'] = engine.source_hashes.copy()
    write(engine.out/'manifest.json', engine.manifest)
    plan['driver_sha256'] = driver_hash
    plan['init_source_snapshot'] = str(engine.out/'source')
    write(ROOT/(args.tag+'_plan.json'), plan)
    results = []
    try:
        for case in cases:
            # Old context fully drains/unregisters before allocating the new budget.
            engine.io.close()
            for k, v in case['config'].items():
                setattr(a, k, v)
            a.tag = args.tag+'_'+case['name']
            a.start = case['start']; a.count = case['count']
            engine.out = ROOT/a.tag
            engine.out.mkdir(exist_ok=False)
            engine.io = NativeIO(a.workers, a.cache_mb, a.backend, a.inflight)
            rr = engine.io.resources
            assert rr['backend'] == 4 and rr['registered_files'] == 2
            assert rr['registered_buffers'] == a.inflight
            assert rr['registered_buffer_bytes'] == rr['buffer_bytes'] == a.inflight*MIB
            assert len(engine.slots) == 8 and engine.io_pool._max_workers == 8
            assert a.cache_mb*MIB + rr['buffer_bytes'] == NATIVE_CACHE_AND_BUFFER_MIB*MIB

            def reset():
                engine.free = queue.Queue()
                for i in range(a.active):
                    engine.free.put(i)
                engine.rows = []; engine.io_events = []; engine.io_details = []
                engine.demands = []; engine.profile_queries = 0
                engine.completed = 0; engine.ref_checked = 0

            reset()
            engine.run_closed([1793, 111])
            named_rings = [v for v in thread_snapshot().values() if v['name'] in ('ioU0','ioU1')]
            assert len(named_rings) == 2, 'Expected exactly two native ring workers'
            write(engine.out/'warmup.json', dict(rows=engine.rows,
                  scope='Two identical real warmup queries outside the serving window; not a thermal steady-state guarantee.'))
            reset()
            manifest = copy.deepcopy(engine.manifest)
            manifest.update(args=vars(a).copy(), allocation_active_slots=8,
                            driver_sha256=driver_hash,
                            run_phase='screen' if args.phase == 'screen' else 'quality',
                            experiment_kind='cache_read_slot_reallocation',
                            cache_cap_bytes=a.cache_mb*MIB,
                            io_worker_buffer_cap_bytes=a.inflight*MIB,
                            io_resources=rr,
                            reallocation_ledger=declared_ledger(case['config']))
            manifest['reallocation_ledger']['observed_native_ring_threads'] = len(named_rings)
            manifest['reallocation_ledger']['host_slot_bytes'] = manifest['host_slot_bytes']
            manifest['reallocation_ledger']['ring_mapping_page_bytes'] = rr['ring_mapping_page_bytes']
            manifest['reallocation_ledger']['kernel_extra_bytes'] = rr['kernel_extra_bytes']
            manifest['demand_capture'] = dict(enabled=False, max_requests=0, max_payload_bytes=0)
            write(engine.out/'manifest.json', manifest)
            qids = np.arange(a.start, a.start+a.count)
            t0 = thread_snapshot(); u0 = resource.getrusage(resource.RUSAGE_SELF)
            m0 = time.monotonic_ns(); w0 = time.time_ns()
            window = engine.run_closed(qids)
            u1 = resource.getrusage(resource.RUSAGE_SELF); t1 = thread_snapshot()
            window['measurement_anchor'] = dict(monotonic_ns=m0, wall_ns=w0)
            window['process_cpu'] = dict(user_s=u1.ru_utime-u0.ru_utime,
                system_s=u1.ru_stime-u0.ru_stime,
                voluntary_context_switches=u1.ru_nvcsw-u0.ru_nvcsw,
                involuntary_context_switches=u1.ru_nivcsw-u0.ru_nivcsw,
                scope='Whole process over full cohort before serialization; excludes independent kernel/IRQ CPU.')
            window['thread_cpu'] = {tid:dict(name=v['name'],
                user_s=v['user_s']-t0[tid]['user_s'],
                system_s=v['system_s']-t0[tid]['system_s'])
                for tid,v in t1.items() if tid in t0}
            window['thread_cpu_scope'] = 'Linux task user/system tick deltas; native ring workers ioU0/ioU1. Not kernel-wide accounting.'
            assert sha(__file__) == driver_hash
            result = engine.finish(window, close=False)
            results.append(dict(tag=a.tag, config=vars(a).copy(),
                reallocation_ledger=manifest['reallocation_ledger'],
                **{k:v for k,v in result.items() if k not in ('rows','window')}))
            write(ROOT/(args.tag+'_summary.json'), dict(complete=False, results=results,
                  driver_sha256=driver_hash, scope=plan['scope']))
            print('CASE COMPLETE', a.tag, flush=True)
        engine.close()
        write(ROOT/(args.tag+'_summary.json'), dict(complete=True, results=results,
              driver_sha256=driver_hash, scope=plan['scope']))
        print('SUITE COMPLETE', len(results), flush=True)
    except BaseException as ex:
        engine.abort(ex)
        write(ROOT/(args.tag+'_failed.json'), dict(complete=False, error=repr(ex), results=results))
        raise


if __name__ == '__main__':
    main()
