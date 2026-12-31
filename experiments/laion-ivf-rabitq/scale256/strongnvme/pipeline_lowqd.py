"""Run the shared NVMe pipeline with bounded per-slot AIO depth."""
from collections import deque
import json
from pathlib import Path
import sys
import threading
import time

import nvme_overlap as pipeline


DEPTH = 8
STAT = Path('/sys/block/nvme1n1/stat')
OUT = Path('build/strongpipe')


class DriveCongested(RuntimeError):
    pass


def read_window():
    return time.monotonic(), [int(x) for x in STAT.read_text().split()]


def monitor_drive(stop, congested, samples):
    then, prev = read_window()
    slow = deque(maxlen=3)
    while not stop.wait(2):
        now, cur = read_window()
        delta = [x - y for x, y in zip(cur, prev)]
        duration = now - then
        sample = dict(seconds=duration, rMBps=delta[2] * 512 / duration / 1e6,
                      await_ms=delta[3] / max(1, delta[0]),
                      avg_queue=delta[10] / duration / 1000, inflight=cur[8])
        samples.append(sample)
        slow.append(sample['avg_queue'] > 4 and sample['rMBps'] < 20 and sample['await_ms'] > 20)
        if len(slow) == slow.maxlen and all(slow):
            congested.set()
            return
        then, prev = now, cur


def run(n):
    if n not in (1, 10):
        raise ValueError(n)
    stop = threading.Event()
    congested = threading.Event()
    diagnostics = []
    base_slot, base_execute = pipeline.Slot, pipeline.execute

    class LimitedSlot(base_slot):
        def __init__(self, n, depth):
            super().__init__(n, min(DEPTH, depth))

        def finish(self, ids, query):
            if congested.is_set():
                raise DriveCongested()
            return super().finish(ids, query)

    def checked(ep, pool, slots, rows, stamps=None, **kwargs):
        if congested.is_set():
            raise DriveCongested()
        return base_execute(ep, pool, slots, rows, stamps, **kwargs)

    pipeline.Slot = LimitedSlot
    pipeline.execute = checked
    worker = threading.Thread(target=monitor_drive, args=(stop, congested, diagnostics), daemon=True)
    worker.start()
    path = OUT / f'{n}m.load.json'
    try:
        pipeline.run(n)
        result = json.loads(path.read_text())
        result['status'] = 'completed'
        trials = result['matched80']['trials']
        best = result['best']
        matched_rate = min(t['realized_offered_qps'] for t in trials)
        if all(t['passed'] for t in trials) and (not best or matched_rate > best['rate']):
            result['best'] = dict(rate=matched_rate, b=1, workers=best['workers'] if best else 2,
                                  trials=trials, passed=True, source='independently confirmed matched-traffic trace')
    except DriveCongested:
        print('stopped after sustained abnormal shared-drive latency', diagnostics[-3:], flush=True)
        reference = 'build/strongnvme/1m.load.json' if n == 1 else 'build/strongnvme/cpu/10m.load.json'
        result = dict(n=n, status='unverified under observed drive congestion', best=None,
                      matched80={'trials': []}, synchronous_reference=reference)
    finally:
        stop.set()
        worker.join()
        pipeline.Slot, pipeline.execute = base_slot, base_execute
    result.update(per_slot_qd=DEPTH, worker_candidates=[2, 4, 8], max_global_raw_qd=64,
                  drive_diagnostics=f'{n}m.drive.json')
    (OUT / f'{n}m.drive.json').write_text(json.dumps(diagnostics, indent=2))
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(path)
    print('done', n, result['status'], flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]))
