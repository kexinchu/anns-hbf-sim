# Read-only NVMe investigation — 2026-11-18

Status note: this document preserves the initial 22:29-UTC unprivileged investigation. Later user-started privileged collection and the completed low-load reproduction are audited in [DIAGNOSIS_MEASUREMENT_REVIEW.md](DIAGNOSIS_MEASUREMENT_REVIEW.md). That later same-workload evidence observes nvme1 block issue→completion rising from about 0.69 ms to 29.00 ms, with unchanged exposed SMART thermal/error counters; the device-private cause still is not identified. Permissions and pending-evidence statements below apply to this initial checkpoint.

**Current finding: the original slowdown is corroborated by the storage path, but its device-private cause remains unknown.** The available historical logs do not identify a reset, PCIe error, thermal event, or coincident maintenance job. The original experiment did not record NVMe temperatures or process I/O, so today's idle snapshot cannot retrospectively establish their values during the slowdown.

This independent investigation ran only CPU analysis and read-only proc/sysfs/log queries on `kexin-server`. It did not launch GPU work, a storage workload, or change power/thermal/kernel/device settings. Original stage and iostat evidence remains in `native-anns-timeline-20261118`; new evidence is in `native-anns-io-diagnosis-20261118/device_evidence`.

## Historical evidence

The machine is configured for UTC and reports its clock synchronized. The first severe 35-QPS window began at 21:54:01.058550 UTC; it degraded during its second ten-second interval, with prolonged slow completion during approximately 21:54:21–21:56:01 and recovery thereafter. The following 20-QPS case also degraded.

- `journalctl -k` for 21:45–22:10 returns no kernel entries. The saved `kern.log` likewise has no entries during that interval. No recorded NVMe reset, timeout, AER event, or thermal message explains the slowdown. Absence of a kernel message does not exclude a controller-internal stall.
- The system journal records sysstat collection at 21:50:07 and 22:00:28 and a short cron sysstat invocation at 21:55:01. The cron event occurs after the first degradation begins. Firmware **metadata refresh** completes at 21:46:12 and 22:02:28, outside the main slow interval. These entries do not establish an interfering workload.
- `fstrim.service` last ran on November 16, 01:39–01:40 UTC. Its weekly schedule does not coincide with this experiment. e2scrub, apt, logrotate and backup timers show no scheduled activation coincident with the slow interval in the collected journal/timer evidence. A manual or unlogged competing process is not excluded.
- Existing historical sysstat has only a coarse 21:50:07–22:00:28 interval: 49.42% system CPU iowait, 2.13% user, 2.86% system; nvme1 average 405,831.40 KiB/s reads, 56.23 KiB/s writes, zero discard throughput. This corroborates substantial I/O waiting, but cannot assign individual seconds, processes, or a device-internal cause. It does not show a sustained write/discard workload comparable in bytes to the reads.

Historical per-process I/O and NVMe temperature time series were not present in the original artifact set. Current process snapshots do not reconstruct exited processes. Under the current user's permissions, only 15 of approximately 290 sampled processes exposed `/proc/PID/io`; the collector records denied reads explicitly. Therefore “no other process was issuing I/O” is not established by this investigation.

## Device and power snapshot

The inventory was taken around 22:29 UTC, after the original experiment.

| Attribute | Read-only observation | Interpretation limit |
|---|---|---|
| Device | ZHITAI Ti600 1TB; firmware `ZTA23001`; state `live` | Model/firmware identification, not a diagnosis |
| PCIe | current and maximum 16.0 GT/s, width 4 | No link downgrade in this snapshot; no historical link samples |
| AER | correctable, nonfatal and fatal totals all zero | No exposed accumulated AER errors; does not rule out firmware stalls |
| Runtime PM | `control=on`, `runtime_status=active`, `runtime_suspended_time=0`, `runtime_enabled=forbidden` | Linux PCI runtime suspend is not supported as the observed explanation; NVMe autonomous power states are a different mechanism |
| ASPM module policy | `[default]` | Per-link capabilities/control are inaccessible to this user |
| NVMe power module parameters | `default_ps_max_latency_us=100000`, `force_apst=N` | These defaults do not reveal the actual current APST feature table/state or prove APST caused anything |
| Temperature | Composite 39.85°C; Sensor 1 39.85°C; Sensor 2 33.85°C; alarm 0 | Post-run values only; cannot exclude earlier thermal throttling |
| Temperature limits | Composite `temp1_max=89.85°C`, `temp1_crit=94.85°C` | Exposed device thresholds; not a measured throttling onset |

The sensors' `temp2_max`/`temp3_max` values are 65,261.85°C and minima are −273.15°C. These are unusable as physical temperature limits; they must not be plotted or interpreted as actual temperatures. The valid `_input` readings and Composite thresholds are kept separately.

`thermald` is running, but no relevant historical thermal event appears in the queried window. Its presence neither proves nor rules out throttling. A thermal mechanism would also not be intrinsically unique to SSDs; nothing here supports such a claim about HBF.

## Lightweight collector and observer overhead

`device_telemetry.py` is available locally and remotely. Default behavior:

- one-second diskstats, process CPU/I/O counters, memory/pressure, controller state, link speed/width, runtime-power and AER counters;
- **five-second** nvme1 Composite/Sensor 1/Sensor 2 temperature and alarm reads;
- wall-clock/monotonic anchors per sample, separate disk-read timestamp, start/end timestamps for each sysfs read, process start times to disambiguate PID reuse, and completion footer;
- permission failures retained, unsampled temperatures absent rather than carried forward;
- exclusive output creation, bounded duration, graceful SIGTERM/SIGINT shutdown; no workload generation or system modification.

Example for the main experiment coordinator:

```sh
python3 /home/kexin/native-anns-io-diagnosis-20261118/device_telemetry.py \
  --output /home/kexin/native-anns-io-diagnosis-20261118/CASE.device.jsonl \
  --seconds 900 --interval 1 --temperature-interval 5
```

The initial broad sensor collector was rejected as too intrusive: samples took 130–854 ms. The narrowed one-second temperature prototype still observed `temp3_input` reads taking **771–799 ms** on two samples. These are real observer latencies, not measurements of ANNS pread service or proof of the original cause. Reading hwmon can trigger controller admin requests; the collector is read-only but is **not zero perturbation**.

The final seven-second smoke used five-second temperatures. Non-temperature samples took 10.3–19.6 ms; its two temperature samples took 44.0 and 47.9 ms. This short validation does not guarantee those upper bounds under load. Use the saved per-read intervals to detect later stalls; if examining power states, account for the fact that periodic sensor reads may themselves affect them. A matched no-temperature run may be needed before assigning a power-management cause.

Final collector SHA-256: `c8fa9115ebb34bad83c01bde8be54e5822efbcedee9861e7b18506720d9b7e0f`.

## Remaining evidence gates

1. Reproduce a slow interval under a workload the coordinator explicitly chooses, while retaining raw extent/API timestamps, process/disk counters, and the reduced temperature stream. No reproduction has been performed by this reviewer.
2. Obtain authorized read-only SMART/health/error logs and actual power-feature information if available. `nvme`/`smartctl` are absent; noninteractive sudo requires a password; PCIe capability reads are denied. The collector does not bypass these restrictions.
3. If block submission/completion tracing is permitted, separate userspace queueing, kernel/device outstanding time, completion pacing and CPU wakeup delays. Current `perf_event_paranoid=4` and `unprivileged_bpf_disabled=2` restrict unprivileged tracing. Avoid treating pread duration as NAND-only service.
4. Require temporal agreement or a matched discriminating experiment before naming thermal, autonomous-power, firmware GC, external-I/O interference or another mechanism. If private firmware information remains unavailable, keep the final cause unknown rather than relabeling correlation as diagnosis.

## Preserved artifacts

`collect_device_evidence.py` records command outputs/errors and sysfs attributes in `device_evidence/inventory.json`; raw copies of kern.log, syslog, proc mounts/diskstats and crontab are preserved alongside it. `journal_window_nonssh.txt` is a convenience filter, not the sole raw log. `sar_historical.txt` preserves the coarse historical counters. All three smoke JSONL files remain, including the rejected high-overhead attempts, so the monitoring limitation is auditable.

The collector is ready for coordinator use. A final causal measurement review remains pending the new experiment's completed artifacts.
