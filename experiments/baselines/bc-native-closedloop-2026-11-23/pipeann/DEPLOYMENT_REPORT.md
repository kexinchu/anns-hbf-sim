# PipeANN cloudsys01 deployment verification

User explicitly authorized this public SIFT index/runtime transfer and isolated CPU/NVMe comparison before deployment resumed. Both bundle SHA256 hashes and all 111 index-manifest entries / 13 runtime-manifest files verified; ldd resolves every library. Relative variant links preserve one shared raw graph (1,144,207,557 regular index bytes).

These are deployment correctness/resource probes, not tuning or final performance results. Each uses the pristine traversal timing executable, 8 workers and scratch threads, CPU32–39, native pipe mode2, PQ32, L100, width8, memL10, matched512-query cachetrain warmup and32 profile queries.

| Probe | Peak RSS KiB | Recall@10 | FP64 maximum distance error | 256/512 MiB eligible |
|---|---:|---:|---:|---|
| pipe-deploy-pq-nav1-affinity | 150924 | 0.996875 | 0 | yes / yes |
| pipe-deploy-pq-nav10-affinity | 194616 | 0.996875 | 0 | yes / yes |
| pipe-deploy-pq-nav10-off | 194696 | 0.996875 | 0 | yes / yes |

The 10% navigation graph query path now executes successfully. All 960 returned distances were independently recomputed using FP64 differences against the exact shared base/query vectors on02; every distance matches exactly.

Live /proc inspection confirms O_DIRECT on the actual NVMe graph FD. Affinity cases expose eight user workers with mask32–39 and eight iou-sqp tasks each bound to one CPU in32–39. Off control exposes eight user workers, no SQ polling tasks, and native setup flags0. Native setup rc is0 in both modes. This confines user/polling work to the same eight physical-core budget; it does not by itself measure all kernel CPU costs.

Current kernel fdinfo does not report SQ/CQ capacities. Source requests MAX_EVENTS=256 per native ring; dynamic CQ occupancy was not measured. The observer retained the last fd snapshot, sometimes after SQ thread teardown (SqThread=-1); use stderr setup logs and the retained live per-thread affinity map for polling evidence.

Runtime: `/home/kec23008/bc-native-closedloop-20261123/runtimes/pipeann/run_case.py`

Index variants: `/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/variants/{pq,rabitq,rabitq4,rabitq8}-nav{1,10}/index`

Run adapter example (new output directory required):
```sh
python3 /home/kec23008/bc-native-closedloop-20261123/runtimes/pipeann/run_case.py --output /home/kec23008/bc-native-closedloop-20261123/runs/UNIQUE_CASE --index /mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/variants/pq-nav1/index --split tune --kind timing --threads 8 --cpus 32-39 --mode 2 --nbr-type pq --width 8 --L 100 --mem-L 10 --budget-mib 256 --sqpoll affinity
```
The adapter sets OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, OMP_NUM_THREADS=8, PIPEANN_SCRATCH_THREADS=8, BC_WARMUP_FILE=cachetrain.fbin, BC_SQPOLL_POLICY and local bundled-library path. It invokes common monitor_native.py and measurement.lock. Mode0 is beam; mode2 is adaptive pipe; mem-L0 disables navigation; --sqpoll off is an explicit control. --kind instrumented enables counters; detailed --trace-limit runs are separate diagnostics.

No tune/test run has been started by this branch. Root coordinates formal configuration selection and interleaved cross-baseline measurements. RaBitQ variants still require01 footprint probes; historical dyn-beam adapter and native persistent read-cache composition remain explicit gaps.
