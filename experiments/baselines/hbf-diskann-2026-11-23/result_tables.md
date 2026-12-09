| B | C1 full 4096 (ms) | C4 full 4096 (ms) | C4 gain | all-cold BW per B (ms) | cached BW per B (ms) | cold waves per B |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 5761.72 | 5641.19 | 1.021x | 0.0677 | 0.0388 | 832.1 |
| 128 | 4362.01 | 4053.98 | 1.076x | 0.1353 | 0.0775 | 864.3 |
| 256 | 3989.30 | 3573.66 | 1.116x | 0.2706 | 0.1550 | 907.2 |
| 512 | 3905.07 | 3610.78 | 1.082x | 0.5410 | 0.3099 | 967.5 |
| 1024 | 3487.24 | 3004.78 | 1.161x | 1.0811 | 0.6198 | 1044.8 |
| 2048 | 3279.11 | 3075.00 | 1.066x | 2.1614 | 1.2379 | 1128.0 |
| 4096 | 3176.82 | 3009.53 | 1.056x | 4.3194 | 2.4742 | 1200.0 |

Profiled timing includes profiler overhead; two measured repetitions after one warmup.
| C | B | Wall ms | GPU kernel union ms | Copy union ms | Device union ms | Outside device ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 127.602 | 66.366 | 0.019 | 66.384 | 61.218 |
| 1 | 4096 | 3075.180 | 1467.632 | 0.465 | 1468.097 | 1607.083 |
| 4 | 64 | 120.972 | 103.402 | 0.035 | 103.416 | 17.556 |
| 4 | 4096 | 3558.490 | 1434.111 | 0.488 | 1434.244 | 2124.246 |

Native COPY_DATA control; exact IDs equal to default.
| B | Staging queue4096 ms | Zero-copy queue4096 ms |
|---:|---:|---:|
| 64 | 6467.915 | 5641.195 |
| 128 | 5922.745 | 4053.980 |
| 256 | 4510.895 | 3573.665 |
| 512 | 3925.165 | 3610.785 |
| 1024 | 3661.315 | 3004.780 |
| 2048 | 4259.645 | 3075.000 |
| 4096 | 4191.900 | 3009.535 |

Device staging profiles (representative first B queries, two profiled repetitions).
| B | Wall ms | Device-local graph kernels union ms | copy_page union ms | CUDA copies union ms |
|---:|---:|---:|---:|---:|
| 64 | 208.012 | 140.203 | 51.692 | 5.421 |
| 4096 | 3836.315 | 1226.000 | 357.493 | 41.591 |
