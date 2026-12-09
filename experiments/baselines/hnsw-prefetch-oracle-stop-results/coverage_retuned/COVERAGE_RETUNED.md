# Coverage of newly retuned free PQ

Same small diagnostic: first64 confirmation queries,16k nominal QPS,seed20261119,one warmup and one measured cycle. Code retained; selected free-PQ parameters are frozen on validation. Logical targets are before physical window admission. Cold excludes host/inflight at waveentry before prefetch; this is not a physical-hit rate.

|Layout|Top frontier|Prequeue|Postqueue|Window|Ready gate|Next1 cold page coverage|Next1 cold whole|Next2-only cold pages|Next1+2 cold page coverage|Next1+2 cold whole|
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
|gorder|8|1|0|128|False|74.12%|76.44%|12.86%|41.73%|7.13%|
|porder|4|1|0|128|False|73.40%|76.01%|12.26%|41.18%|7.04%|

Cold proposal first strictly future owner-use distance; per-wave unique logical proposal appearances, not physical reads.

|Layout|next1|next2|3–8|>8|never|
|---|---:|---:|---:|---:|---:|
|gorder|48.30%|8.03%|8.32%|8.05%|27.31%|
|porder|53.66%|8.81%|8.81%|7.77%|20.95%|

The earlier ~61% two-wave cold-target omission applied to the original cost-tuned PQ spec. It must not be generalized to these retuned larger-frontier specs. Cross-configuration cache/ready-gate feedback changes the cold denominator. Event-result parity against the original adapter passes.