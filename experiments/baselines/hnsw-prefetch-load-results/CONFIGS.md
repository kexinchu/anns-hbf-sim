# Frozen validation selections

|Layout|GPU mode|Nominal QPS|Family|Prequeue|Top|Post queue|Ready queue|Window|Pin fraction|Validation p99 us|
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
|gorder|persistent_serial_lane1|1000|ordinary|-|1|8|-|128|0.75|829.894|
|gorder|persistent_serial_lane1|1000|candidate|0|2|4|4|128|0.0|966.993|
|gorder|persistent_serial_lane1|3000|ordinary|-|1|1|-|128|0.75|4319.86|
|gorder|persistent_serial_lane1|3000|candidate|1|1|1|1|32|0.0|8723.273|
|gorder|persistent_serial_lane1|4500|ordinary|-|1|8|-|128|0.75|28707.405|
|gorder|persistent_serial_lane1|4500|candidate|1|1|1|1|32|0.0|64854.002|
|gorder|dispatch_microbatch_max32|1000|ordinary|-|1|1|-|32|0.0|1316.009|
|gorder|dispatch_microbatch_max32|1000|candidate|4|2|1|1|128|0.0|1491.932|
|gorder|dispatch_microbatch_max32|16000|ordinary|-|1|1|-|32|0.0|1549.143|
|gorder|dispatch_microbatch_max32|16000|candidate|1|1|1|1|32|0.0|2194.898|
|gorder|dispatch_microbatch_max32|24000|ordinary|-|1|1|-|32|0.0|2038.289|
|gorder|dispatch_microbatch_max32|24000|candidate|1|1|1|1|32|0.0|8222.93|
|porder|persistent_serial_lane1|1000|ordinary|-|1|4|-|128|0.5|833.527|
|porder|persistent_serial_lane1|1000|candidate|0|2|4|4|128|0.0|968.997|
|porder|persistent_serial_lane1|3000|ordinary|-|1|4|-|32|0.0|4319.108|
|porder|persistent_serial_lane1|3000|candidate|1|1|1|1|32|0.0|8724.298|
|porder|persistent_serial_lane1|4500|ordinary|-|1|4|-|32|0.0|28720.136|
|porder|persistent_serial_lane1|4500|candidate|1|1|1|1|32|0.0|64080.434|
|porder|dispatch_microbatch_max32|1000|ordinary|-|1|1|-|32|0.5|1322.359|
|porder|dispatch_microbatch_max32|1000|candidate|0|2|1|1|128|0.0|1489.427|
|porder|dispatch_microbatch_max32|16000|ordinary|-|1|1|-|32|0.0|1554.088|
|porder|dispatch_microbatch_max32|16000|candidate|1|1|1|1|32|0.0|2155.51|
|porder|dispatch_microbatch_max32|24000|ordinary|-|1|1|-|128|0.0|2001.218|
|porder|dispatch_microbatch_max32|24000|candidate|1|1|1|1|32|0.0|8148.249|