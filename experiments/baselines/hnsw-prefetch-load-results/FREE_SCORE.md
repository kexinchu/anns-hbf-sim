# Free-score conditional diagnostic

Prep and score execution time are zero; code footprint, HBF resources, causal predictions and readiness feedback remain. These are not deployable timings. Same frozen specs and paired arrivals as main tests.

|Layout|Nominal QPS|Completed QPS|Mean us|p95 us|p99 us|Sense/query|Unused/query|Bank busy %|Foreign spec bank block us/query|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|gorder|16000|15924.81|1258.71|1432.80|1537.83|1075.60|250.00|18.20|0.951|
|gorder|24000|23690.68|1809.92|2650.43|3040.08|1168.73|322.67|29.42|3.779|
|porder|16000|15920.97|1256.38|1427.63|1535.68|1080.08|252.53|18.27|0.996|
|porder|24000|23708.16|1759.82|2580.96|2979.67|1168.77|322.73|29.42|3.789|