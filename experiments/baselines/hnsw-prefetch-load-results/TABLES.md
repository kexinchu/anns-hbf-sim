# Shared-load results

Completed 128 / 128 frozen runs. Values are means across arrival seeds. Throughput measured in arrival window; all measured arrivals included in tails after drain.

## gorder / dispatch_microbatch_max32

|Nominal QPS|Method|Completed QPS|Mean us|p95 us|p99 us|Pending growth|GPU %|Sense %|Link %|Sense/query|Unused spec/query|States|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|1000|ordinary|994.4|980.9|1227.9|1330.6|0.0|56.4|0.7|0.7|678.1|10.3|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|1000|pq8t|994.1|1081.7|1406.4|1510.9|0.0|61.7|1.0|1.0|944.6|251.5|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|8000|ordinary|7964.2|1241.9|1438.2|1518.3|0.0|100.0|6.0|6.1|712.9|15.9|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|8000|pq8t|7966.2|1549.4|1727.7|1837.0|0.0|100.0|8.3|8.4|986.3|191.4|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|12000|ordinary|11949.5|1245.7|1430.9|1524.6|0.0|100.0|9.5|9.5|745.4|20.1|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|12000|pq8t|11940.7|1597.9|1791.1|1902.2|0.0|100.0|13.3|13.4|1048.8|228.0|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|16000|ordinary|15921.0|1259.7|1446.2|1538.3|0.0|100.0|13.1|13.1|771.6|23.8|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|16000|pq8t|15884.9|1697.4|2101.2|2429.5|4.0|100.0|18.6|18.7|1104.1|267.6|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|20000|ordinary|19897.9|1301.0|1557.3|1771.2|-0.5|100.0|16.7|16.8|792.4|27.4|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|20000|pq8t|18988.7|5213.9|8078.3|8584.8|95.5|100.0|23.1|23.2|1142.1|297.3|overload_evidence,overload_evidence|
|24000|ordinary|23708.4|1690.1|2430.2|2828.4|15.0|100.0|20.4|20.4|808.1|30.4|no_overload_evidence_in_finite_window,finite_window_ambiguous|
|24000|pq8t|19016.6|18236.4|28887.1|30067.4|428.5|100.0|23.1|23.2|1142.4|297.6|overload_evidence,overload_evidence|
|28000|ordinary|24682.3|8288.7|12933.1|13586.0|239.5|100.0|21.4|21.5|811.8|31.1|overload_evidence,overload_evidence|
|28000|pq8t|18995.2|27670.7|43935.9|45605.1|670.0|100.0|23.1|23.2|1142.8|297.9|overload_evidence,overload_evidence|
|32000|ordinary|24774.7|15280.3|24115.5|25093.9|467.0|100.0|21.4|21.5|811.8|31.2|overload_evidence,overload_evidence|
|32000|pq8t|19045.4|34599.4|55056.2|57031.2|846.5|100.0|23.1|23.2|1142.5|297.6|overload_evidence,overload_evidence|

Closed loop capacity (32 active, admission excluded from active latency):

- ordinary: 24785.4 QPS, active p99 1561.3 us
- pq8t: 19047.2 QPS, active p99 1996.5 us

## porder / dispatch_microbatch_max32

|Nominal QPS|Method|Completed QPS|Mean us|p95 us|p99 us|Pending growth|GPU %|Sense %|Link %|Sense/query|Unused spec/query|States|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|1000|ordinary|994.4|981.8|1234.3|1333.1|0.0|56.4|0.7|0.7|676.9|10.7|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|1000|pq8t|994.1|1081.6|1413.2|1512.0|0.0|61.7|1.0|1.0|911.0|208.7|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|8000|ordinary|7966.1|1241.6|1434.4|1517.3|0.0|100.0|6.1|6.1|724.0|16.3|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|8000|pq8t|7964.3|1547.3|1724.9|1827.5|0.0|100.0|8.4|8.4|993.3|193.5|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|12000|ordinary|11952.4|1245.1|1431.4|1519.6|0.0|100.0|9.6|9.6|754.9|20.6|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|12000|pq8t|11949.3|1594.5|1789.4|1911.0|0.0|100.0|13.4|13.4|1053.6|230.5|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|16000|ordinary|15921.1|1258.7|1448.8|1539.5|0.0|100.0|13.2|13.2|779.6|24.4|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|16000|pq8t|15892.5|1694.7|2089.5|2451.7|2.5|100.0|18.7|18.8|1106.4|269.1|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|20000|ordinary|19897.9|1298.5|1550.6|1738.4|-0.5|100.0|16.9|17.0|799.0|28.0|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|20000|pq8t|19012.6|5140.0|7961.7|8495.8|93.0|100.0|23.2|23.2|1142.8|297.8|overload_evidence,overload_evidence|
|24000|ordinary|23685.5|1674.6|2415.7|2793.1|17.0|100.0|20.5|20.6|813.3|30.9|no_overload_evidence_in_finite_window,finite_window_ambiguous|
|24000|pq8t|19010.7|18186.1|28824.5|29974.2|429.0|100.0|23.2|23.3|1145.0|299.8|overload_evidence,overload_evidence|
|28000|ordinary|24735.4|8122.2|12682.0|13318.6|235.5|100.0|21.6|21.7|817.0|31.7|overload_evidence,overload_evidence|
|28000|pq8t|19022.3|27480.6|43647.5|45327.9|668.0|100.0|23.2|23.3|1143.9|298.7|overload_evidence,overload_evidence|
|32000|ordinary|24866.1|15170.0|23925.9|24897.6|461.0|100.0|21.6|21.6|817.0|31.7|overload_evidence,overload_evidence|
|32000|pq8t|19044.0|34425.3|54799.7|56762.1|846.5|100.0|23.2|23.3|1144.8|299.6|overload_evidence,overload_evidence|

Closed loop capacity (32 active, admission excluded from active latency):

- ordinary: 24814.6 QPS, active p99 1555.0 us
- pq8t: 19077.9 QPS, active p99 1989.3 us

## gorder / persistent_serial_lane1

|Nominal QPS|Method|Completed QPS|Mean us|p95 us|p99 us|Pending growth|GPU %|Sense %|Link %|Sense/query|Unused spec/query|States|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|1000|ordinary|995.1|422.9|733.5|1009.6|0.0|26.3|0.9|0.9|815.0|156.5|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|1000|pq8t|995.1|445.1|859.2|1213.7|0.0|29.5|1.0|1.0|933.2|246.3|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|2000|ordinary|1989.2|636.8|1410.9|1821.0|0.0|52.7|1.4|1.5|682.4|13.9|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|2000|pq8t|1990.1|798.6|1983.9|2697.1|0.0|60.6|1.7|1.7|823.4|128.6|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|3000|ordinary|2986.1|1439.9|4492.4|6218.3|0.0|79.0|2.3|2.3|727.0|22.7|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|3000|pq8t|2981.8|3967.6|10996.6|13975.1|5.0|90.9|3.0|3.0|952.3|186.9|no_overload_evidence_in_finite_window,finite_window_ambiguous|
|4000|ordinary|3776.1|26546.8|42307.2|45147.4|107.0|100.0|26.3|26.4|6445.1|5600.9|overload_evidence,overload_evidence|
|4000|pq8t|3200.5|101865.4|162348.8|168632.3|412.0|100.0|4.0|4.0|1166.8|317.9|overload_evidence,overload_evidence|
|4500|ordinary|3775.7|70581.6|112336.2|116864.3|329.5|100.0|26.3|26.4|6509.7|5662.3|overload_evidence,overload_evidence|
|4500|pq8t|3202.4|145965.7|232572.1|240848.2|599.5|100.0|4.0|4.0|1168.2|319.0|overload_evidence,overload_evidence|
|6000|ordinary|3771.9|158652.1|252621.7|261273.6|775.5|100.0|26.2|26.3|6520.7|5672.6|overload_evidence,overload_evidence|
|6000|pq8t|3197.1|234284.7|372956.6|385820.4|978.5|100.0|4.0|4.0|1169.5|320.0|overload_evidence,overload_evidence|

Closed loop capacity (32 active, admission excluded from active latency):

- ordinary: 3835.5 QPS, active p99 9459.6 us
- pq8t: 3252.7 QPS, active p99 12113.3 us

## porder / persistent_serial_lane1

|Nominal QPS|Method|Completed QPS|Mean us|p95 us|p99 us|Pending growth|GPU %|Sense %|Link %|Sense/query|Unused spec/query|States|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|1000|ordinary|995.1|423.8|731.4|1016.7|0.0|26.3|0.8|0.8|723.2|56.5|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|1000|pq8t|995.1|445.8|859.8|1217.4|0.0|29.5|1.0|1.0|951.4|252.6|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|2000|ordinary|1989.2|627.9|1410.9|1807.9|0.0|52.7|1.5|1.5|717.6|36.8|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|2000|pq8t|1989.6|799.7|1977.4|2675.0|0.0|60.7|1.8|1.8|838.9|132.6|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|3000|ordinary|2985.4|1433.2|4485.7|6212.9|0.0|79.0|2.3|2.3|737.3|45.0|no_overload_evidence_in_finite_window,no_overload_evidence_in_finite_window|
|3000|pq8t|2980.4|3790.1|10695.2|13690.0|6.0|90.7|3.0|3.0|956.4|186.1|no_overload_evidence_in_finite_window,finite_window_ambiguous|
|4000|ordinary|3777.1|26532.6|42319.5|45144.8|106.5|100.0|4.0|4.1|998.3|191.7|overload_evidence,overload_evidence|
|4000|pq8t|3209.8|100777.2|160472.9|166844.9|407.0|100.0|4.0|4.0|1166.3|317.6|overload_evidence,overload_evidence|
|4500|ordinary|3775.7|70567.4|112312.3|116850.9|329.5|100.0|4.0|4.1|1002.5|194.1|overload_evidence,overload_evidence|
|4500|pq8t|3205.7|144819.5|230616.1|238839.1|598.0|100.0|4.0|4.0|1166.5|317.5|overload_evidence,overload_evidence|
|6000|ordinary|3773.3|158635.1|252614.9|261272.2|775.0|100.0|4.0|4.1|1005.0|195.9|overload_evidence,overload_evidence|
|6000|pq8t|3211.4|232977.1|371071.4|383790.3|973.5|100.0|4.0|4.0|1167.5|318.4|overload_evidence,overload_evidence|

Closed loop capacity (32 active, admission excluded from active latency):

- ordinary: 3835.1 QPS, active p99 9474.5 us
- pq8t: 3259.0 QPS, active p99 12174.2 us
