# Conditional latency pilot: numeric results

All durations below are microseconds. Timing is conditional event simulation, not hardware measurement. Eight-query burst is one burst; single-query rows use only query0. No statistical significance or population P95 claims.

| Burst | Mode | Mean response | Burst makespan | Pages/query | Scores/query | GPU score service/burst | GPU merge service/burst |
|---|---|---|---|---|---|---|---|
| 1 | A | 1908.85 | 1908.85 | 3523.3 | 4698.4 | 1074.27 | 712.06 |
| 1 | B | 1522.31 | 1522.31 | 2497.1 | 7491.3 | 651.30 | 683.10 |
| 1 | C | 1490.65 | 1490.65 | 2543.6 | 7630.9 | 663.50 | 653.62 |
| 8 | A | 20066.73 | 20775.13 | 5893.2 | 7519.3 | 12394.98 | 7738.28 |
| 8 | B | 15866.19 | 16048.50 | 4296.5 | 12889.5 | 7547.91 | 8043.26 |
| 8 | C | 14804.18 | 14939.17 | 4113.7 | 12341.0 | 7205.21 | 7324.52 |

Above: interpolated at95.5% recall from4096-query evaluation curves; timing sampled on the fixed8-query subset (single-query uses one).

```json
[
  {
    "burst": 1,
    "comparison": "B/A",
    "mean_response_us": -20.25031395147576,
    "makespan_us": -20.250313940867116,
    "pages": -29.12532248898414,
    "scores": 59.44405109190429,
    "score_service_us": -39.373089516156014,
    "merge_service_us": -4.06719031753453,
    "quality4096_pages": -21.79335378208316,
    "quality4096_rounds": -25.95365399582198,
    "quality4096_scored": 82.56465484369508
  },
  {
    "burst": 1,
    "comparison": "C/B",
    "mean_response_us": -2.0792064155723544,
    "makespan_us": -2.079206414206558,
    "pages": 1.8630849145902628,
    "scores": 1.8630849145902628,
    "score_service_us": 1.8745217412531767,
    "merge_service_us": -4.316483935376258,
    "quality4096_pages": -3.099883449117735,
    "quality4096_rounds": -10.196558889985196,
    "quality4096_scored": -3.0998905410220545
  },
  {
    "burst": 1,
    "comparison": "C/A",
    "mean_response_us": -21.90847454019549,
    "makespan_us": -21.9084745287182,
    "pages": -27.804867064011894,
    "scores": 62.41462915500915,
    "score_service_us": -38.23662489808625,
    "merge_service_us": -8.208114636233233,
    "quality4096_pages": -24.217668664302415,
    "quality4096_rounds": -33.50383327202019,
    "quality4096_scored": 76.90535037694582
  },
  {
    "burst": 8,
    "comparison": "B/A",
    "mean_response_us": -20.932862414747653,
    "makespan_us": -22.751411736976625,
    "pages": -27.09425679129448,
    "scores": 71.41751625382157,
    "score_service_us": -39.10508503392277,
    "merge_service_us": 3.941152415379623,
    "quality4096_pages": -21.79335378208316,
    "quality4096_rounds": -25.95365399582198,
    "quality4096_scored": 82.56465484369508
  },
  {
    "burst": 8,
    "comparison": "C/B",
    "mean_response_us": -6.6935314505023324,
    "makespan_us": -6.912369976756394,
    "pages": -4.254893775225799,
    "scores": -4.25489377522581,
    "score_service_us": -4.540315517620542,
    "merge_service_us": -8.935885956829548,
    "quality4096_pages": -3.099883449117735,
    "quality4096_rounds": -10.196558889985196,
    "quality4096_scored": -3.0998905410220545
  },
  {
    "burst": 8,
    "comparison": "C/A",
    "mean_response_us": -26.225246136028467,
    "makespan_us": -28.091119959538013,
    "pages": -30.19631872086379,
    "scores": 64.12388302509105,
    "score_service_us": -41.869906307569416,
    "merge_service_us": -5.346910426673079,
    "quality4096_pages": -24.217668664302415,
    "quality4096_rounds": -33.50383327202019,
    "quality4096_scored": 76.90535037694582
  }
]
```
