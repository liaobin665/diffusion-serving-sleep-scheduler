# Data Inventory and Aggregation

This work uses telemetry data from three layers of the GenTD26 dataset — application, middleware, and infrastructure — for a total of 14 files.

| Layer | Files | Size | Use |
| --- | ---: | ---: | --- |
| Application | 3 | 119,645 rows | Request-stream simulation and request-level energy breakdown analysis |
| Middleware | 8 | 165,800 rows | Empirical calibration of queueing wait, queue backlog, and various loading delays |
| Infrastructure | 3 | 533,720 rows | Resource-side characterization of compute duty cycle, GPU memory, and container memory usage |

## Collection period

Request-level telemetry carries real timestamps (2024-11-15 to 2024-12-08, 23.03 days); the remaining files cover a single anonymized 1-day window (`timestamp_anon` spans 82,080 seconds, i.e. 22.80 hours). The two data classes have different collection periods and no request-resource join key, so they are used in separate domains here.

## Resource-side aggregation

The window contains 1,441 sampling instants (1,368 minutes). The number of Pods reporting online at each instant ranges from 100 to 114 (median 109), while the number of distinct Pods that appear during the day is 143. All instantaneous or average aggregations in this work are computed by grouping and summing on **exact timestamps**, and the scale base is the **number of online Pods at each instant**; 143 is used only for the statement "the data covers 143 Pods".

## Details not included in this release

Hourly D1 details and guaranteed-capacity offset data are available on request; they are used for the timing-stability check and the calibration-shift check, respectively, and neither changes the window aggregation definition used throughout this work.
