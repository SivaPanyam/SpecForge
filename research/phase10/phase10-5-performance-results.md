# Phase 10.5 performance and memory

| Inputs | Arm | Paired speedup median (range) | Batch latency median, s | TTFT median, s | Aggregate decode tokens/s | Decode forwards |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 128 | canonical | 0.851 (0.594-1.117) | 3.704 | 0.410 | 147.0 | 15-15 |
| 128 | mixed | 1.042 (0.984-1.257) | 3.038 | 0.410 | 185.8 | 15-15 |
| 256 | canonical | 0.975 (0.944-1.006) | 3.583 | 0.786 | 172.8 | 15-15 |
| 256 | mixed | 1.050 (0.779-1.170) | 3.269 | 0.785 | 192.9 | 15-15 |
| 358 | canonical | 1.003 (0.929-1.347) | 4.313 | 1.271 | 158.0 | 15-15 |
| 358 | mixed | 1.043 (0.977-1.166) | 4.104 | 1.271 | 171.7 | 15-15 |
| 364 | canonical | 0.959 (0.878-1.124) | 2.796 | 1.301 | 320.5 | 15-15 |
| 364 | mixed | 1.098 (1.003-1.246) | 2.539 | 1.297 | 385.8 | 15-15 |
| 365 | canonical | 0.996 (0.971-1.029) | 2.806 | 1.311 | 321.4 | 15-15 |
| 365 | mixed | 1.134 (0.916-1.206) | 2.425 | 1.312 | 433.1 | 15-15 |
| 384 | canonical | 1.031 (0.940-2.685) | 4.261 | 1.404 | 167.8 | 15-15 |
| 384 | mixed | 0.955 (0.817-2.645) | 4.462 | 1.404 | 157.4 | 15-15 |

Model loading took 1.304 s in the study process and is excluded from these ratios. Throughput sums 32 active rows. Per-row decode throughput is the aggregate divided by 32. All rows end at the common batch boundary. Cached and canonical each require 15 width-one decode forwards in the 16-token grid. Phase 10.5 measures end-to-end host and GPU time together; proposal generation is recorded separately in each arm. Cache inventory, finite-score checks, host tensor handoffs and verification costs are included in batch latency. The experiment does not isolate controller, synchronization, verification or crop latency, and the main run does not record process private commit or a continuous free-memory minimum. These are gaps in the planned telemetry.

The mixed-width rows include inexact outputs. Exact-only ratios, where available, are retained in the summary and select on an observed outcome. With two independent cohorts, paired ranges describe these executions rather than population uncertainty.

| Inputs | Prefill occupied KV bytes | Prefill ratio | Final occupied KV bytes | Final ratio | Highest allocated / reserved MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 94,371,840 | 0.350786 | 105,431,040 | 0.391893 | 745.8 / 870.0 |
| 256 | 188,743,680 | 0.701571 | 199,802,880 | 0.742679 | 1222.8 / 1530.0 |
| 358 | 263,946,240 | 0.981103 | 275,005,440 | 1.022211 | 1609.3 / 2196.0 |
| 364 | 268,369,920 | 0.997546 | 279,429,120 | 1.038654 | 1628.7 / 2240.0 |
| 365 | 269,107,200 | 1.000287 | 280,166,400 | 1.041395 | 1632.9 / 2248.0 |
| 384 | 283,115,520 | 1.052357 | 294,174,720 | 1.093464 | 1708.4 / 2340.0 |

Each cached boundary has one pending emitted token. The public records include live backing before capping by occupancy, per-boundary state, provisional logical payload, endpoint device headroom and process peak working set.

[Public summary](../../experiments/phase10/cache-dominated-parity-v1/summary.json)  |  [Per-cell evidence](../../experiments/phase10/cache-dominated-parity-v1/cells.json)  |  [Primary figures](../../experiments/phase10/cache-dominated-parity-v1/primary-panels.svg)
