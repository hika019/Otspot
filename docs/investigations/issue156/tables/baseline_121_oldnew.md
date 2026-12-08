| problem | old status/class | new status/class | old wall_ms | new wall_ms | Δwall | old peak_mixed MiB | new rss MiB | new cg MiB |
|---|---|---|---|---|---|---|---|---|
| lp_small_s1 | Optimal/OK | Optimal/OK | 236329 | 231126 | -5203 | 92.6 | 81.3 | 85.7 |
| lp_small_s2 | Optimal/OK | Optimal/OK | 221608 | 216253 | -5355 | 86.6 | 80.3 | 85.0 |
| lp_medium_s1 | Timeout/OK | Timeout/OK | 601004 | 600068 | -936 | 357.3 | 357.4 | 358.4 |
| lp_medium_s2 | Timeout/OK | Timeout/OK | 601222 | 600070 | -1152 | 355.3 | 355.3 | 356.3 |
| lp_large_s1 | EXTERNAL_TIMEOUT/EXTERNAL_TIMEOUT | Timeout/OK | 900117 | 600265 | -299852 | 2906.5 | 2443.0 | 2456.6 |
| lp_large_s2 | EXTERNAL_TIMEOUT/EXTERNAL_TIMEOUT | Timeout/OK | 900142 | 600353 | -299789 | 2868.7 | 2431.8 | 2444.7 |
| qp_small_s1 | CHECKED[no_ref]/OK | CHECKED[no_ref]/OK | 183 | 96 | -87 | 47.0 | 47.1 | 43.2 |
| qp_small_s2 | CHECKED[no_ref]/OK | CHECKED[no_ref]/OK | 203 | 99 | -104 | 47.0 | 47.0 | 43.2 |
| qp_medium_s1 | CHECKED[no_ref]/OK | CHECKED[no_ref]/OK | 427 | 324 | -103 | 89.0 | 89.1 | 85.2 |
| qp_medium_s2 | CHECKED[no_ref]/OK | CHECKED[no_ref]/OK | 427 | 316 | -111 | 89.1 | 89.1 | 85.2 |
| qp_large_s1 | CHECKED[no_ref]/OK | CHECKED[no_ref]/OK | 1221 | 1054 | -167 | 167.1 | 161.1 | 157.4 |
| qp_large_s2 | CHECKED[no_ref]/OK | CHECKED[no_ref]/OK | 1159 | 1050 | -109 | 167.0 | 161.1 | 157.5 |
| milp_small_s1 | Optimal/OK | Optimal/OK | 457 | 535 | 78 | 17.1 | 11.9 | 8.7 |
| milp_small_s2 | Optimal/OK | Optimal/OK | 790 | 681 | -109 | 17.2 | 12.0 | 8.7 |
| milp_medium_s1 | Timeout/OK | Optimal/OK | 600165 | 188881 | -411284 | 35.1 | 23.8 | 24.2 |
| milp_medium_s2 | Optimal/OK | Timeout/OK | 211089 | 600030 | 388941 | 24.9 | 33.8 | 35.3 |
| milp_large_s1 | Timeout/OK | Timeout/OK | 600152 | 600226 | 74 | 43.7 | 43.8 | 44.8 |
| milp_large_s2 | Timeout/OK | Timeout/OK | 600148 | 600023 | -125 | 43.6 | 43.8 | 45.2 |

合計 wall: old 5476.8s → new 4841.4s (Δ -635.4s; solver バイナリ be03128b→85dd0e06 の差と ハーネス ~100ms×18 の差の合計)
