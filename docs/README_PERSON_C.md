# Person C: report notes (numbers from Misbah's own run of `scripts/experiments_c.py`)

All counts, coverage values and response times are identical to the reference run; only the **timings** differ, because they were measured on your Windows machine (single-threaded Python). Quote timings together with that fact, and prefer slopes, settled-node counts and ratios, which are more stable than single times.

## 1. Hard sub-problem: ambulance pre-positioning (maximal covering)

**Model.** Choose N posts out of candidates P so that the demand weight q_d within T = 8 min (travel time at 08:30) of some chosen post is as large as possible.

**NP-hardness.** Reduction from Set Cover: one post per set, one demand point per element, edge length T from a post to its elements, all other travel times above T. k sets cover the universe exactly when N = k posts cover all demand points.
Exact search: C(1 500, 12) is about 2.6 × 10^29 subsets; C(26, 6) = 230 230 subsets already take 5.9 s here.

**Greedy (1 − 1/e).** f is monotone and submodular. Some optimal post adds at least (OPT − g_(i−1)) / N, so OPT − g_i ≤ (1 − 1/N)(OPT − g_(i−1)) and OPT − g_N ≤ (1 − 1/N)^N · OPT ≤ OPT / e. Feige: no polynomial algorithm can guarantee more unless P = NP.
**Local search (swap).** Starts from greedy, so it keeps the guarantee; a swap-local optimum is also at least OPT / 2 (Fisher, Nemhauser, Wolsey 1978).
Cost: O(N · |P| · |D|) for greedy and for one local-search pass; the travel-time matrix needs |P| bounded Dijkstra searches.

## 2. Results

**E1, greedy vs exact** (26 posts, N = 1 to 6, targets 3, 5, 8 min, 6 instances each = 108 comparisons)

| N | subsets | brute force (s) | greedy (ms) | greedy / optimum (mean / worst) | greedy + local search / optimum (mean) |
|---|---|---|---|---|---|
| 1 | 26 | 0.001 | 0.13 | 1.0000 / 1.0000 | 1.0000 |
| 2 | 325 | 0.007 | 0.16 | 1.0000 / 1.0000 | 1.0000 |
| 3 | 2 600 | 0.052 | 0.21 | 1.0000 / 1.0000 | 1.0000 |
| 4 | 14 950 | 0.315 | 0.39 | 0.9994 / 0.9887 | 1.0000 |
| 5 | 65 780 | 1.900 | 0.34 | 0.9992 / 0.9852 | 0.9997 |
| 6 | 230 230 | 5.903 | 0.34 | 0.9983 / 0.9693 | 1.0000 |

Greedy optimal in 105 of 108; worst 96.9 %; mean 99.9 %. The 3 exceptions are at the 8 min target (98.9 %, 98.5 %, 96.9 %); local search fixes two and lifts the third to 99.5 %. Brute force is about 17 000 times slower than greedy at N = 6.

**E2, scaling in candidate posts** (N = 12, 1 270 demand nodes)

| posts | matrix build (s) | greedy (s) | lazy greedy (s) | local search (s) | random / greedy / greedy + LS coverage (%) |
|---|---|---|---|---|---|
| 100 | 1.421 | 0.00515 | 0.00487 | 0.0237 | 65.51 / 92.6 / 92.87 |
| 250 | 3.292 | 0.02493 | 0.01233 | 0.2544 | 63.11 / 93.4 / 95.27 |
| 500 | 3.372 | 0.03767 | 0.01655 | 0.2455 | 64.48 / 94.47 / 95.73 |
| 1 000 | 11.015 | 0.06245 | 0.0209 | 0.6824 | 65.41 / 94.87 / 96.27 |
| 2 000 | 12.042 | 0.13277 | 0.0669 | 0.5991 | 65.56 / 95.73 / 96.13 |
| 4 000 | 43.81 | 0.38476 | 0.17864 | 2.5905 | 65.34 / 96.13 / 97.13 |

Log-log slopes of runtime against posts: matrix 0.87, greedy 1.07, lazy greedy 0.92, local search 1.08 (theory: linear in |P|). Lazy greedy: 9 525 gain evaluations against 48 000. Local search adds 0.3 to 1.9 coverage points after 2 to 8 swaps, for about 5 to 11 times the runtime of greedy, and does not reduce the mean time to the nearest post (4.31 vs 4.36 min). The timings are noisy (3.3 s at 250 posts, 3.4 s at 500).

**E3, posts and simulated response time** (12 ambulances, 07:30–09:30, 3 seeds)

| demand | posts | covered (%) | mean (min) | p90 (min) | critical (min) | within 8 min (%) | utilisation (%) |
|---|---|---|---|---|---|---|---|
| uniform | random | 55.6 | 13.99 | 25.31 | 14.99 | 27.9 | 68.5 |
| uniform | real stations | 26.9 | 17.58 | 29.78 | 17.56 | 14.7 | 73.5 |
| uniform | greedy | 86.5 | 11.75 | 22.34 | 11.85 | 38.7 | 66.3 |
| uniform | greedy + LS | 86.9 | 10.29 | 18.51 | 8.90 | 45.4 | 64.8 |
| clustered | random | 67.3 | 11.56 | 20.15 | 9.64 | 38.6 | 57.2 |
| clustered | real stations | 30.9 | 10.89 | 20.37 | 13.94 | 47.1 | 53.9 |
| clustered | greedy | 91.9 | 10.70 | 18.90 | 11.60 | 40.1 | 51.0 |
| clustered | greedy + LS | 91.9 | 10.47 | 17.21 | 9.27 | 41.3 | 50.9 |

Uniform demand: greedy + LS is 41 % (mean) and 38 % (p90) better than the real stations. Clustered demand: differences are within seed noise (random posts alone range 7.4 to 14.1 min between seeds). Decision time per dispatch, 95th percentile: 1.5 to 3.2 s on your machine (the spread between placements with identical work shows the timing noise).

**E4, dispatch methods under bursts** (14 ambulances, 5 seeds)

| method | mean | p90 | critical mean | critical p90 | minor mean | decision mean (s) | decision p95 (s) |
|---|---|---|---|---|---|---|---|
| greedy | 12.27 | 19.41 | 10.44 | 14.02 | 13.32 | 3.32 | 6.63 |
| cheapest-pair-first | 12.36 | 21.35 | 15.37 | 22.18 | 11.98 | 2.53 | 5.16 |
| Hungarian | 12.30 | 19.84 | 10.43 | 14.32 | 13.39 | 2.59 | 5.13 |

Greedy and Hungarian differ by at most 0.3 min per seed. Cheapest-pair-first delays critical patients by 4.9 min (+47 %).

**E5, graph size**

| nodes | Dijkstra (ms) | A* (ms) | bidirectional (ms) | settled Dijkstra / A* | dispatch (s) | matrix, 50 posts (s) |
|---|---|---|---|---|---|---|
| 1 024 | 3.10 | 3.26 | 2.13 | 526 / 381 | 0.105 | 0.03 |
| 2 025 | 5.21 | 5.39 | 8.89 | 1 138 / 769 | 0.424 | 0.08 |
| 5 041 | 18.18 | 19.97 | 10.15 | 2 253 / 1 553 | 0.459 | 0.20 |
| 10 000 | 22.94 | 21.35 | 13.89 | 5 503 / 3 561 | 0.950 | 0.28 |
| 19 881 | 58.14 | 63.73 | 42.90 | 9 568 / 6 383 | 2.018 | 0.70 |
| 50 176 | 81.91 | 86.71 | 55.55 | 17 433 / 11 035 | 4.244 | 1.87 |
| 99 856 | 339.99 | 378.81 | 268.69 | 58 270 / 43 026 | 11.376 | 5.37 |

Log-log slopes (your run): Dijkstra 0.964, A* 0.974, bidirectional 0.905, dispatch decision 0.931, settled nodes 0.974 (Dijkstra) and 0.969 (A*), travel-time matrix about 1.07. Everything is close to linear in the number of nodes. The 8.89 ms of bidirectional search at 2 025 nodes is a timing outlier (it settled half as many nodes as Dijkstra). A* settles 26–37 % fewer nodes than Dijkstra, bidirectional 44–50 % fewer, but A* is slower in wall-clock time at six of seven sizes.

**E6, disruptions** (99 events, 5 seeds)

| action | events | settled (repair / full) | time ms (repair / full) | ETA repair vs full (mean / worst) |
|---|---|---|---|---|
| local detour | 40 | 523 / 1 176 | 1.78 / 7.26 | +10.0 % / +82.9 % |
| full A*, road faster elsewhere | 48 | 939 / 939 | 6.03 / 5.77 | 0 / 0 |
| full A*, no detour found | 11 | 1 795 / 1 795 | 9.68 / 10.73 | 0 / 0 |
| all | 99 | 866 / 1 130 | 4.72 / 6.92 | +4.0 % / +82.9 % |

Detours were 58 s longer than the full A* route on average (up to 346 s) and longer in 18 of 40 cases, so about 5 ms saved per event does not pay for almost a minute of patient waiting: full A* is the better choice on the real network. For the 61 slow-downs, rerouting shortened the remaining trip by 33 s on average. Mean response time over 5 seeds: 17.88 min without disruptions, 18.80 min with repair, 18.83 min with full A*.

## 3. Targets on your machine

| # | target | measured | met |
|---|---|---|---|
| T9 | greedy within 5 % of optimum where computable | 99.9 % mean, 96.9 % worst | yes |
| T10 | 12 ambulances cover ≥ 85 % of demand within 8 min | 86.9 % (uniform), 91.9 % (clustered) | yes |
| T11 | 12 posts out of 4 000 candidates in ≤ 5 s (matrix excluded) | greedy 0.38 s, + local search 2.6 s | yes |
| T12 | p90 simulated response ≤ 20 min, 12 ambulances | 18.5 min (uniform), 17.2 min (clustered) | yes |
| T13 | dispatch decision ≤ 1 s (4 calls, 12 ambulances, 8 hospitals) | 0.95 s at 10 000 nodes, 2.0 s at 19 881, 11.4 s at 99 856 | partly (up to 10 000 nodes) |

On the real network (110 hospitals) the decision takes 1.5 to 3.2 s at the 95th percentile on this machine, so a 1 s decision is not met there; hospital selection dominates the time (Section 5.6 of the report).

## 4. Caveats to state in the report

* Calls, scene times, handover times and bed stays are generated or assumed; call-taking delay is ignored.
* Only the morning peak (07:30–09:30) and one departure time (08:30) for the travel-time matrix.
* 3 seeds for placements, 5 for dispatch methods and disruptions: enough for large effects, not for the clustered-demand differences or greedy vs Hungarian.
* One machine, single-threaded Python; timings are noisy.
* The 7 real stations sit on only 6 distinct road nodes, so 12 ambulances share 6 posts in the station baseline.
