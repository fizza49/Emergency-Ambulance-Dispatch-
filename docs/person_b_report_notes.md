# Person B report notes

## Introduction
Emergency dispatch must decide which ambulance goes to which patient, by which road and
to which hospital, within seconds. The nearest ambulance for one call may be the only
reasonable one for another, so local choices can hurt the system as a whole. This project
combines time-dependent routing with priority queues, spatial indexing, assignment
algorithms and capacity constraints on the Islamabad-Rawalpindi road network.

## Model
Incidents I (node, severity, report time), available ambulances A (node), hospitals H
(node, free beds, trauma flag). t(a,i) is the road travel time. Batch problem: choose a
one-to-one matching M of size min(|I|,|A|) minimising sum of w(severity_i) * t(a,i),
with w = 10, 3, 1. Calls are admitted in priority order when ambulances are short.

## Design choices and alternatives
| Part | Chosen | Alternatives | Reason |
|---|---|---|---|
| Queue | binary heap, linear aging | sorted list, one FIFO per severity, plain severity order | O(log n), no starvation |
| Candidates | uniform grid | brute force, k-d tree | simple, cheap rebuild as ambulances move |
| Matching | Hungarian | greedy, sorted pairs, brute force | optimal for the batch in polynomial time |
| Backlog | exact DP (small), insertion + local search (large) | enumeration, insertion only | problem is NP-hard |
| Hospital | fastest with a bed, in priority order | nearest regardless of beds, min-cost flow | respects capacity, critical first; not globally optimal |

## Complexity (n incidents, m ambulances, V nodes, E edges, k candidates, h hospitals)
| Operation | Time | Space |
|---|---|---|
| queue push / pop | O(log n) amortised | O(n) |
| grid build | O(m) | O(m) |
| grid query | about O(k log k) for evenly spread points; worst case grows with m and empty rings | O(k) |
| k-d tree build / query | O(m log^2 m) / O(log m) average, O(m) worst | O(m) |
| greedy | O(n m) | O(m) |
| sorted pairs | O(n m log(n m)) | O(n m) |
| Hungarian | O(s^2 L), s = min(n,m), L = max(n,m) | O(n m) |
| routing for one batch | O((n k + n h)(V + E) log V) | O(V) per search |
| exact backlog DP | O(m (3^n n^2 + 3^n)) upper bound | O(m 2^n + n 2^n) |
| insertion | O(n^3) worst case | O(n + m) |

## Correctness
Queue: score = head start + waiting time. All scores rise at the same rate, so relative
order is constant and a fixed heap key is exact.
Grid: after ring r, every unvisited point is at least r * cell away, so stopping when the
k-th best distance is within r * cell cannot miss a closer point.
Hungarian: potentials stay dual feasible (u_i + v_j <= c_ij) and matched edges stay tight.
Each phase adds one pair by an augmenting path, so by complementary slackness the final
matching has minimum cost.
Exact DP: for a fixed set served by one ambulance, each travel leg delays exactly the
unserved incidents, so cost is additive over (visited set, last) states. The second DP
tries every way of splitting incidents among ambulances.

## NP-hardness of the backlog problem
With one ambulance, equal weights and zero service time it is the Minimum Latency
(Travelling Repairman) Problem, which is NP-hard. The general problem contains it.
The batch one-to-one matching itself is polynomial.

## Performance targets (team should confirm)
- one dispatch decision for 10 incidents and 25 ambulances in under 2 s (load.csv)
- candidate pruning finds the fastest ambulance in at least 95% of cases (candidate_tradeoff.csv)
- backlog heuristic within 10% of optimal on average (backlog.csv)
Report each as met or not met using your measured values.

## Trade-offs
- Fairness and global optimality vs the most critical patient: Hungarian minimises the
  weighted sum, so one patient can wait longer than under greedy. Compare matching_worst
  and matching_critical.
- Speed vs optimality: routing only k candidates (candidates_recall).
- Stakeholders: patients want short waits, drivers want balanced and sensible trips,
  hospitals want no overflow. Driver workload is not modelled.

## Limitations
- incidents, fleet size and some bed counts are generated
- straight-line candidate pruning can miss the fastest ambulance
- hospital choice is sequential, not jointly optimal
- the backlog solver is a planning module and experiment; live dispatch re-matches from the queue
- no en-route reassignment; ambulance movement over time belongs to the simulation module

## Future work
Min-cost flow for hospital assignment, reassignment of en-route ambulances, demand
forecasting for pre-positioning, calibration with real call data.

## Conclusion
Write this after running the experiments: which method had the lowest weighted total,
what it cost in worst-case ETA and runtime, which k you chose, and which targets were met.
