# Real-Time Emergency Ambulance Dispatch and Route Optimization


The system supports an ambulance service on the real road network of **Islamabad and Rawalpindi**. It answers three questions:

1. **Which ambulance** should go to each emergency, and to **which hospital** should the patient be taken?
2. What is the **fastest route** when travel times change with the time of day, and how is the route repaired when a road closes or becomes congested?
3. **Where should the ambulances wait** before any call arrives, and how does the whole system behave under load?

Everything is written in Python (numpy and matplotlib only) and runs on a laptop. The road network is included, so nothing has to be downloaded.

## Features

**Routing**
* Road graph from OpenStreetMap (6 149 nodes, 8 592 road segments) with **time-dependent travel times**: every road class has a rush-hour multiplier with peaks near 08:30 and 17:30.
* **Dijkstra**, **A\*** (admissible and consistent straight-line heuristic, the default) and **bidirectional Dijkstra**, all with a binary heap.
* **Dynamic rerouting**: after a road is closed, slowed or restored, a route is kept, repaired locally, or recomputed with a full A\* search.

**Dispatch and assignment**
* Triage **priority queue** (critical, serious, minor) with head start and aging, so critical calls are served first without starving anyone.
* **Spatial index** (brute force, uniform grid, k-d tree) to find candidate ambulances; only the nearest k = 5 are routed.
* **Matching** of calls to ambulances by greedy, cheapest-pair-first, brute force or the **Hungarian algorithm** (default, optimal weighted total).
* **Hospital selection** with bed capacity and a trauma constraint, and an ambulance state machine (available, en route, transporting, returning).
* **Backlog planning** when calls outnumber ambulances (an NP-hard problem): dynamic programming up to 12 incidents (near-optimal, since it keeps one partial route per state) and an insertion plus local-search heuristic. Used when `assign()` is called directly; the simulator serves waiting calls from the priority queue.

**Pre-positioning, simulation and evaluation**
* **Ambulance pre-positioning** (where to station N ambulances) as the NP-hard maximal covering problem: brute force, greedy with a (1 − 1/e) guarantee, lazy greedy and swap local search.
* **Incident generator**: uniform or clustered locations, rush-hour arrival rates, bursts of simultaneous calls.
* **Event-driven simulator** that joins routing and dispatch, including hospital beds and optional road disruptions.
* **Experiments** with CSV tables and graphs for response time, utilisation, runtime and scaling up to 100 000 nodes.

## Installation

Python 3.9 or newer.

Windows (PowerShell):

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS / Linux:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

In the commands below, `python` means the Python of this environment (`.venv\Scripts\python` on Windows, `.venv/bin/python` elsewhere). Run all commands from the project root.

## Quick start

**1. Dispatch demo.** One batch of calls, greedy against Hungarian, a road closure, and a map:

```
python scripts/run_dispatch.py --incidents 6 --ambulances 8
```

The map is saved as `results/dispatch_map.png` (blue: route to the patient, green dashed: route to the hospital).

**2. Find the fastest route.**

```python
from assignment.data import City
from dispatch.routing import Router

city = City()
router = Router(city.graph)                    # A* by default
src, dst = city.nodes[10], city.nodes[3000]
path, eta = router.shortest_path(src, dst, 8.5 * 3600)    # departure 08:30, ETA in seconds
print(len(path), round(eta / 60, 1), "min")
```

**3. Dispatch a batch of emergencies.**

```python
from assignment import Dispatcher
from assignment.data import City

city = City()
calls = city.incidents(5, seed=3)
fleet = city.ambulances(12, seed=3)
d = Dispatcher(city.graph, city.hospitals(), method="hungarian")   # or "greedy", "sorted_pairs"
for a in d.assign(calls, fleet):
    print(a.incident, "->", a.ambulance, "ETA %.1f min" % (a.eta / 60), "hospital:", a.hospital)
```

**4. Simulate a morning rush hour.**

```python
from assignment import Dispatcher
from assignment.data import City
from evaluation import IncidentGenerator, Simulator, summarize

city = City()
calls = IncidentGenerator(city.graph, city.nodes, "clustered", seed=1).poisson(7.5 * 3600, 7200, 8)
d = Dispatcher(city.graph, city.hospitals(), method="hungarian")
result = Simulator(d, seed=1).run(calls, city.ambulances(12))
print(summarize(result))      # mean and 90th percentile response time, utilisation, decision time, ...
```

## Main functions

| Function | Meaning |
|---|---|
| `shortest_path(src, dst, time) -> (path, eta)` | fastest path and travel time in seconds for a departure at clock time `time` (seconds since midnight) |
| `update_edge(u, v, new_weight)` | change a road at run time (`inf` closes it); `Router.reroute(...)` repairs a running route |
| `assign(incidents, ambulances) -> assignments` | choose an ambulance and a hospital for each incident; changes ambulance states and reserves a bed |

Data classes: `Incident(id, node, severity, reported)` with severity 1 critical, 2 serious, 3 minor; `Ambulance(id, node, home, state)`; `Hospital(name, node, capacity, occupied, trauma)`; `Assignment(incident, ambulance, eta, path, hospital, hospital_eta, ...)`. Node ids are OpenStreetMap node ids; all times are in seconds.

## Reproducing the experiments

Dispatch experiments (matching quality and runtime, spatial indexes, candidate pruning, backlog planning, stress test, load profile). Output goes to `results/`.

```
python scripts/experiments_dispatch.py --quick       # a few minutes
python scripts/experiments_dispatch.py               # full run
```

Pre-positioning, simulation and scaling experiments. Output goes to `results_c/`; the saved outputs of our own run are in `results/`. Each command takes a few minutes, so the full set is split into steps:

```
python scripts/experiments_c.py --quick
python scripts/experiments_c.py --only e1,e2                       # greedy vs exact, scaling in candidate posts
python scripts/experiments_c.py --only e3 --pattern uniform        # posts and simulated response time
python scripts/experiments_c.py --only e3 --pattern clustered
python scripts/experiments_c.py --only e4                          # greedy vs Hungarian under bursts of calls
python scripts/experiments_c.py --only e5 --sizes 1000,2000,5000,10000,20000
python scripts/experiments_c.py --only e5 --sizes 50000,100000     # graph size up to 100 000 nodes
python scripts/experiments_c.py --only e6                          # road disruptions and rerouting
```

Counts, coverage values and response times are deterministic (fixed seeds). Wall-clock times depend on the machine (single-threaded Python), so compare slopes and ratios rather than single timings.

## Main results (Islamabad and Rawalpindi network, morning rush hour)

| Topic | Result |
|---|---|
| Matching | Hungarian beats greedy by up to 4.1 % on weighted total and gives critical patients the shortest ETA, in about 1 ms for a 32 × 32 batch |
| Candidate pruning | the nearest k = 5 finds the fastest ambulance in 99 % of cases with a mean loss of 1.4 s and 4 times fewer router calls |
| Backlog (NP-hard) | dynamic programming handles 10 incidents in 77 ms; the heuristic handles 20 in 7 ms, with cost within 5 % of the dynamic programming result at 10 incidents |
| Routing | A* answers a query in about 4 ms on the real network; work grows linearly with graph size up to about 100 000 nodes |
| Pre-positioning | greedy + local search covers 87–92 % of demand within 8 min, within 3.1 % of the exact optimum on every instance that could be solved |
| Simulation | under uniform demand, optimised posts lower the mean response time from 17.6 to 10.3 min against the 7 real stations; no clear gain under clustered demand |
| Decision time | the 1 s target holds up to about 10 000 nodes; on the real network hospital selection dominates the decision time |

The full discussion with tables and graphs is in the project report.

## Tests

Unit tests are in the `tests/` folder of the GitHub repository. Run them from the project root:

```
python -m unittest discover -s tests -v
```

They cover the Hungarian algorithm against brute force, spatial indexes against brute force, routing against an independent shortest-path search, the approximation bound of greedy pre-positioning, and simulator invariants (every call served once, response time equals waiting plus travel, no hospital over capacity, closed roads reopened).

## Data

The `data/` folder holds an OpenStreetMap extract: roads (nodes, edges, road classes, speeds), hospitals (135 entries, 110 remain after filtering out clinics and similar places) and ambulance stations (7 stations on 6 distinct road nodes). All hospital bed counts are estimated (`beds_from_osm` is false for every entry). Incidents, fleet sizes, scene and handover times and bed stays are generated with fixed seeds.

## Design decisions in short

* **A\* as the default router**: exact with time-dependent weights (FIFO property), with an admissible and consistent heuristic computed from the data itself. Bidirectional search is exact only for weights frozen at departure time.
* **Hungarian matching** costs about 1 ms at batch size 32 and is provably optimal; greedy has no guarantee, and cheapest-pair-first ignores triage and delays critical patients.
* **Weighted objective** (critical 10, serious 3, minor 1) is the main fairness decision: the best ETA for critical patients, longer waits for others when ambulances are scarce.
* **Pre-positioning by greedy plus local search**: exact search needs C(|P|, N) subsets, while the approximation loses at most 3.1 % in all tests.
* **Full A\* after a disruption** is the better rerouting choice on the real network: local repair saves milliseconds but can lengthen the route by about a minute.

## Limitations

* Calls, scene times, handover times and bed stays are generated or assumed, not taken from dispatch logs; call-taking delay is not modelled.
* Simulated days cover only the morning peak; pre-positioning uses one departure time (08:30) and static posts.
* Hospital selection runs one route search per hospital and dominates the decision time; larger graphs would need pruning by straight-line distance.
* Timings come from single-threaded Python on one machine and are noisy.

## Contributors

* [Hareem Fatima](https://github.com/HareemFatima5)       
* [Misbah Shaheen](https://github.com/Misbah-shaheen)      
* [Fizza Kashif](https://github.com/fizza49)
