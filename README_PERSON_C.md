# Person C: pre-positioning, simulation and evaluation

Copy these into the project root (same level as `dispatch/`, `assignment/`, `data/`):

    evaluation/              pre-positioning, incident generator, simulator
    scripts/experiments_c.py experiments (CSV + PNG into results_c/)
    tests/test_person_c.py   tests
    results_c/               results already produced with the settings below
    docs/person_c_report_notes.md   text for the report sections

Needs numpy and matplotlib (already used by Person B).

## Commands (from the project root; use .venv/bin/python on macOS/Linux)

    python -m unittest discover -s tests -v
    python scripts/experiments_c.py --quick                   (a few minutes)
    python scripts/experiments_c.py --only e1,e2              (pre-positioning)
    python scripts/experiments_c.py --only e3 --pattern uniform
    python scripts/experiments_c.py --only e3 --pattern clustered
    python scripts/experiments_c.py --only e4
    python scripts/experiments_c.py --only e5 --sizes 1000,2000,5000,10000,20000
    python scripts/experiments_c.py --only e5 --sizes 50000,100000
    python scripts/experiments_c.py --only e6

E5 merges rows into `results_c/e5_scaling.csv`, so large sizes can run in separate calls.
The full set took about 10 minutes on one core.

## Modules

| file | what it does |
|------|--------------|
| `evaluation/coverage.py` | max-coverage pre-positioning: `build_instance`, `brute_force`, `greedy`, `lazy_greedy`, `local_search`, `random_placement`, p-median style `mean_nearest_time` |
| `evaluation/generator.py` | `IncidentGenerator`: uniform or clustered locations, rush-hour Poisson arrivals, bursts of simultaneous calls |
| `evaluation/simulator.py` | `Simulator.run(incidents, ambulances, ...)`: event-driven loop using B's `Dispatcher` and A's `Router`; optional road closures/congestion with rerouting; `summarize()` computes the report metrics |

Usage:

    from assignment.data import City
    from assignment import Dispatcher
    from evaluation import IncidentGenerator, Simulator, summarize
    city = City()
    inc = IncidentGenerator(city.graph, city.nodes, "clustered", seed=1).poisson(7.5*3600, 7200, 8)
    d = Dispatcher(city.graph, city.hospitals(), method="hungarian")
    res = Simulator(d, seed=1).run(inc, city.ambulances(12))
    print(summarize(res))

## Model assumptions (state these in the report)

* Response time = time from report to arrival at the patient (queue wait + travel). No call-taking delay.
* Scene time uniform 5-10 min, hospital handover 5-15 min, a reserved bed is freed after 1-4 h.
* A returning ambulance counts as free (Person B's rule); its position is estimated linearly along its return path.
* Coverage: a post covers a demand point if travel time at 08:30 is within the target (8 min).
  Demand for pre-positioning comes from a training sample with a different seed than the simulated days.
* Incidents and fleet size are generated; hospital beds are partly estimated in Person A's data.
