# Person B: Dispatch and Assignment

Copy the contents of this zip into the root of Person A's project:

    project/
      dispatch/        Person A (not in this zip)
      data/            Person A: roads.json, hospitals.json, stations.json
      assignment/      Person B
      scripts/         adds run_dispatch.py, experiments_dispatch.py
      tests/           adds test_assignment.py
      docs/

No download or data generation script is needed. The csv files in data/osm_csv are not read.

## Commands (run from the project root)

Windows (PowerShell):

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements-b.txt
    .venv\Scripts\python -m unittest discover -s tests -p "test_assignment.py" -v
    .venv\Scripts\python scripts/run_dispatch.py
    .venv\Scripts\python scripts/experiments_dispatch.py --quick
    .venv\Scripts\python scripts/experiments_dispatch.py

macOS / Linux: use .venv/bin/python in place of .venv\Scripts\python.

Options: --incidents 8 --ambulances 15 --seed 4 (demo), --data FOLDER (both scripts).
Output goes to results/ (CSV tables, PNG graphs, dispatch_map.png).

## Interface

    from assignment import Dispatcher, set_default_dispatcher, assign
    set_default_dispatcher(Dispatcher(graph, hospitals))
    assignments = assign(incidents, ambulances)

assign() changes state: chosen ambulances become EN_ROUTE and a hospital bed is reserved.

## What is real and what is generated

Roads, hospital locations and stations come from Person A's files. Check the "source"
and "capacity_source" fields there: some bed counts are generated. Incidents and the
number of ambulances are generated here with fixed seeds.
