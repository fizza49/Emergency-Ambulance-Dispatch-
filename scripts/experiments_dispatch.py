# Experiments for the report: CSV tables and graphs in results/
import argparse
import csv
import math
import random
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from assignment import Dispatcher, backlog
from assignment.data import City
from assignment.matching import METHODS, brute_force
from assignment.models import WEIGHT
from assignment.spatial import BruteIndex, GridIndex, KDTree

OUT = ROOT / "results"
NOW = 8.5 * 3600

# Warm-up the CPU to prevent thermal throttling and OS background jitter
def warm_up():
    _ = [i**2 for i in range(1000000)]

def save(name, header, rows):
    with open(OUT / (name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def plot(name, x, series, xlabel, ylabel, title, logy=False):
    plt.figure(figsize=(7, 4.5))
    for label, y in series.items():
        plt.plot(x, y, marker="o", label=label)
    if logy:
        plt.yscale("log")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(OUT / (name + ".png"), dpi=150, bbox_inches="tight")
    plt.close()


def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - t0) * 1000


def matching_quality(city, trials):
    sizes, rows = [2, 4, 6, 8, 12], []
    d = Dispatcher(city.graph, candidates=None)
    for n in sizes:
        data = {m: {"total": [], "critical": [], "worst": []} for m in METHODS}
        for t in range(trials):
            calls = city.incidents(n, seed=100 + t)
            if n >= 4:
                calls[0].severity = 1
            calls = sorted(calls, key=lambda c: (c.severity, c.id))
            
            fleet = city.ambulances(n + 3, seed=200 + t)
            eta, _ = d.cost_matrix(calls, fleet, NOW)
            cost = [[WEIGHT[c.severity] * e for e in row] for c, row in zip(calls, eta)]
            for m, fn in METHODS.items():
                pairs = fn(cost)
                data[m]["total"].append(sum(cost[i][j] for i, j in pairs) / 60)
                data[m]["worst"].append(max(eta[i][j] for i, j in pairs) / 60)
                crit = [eta[i][j] / 60 for i, j in pairs if calls[i].severity == 1]
                data[m]["critical"] += crit
        for m in METHODS:
            rows.append([n, m] + [round(st.mean(data[m][k]), 3) if data[m][k] else ""
                                  for k in ("total", "critical", "worst")])
    save("matching_quality", ["batch", "method", "weighted_total_min", "critical_eta_min", "worst_eta_min"], rows)
    for col, name, label in ((2, "matching_total", "weighted total (min)"),
                             (3, "matching_critical", "mean critical ETA (min)"),
                             (4, "matching_worst", "mean worst ETA (min)")):
        series = {m: [r[col] if r[col] != "" else math.nan for r in rows if r[1] == m] for m in METHODS}
        plot(name, sizes, series, "incidents in batch", label, "Assignment methods: " + label)


def stress_test(city, trials):
    sizes, rows = [4, 6, 8, 10], []
    d = Dispatcher(city.graph, candidates=None)
    
    for n in sizes:
        fleet_count = n // 2
        methods = ["insertion", "insertion+search", "exact_dp"]
        data = {m: {"total": [], "max_eta": []} for m in methods}
                
        for t in range(trials):
            calls = sorted(city.incidents(n, seed=400 + t), key=lambda c: (c.severity, c.id))
            fleet = city.ambulances(fleet_count, seed=500 + t)
            
            start = [[d.eta(a.node, c.node, NOW)[1] for c in calls] for a in fleet]
            between = [[d.eta(p.node, c.node, NOW)[1] if i != j else 0.0 for j, c in enumerate(calls)] for i, p in enumerate(calls)]
            weight = [WEIGHT[c.severity] for c in calls]
            
            cost_ins, routes_ins = backlog.insertion(start, between, weight)
            cost_search, routes_search = backlog.heuristic(start, between, weight)
            cost_ex, routes_ex = backlog.exact_dp(start, between, weight)
            
            data["insertion"]["total"].append(cost_ins)
            data["insertion+search"]["total"].append(cost_search)
            data["exact_dp"]["total"].append(cost_ex)
            
            max_eta_ins = max(start[a_idx][route[0]] for a_idx, route in enumerate(routes_ins) if route)
            max_eta_search = max(start[a_idx][route[0]] for a_idx, route in enumerate(routes_search) if route)
            max_eta_ex = max(start[a_idx][route[0]] for a_idx, route in enumerate(routes_ex) if route)
            
            data["insertion"]["max_eta"].append(max_eta_ins / 60.0)
            data["insertion+search"]["max_eta"].append(max_eta_search / 60.0)
            data["exact_dp"]["max_eta"].append(max_eta_ex / 60.0)
            
        for m in methods:
            rows.append([n, fleet_count, m, round(st.mean(data[m]["total"]), 2), round(st.mean(data[m]["max_eta"]), 2)])
                         
    save("stress_test", ["incidents", "fleet_size", "method", "weighted_cost", "max_initial_eta_min"], rows)
    series = {m: [r[3] for r in rows if r[2] == m] for m in methods}
    plot("stress_test_cost", sizes, series, "incidents", "weighted cost", "Stress Test: Backlog Scarcity")


def matching_runtime(trials):
    sizes, rows, rng = [4, 8, 16, 32, 64, 128], [], random.Random(5)
    series = {m: [] for m in METHODS}
    for n in sizes:
        mats = [[[rng.uniform(1, 1000) for _ in range(n)] for _ in range(n)] for _ in range(max(3, trials // 3))]
        for m, fn in METHODS.items():
            ms = st.median(timed(fn, c)[1] for c in mats)
            series[m].append(ms)
            rows.append([n, m, round(ms, 4)])
    bsizes = [4, 5, 6, 7, 8]
    brute = [timed(brute_force, [[rng.uniform(1, 1000) for _ in range(n)] for _ in range(n)])[1] for n in bsizes]
    rows += [[n, "brute_force", round(ms, 4)] for n, ms in zip(bsizes, brute)]
    save("matching_runtime", ["n", "method", "ms"], rows)
    plot("matching_runtime", sizes, series, "n (n x n matrix)", "ms", "Assignment runtime", logy=True)


def spatial_runtime(trials):
    sizes, rows, rng = [50, 200, 1000, 5000, 20000], [], random.Random(6)
    kinds = {"brute force": BruteIndex, "grid": GridIndex, "k-d tree": KDTree}
    build, query = {k: [] for k in kinds}, {k: [] for k in kinds}
    for n in sizes:
        pts = [(rng.uniform(0, 25000), rng.uniform(0, 25000), i) for i in range(n)]
        qs = [(rng.uniform(0, 25000), rng.uniform(0, 25000)) for _ in range(trials * 5)]
        for name, cls in kinds.items():
            idx, b = timed(cls, pts)
            _, q = timed(lambda: [idx.nearest(x, y, 5) for x, y in qs])
            build[name].append(b)
            query[name].append(q / len(qs))
            rows.append([n, name, round(b, 4), round(q / len(qs), 5)])
    save("spatial_runtime", ["points", "index", "build_ms", "query_ms"], rows)
    plot("spatial_query", sizes, query, "ambulances", "ms per query", "Nearest-5 query time", logy=True)
    plot("spatial_build", sizes, build, "ambulances", "ms", "Index build time", logy=True)


def candidate_tradeoff(city, trials):
    ks, fleet_size = [1, 2, 3, 5, 8], 20
    d = Dispatcher(city.graph, candidates=None)
    samples = []
    
    for t in range(trials):
        call = city.incidents(1, seed=300 + t)[0]
        fleet = city.ambulances(fleet_size, seed=400 + t)
        eta, _ = d.cost_matrix([call], fleet, NOW)
        pts = [d._xy(a.node) + (j,) for j, a in enumerate(fleet)]
        idx = BruteIndex(pts)
        samples.append((eta[0], idx, d._xy(call.node)))
        
    rows = []
    for k in ks:
        hit, extra = 0, []
        for eta_row, idx, (x, y) in samples:
            nearest_keys = idx.nearest(x, y, k)
            best_eta_k = min(eta_row[j] for j in nearest_keys)
            absolute_best_eta = min(eta_row)
            
            if best_eta_k <= absolute_best_eta + 1e-9:
                hit += 1
            extra.append((best_eta_k - absolute_best_eta) / 60.0)
            
        rows.append([k, round(100 * hit / len(samples), 2), round(st.mean(extra), 3)])
        
    save("candidate_tradeoff", ["k", "best_found_percent", "extra_eta_min"], rows)
    plot("candidates_recall", ks, {"fastest ambulance found": [r[1] for r in rows]},
         "k candidates routed", "percent", "Speed vs optimality of candidate pruning")


def backlog_experiment(city, trials):
    d = Dispatcher(city.graph, candidates=None)
    sizes, rows = [4, 6, 8, 10, 14, 20], []
    fns = {"exact_dp": backlog.exact_dp, "insertion": backlog.insertion, "insertion+search": backlog.heuristic}
    for n in sizes:
        res = {m: {"ms": [], "cost": [], "gap": []} for m in fns}
        for t in range(max(3, trials // 4)):
            calls = city.incidents(n, seed=500 + t)
            fleet = city.ambulances(3, seed=600 + t)
            start = [[d.eta(a.node, c.node, NOW)[1] for c in calls] for a in fleet]
            between = [[d.eta(p.node, c.node, NOW)[1] for c in calls] for p in calls]
            weight = [WEIGHT[c.severity] for c in calls]
            exact = None
            for m, fn in fns.items():
                if m == "exact_dp" and n > 10:
                    continue
                (cost, _), ms = timed(fn, start, between, weight)
                if m == "exact_dp":
                    exact = cost
                res[m]["ms"].append(ms)
                res[m]["cost"].append(cost)
                if exact:
                    res[m]["gap"].append(100 * (cost - exact) / exact)
        for m in fns:
            r = res[m]
            rows.append([n, m] + [round(st.mean(r[k]), 3) if r[k] else "" for k in ("ms", "cost", "gap")])
    save("backlog", ["incidents", "method", "ms", "weighted_cost", "gap_percent"], rows)

    def column(col):
        return {m: [r[col] if r[col] != "" else math.nan for r in rows if r[1] == m] for m in fns}

    plot("backlog_runtime", sizes, column(2), "incidents (3 ambulances)", "ms", "Backlog runtime", logy=True)
    plot("backlog_gap", sizes, column(4), "incidents (3 ambulances)", "gap to optimum (%)", "Backlog solution quality")


def load_conditions(city, trials):
    sizes, rows = [2, 5, 10, 20], []
    for n in sizes:
        ms_total, ms_routing, ms_hosp = [], [], []
        eta, crit, nobed = [], [], 0
        
        for t in range(max(3, trials // 4)):
            calls = city.incidents(n, seed=700 + t)
            if n >= 4:
                calls[0].severity = 1
            sev = {c.id: c.severity for c in calls}
            d = Dispatcher(city.graph, city.hospitals())
            fleet = city.ambulances(25, seed=800 + t)
            
            out, took = timed(d.assign, calls, fleet)
            ms_total.append(took)
            
            free = [a for a in fleet if a.free]
            _, took_route = timed(d.cost_matrix, calls[:len(free)], free, NOW)
            ms_routing.append(took_route)
            
            h_time = 0
            for a in out:
                inc = next(c for c in calls if c.id == a.incident)
                _, t_h = timed(d.choose_hospital, inc, NOW + a.eta)
                h_time += t_h
            ms_hosp.append(h_time)
            
            eta += [a.eta / 60 for a in out]
            crit += [a.eta / 60 for a in out if sev[a.incident] == 1]
            nobed += sum(a.hospital is None for a in out)
            
        rows.append([n, round(st.mean(ms_total), 2), round(st.mean(ms_routing), 2), 
                     round(st.mean(ms_hosp), 2), round(st.mean(eta), 3),
                     round(st.mean(crit), 3) if crit else "", nobed])
                     
    save("load_profile", ["incidents", "total_ms", "routing_ms", "hospital_ms", "mean_eta_min", "critical_eta_min", "no_bed"], rows)
    plot("load_decision_time", sizes, {"total": [r[1] for r in rows], "routing": [r[2] for r in rows]},
         "incidents in batch", "ms", "End-to-end decision time (25 ambulances)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    trials = 8 if args.quick else 100
    OUT.mkdir(exist_ok=True)
    city = City(args.data)
    print("graph: %d nodes, %d directed edges" % (len(city.graph), len(city.graph.eu)))
    
    print("warming up CPU...", flush=True)
    warm_up()
    print("starting experiments...", flush=True)
    
    steps = [("matching quality", lambda: matching_quality(city, trials)),
             ("stress test (scarcity)", lambda: stress_test(city, trials)),
             ("matching runtime", lambda: matching_runtime(trials)),
             ("spatial index", lambda: spatial_runtime(trials)),
             ("candidate trade-off", lambda: candidate_tradeoff(city, trials)),
             ("backlog (NP-hard)", lambda: backlog_experiment(city, trials)),
             ("load", lambda: load_conditions(city, trials))]
    for name, fn in steps:
        print("running %s..." % name, flush=True)
        fn()
    print("done, see the results folder")


if __name__ == "__main__":
    main()