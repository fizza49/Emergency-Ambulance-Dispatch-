# Person C experiments: pre-positioning, simulation, scaling, disruptions.
# Output: CSV tables and PNG graphs in results_c/
#
#   python scripts/experiments_c.py --quick                 (a few minutes, small sizes)
#   python scripts/experiments_c.py --only e1,e2            (pre-positioning only)
#   python scripts/experiments_c.py --only e3 --pattern uniform
#   python scripts/experiments_c.py --only e5 --sizes 100000   (merges into the table)
import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from assignment import Dispatcher
from assignment.data import City
from assignment.models import Ambulance, Hospital
from dispatch.graph import Graph
from dispatch.routing import Router
from dispatch.synthetic_city import build_city
from evaluation import (IncidentGenerator, Simulator, brute_force, build_instance, greedy,
                        lazy_greedy, local_search, mean_nearest_time, random_placement, summarize)
from evaluation.coverage import coverage_value, demand_from_incidents

OUT = ROOT / "results_c"
TARGET = 480.0            # 8 minute response target (seconds)
T0 = 8.5 * 3600           # departure time used for travel times (morning rush)
START, HOURS = 7.5 * 3600, 2.0   # simulated window 07:30 - 09:30 (covers the morning peak)


# ------------------------------------------------------------------ helpers
def save(name, header, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT / (name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def merge_rows(name, header, rows, key_cols=1):
    """Rows keyed by their first key_cols columns replace old rows with the same key."""
    path = OUT / (name + ".csv")
    old = []
    if path.exists():
        with open(path) as f:
            r = csv.reader(f)
            next(r, None)
            old = [row for row in r]
    new_keys = {tuple(str(x) for x in row[:key_cols]) for row in rows}
    kept = [row for row in old if tuple(row[:key_cols]) not in new_keys]
    allrows = kept + [list(r) for r in rows]
    allrows.sort(key=lambda r: float(r[0]))
    save(name, header, allrows)
    return allrows


def line_plot(name, x, series, xlabel, ylabel, title, logx=False, logy=False, hline=None):
    plt.figure(figsize=(7, 4.5))
    for label, y in series.items():
        plt.plot(x, y, marker="o", label=label)
    if hline is not None:
        plt.axhline(hline[0], color="gray", ls="--", label=hline[1])
    if logx:
        plt.xscale("log")
    if logy:
        plt.yscale("log")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(OUT / (name + ".png"), dpi=150, bbox_inches="tight")
    plt.close()


def bar_plot(name, groups, series, ylabel, title):
    plt.figure(figsize=(8, 4.5))
    k = len(series)
    width = 0.8 / k
    x = np.arange(len(groups))
    for i, (label, vals) in enumerate(series.items()):
        plt.bar(x + i * width - 0.4 + width / 2, vals, width, label=label)
    plt.xticks(x, groups)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.savefig(OUT / (name + ".png"), dpi=150, bbox_inches="tight")
    plt.close()


def mean(xs):
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def candidate_sites(city, count, seed):
    rng = random.Random(seed)
    return rng.sample(city.nodes, min(count, len(city.nodes)))


def station_nodes(city):
    return sorted({city.snap(s["lat"], s["lon"]) for s in city._stations})


def fleet(homes):
    return [Ambulance(i + 1, h, h) for i, h in enumerate(homes)]


def demand_sample(city, pattern, count, seed):
    gen = IncidentGenerator(city.graph, city.nodes, pattern, seed=seed)
    counts = {}
    for n in gen.sample_nodes(count):
        counts[n] = counts.get(n, 0) + 1
    nodes = sorted(counts)
    return nodes, np.array([counts[n] for n in nodes], dtype=float)


def pct(x):
    return round(100 * x, 2)


# ------------------------------------------------------------------ E1: greedy vs exact
def e1(city, quick):
    """How close are greedy and local search to the exact optimum (brute force)?"""
    seeds = range(1, 3 if quick else 7)
    sizes = range(1, 5 if quick else 7)
    rows = []
    for target in (180.0, 300.0, TARGET):
        for seed in seeds:
            sites = candidate_sites(city, 26, seed)
            nodes, w = demand_sample(city, "clustered", 400, 100 + seed)
            inst = build_instance(city.graph, sites, nodes, w, target=target, t0=T0)
            for n in sizes:
                opt, g, lz, ls = brute_force(inst, n), greedy(inst, n), lazy_greedy(inst, n), local_search(inst, n)
                rows.append([target, seed, n, opt.value, g.value, ls.value,
                             round(g.value / opt.value, 4), round(ls.value / opt.value, 4),
                             round(opt.seconds, 4), round(g.seconds, 5), round(ls.seconds, 5),
                             opt.evals, g.evals, lz.evals])
    save("e1_greedy_vs_exact", ["target_s", "seed", "N", "opt", "greedy", "local", "greedy_ratio",
                                "local_ratio", "brute_s", "greedy_s", "local_s", "subsets",
                                "greedy_evals", "lazy_evals"], rows)
    ns = sorted({r[2] for r in rows})
    series = {
        "greedy / optimum (mean)": [mean([r[6] for r in rows if r[2] == n]) for n in ns],
        "greedy / optimum (worst)": [min(r[6] for r in rows if r[2] == n) for n in ns],
        "greedy + local search / optimum (mean)": [mean([r[7] for r in rows if r[2] == n]) for n in ns],
    }
    line_plot("e1_ratio", ns, series, "ambulances placed (N)", "coverage / optimal coverage",
              "Approximation quality (26 candidate sites)", hline=(1 - 1 / math.e, "worst-case bound 1-1/e"))
    line_plot("e1_runtime", ns, {
        "brute force": [mean([r[8] for r in rows if r[2] == n]) for n in ns],
        "greedy": [mean([r[9] for r in rows if r[2] == n]) for n in ns],
        "greedy + local search": [mean([r[9] + r[10] for r in rows if r[2] == n]) for n in ns]},
        "ambulances placed (N)", "seconds", "Exact vs approximate runtime", logy=True)
    print("e1 done: worst greedy ratio %.4f, worst local ratio %.4f" %
          (min(r[6] for r in rows), min(r[7] for r in rows)))


# ------------------------------------------------------------------ E2: scaling in S
def e2(city, quick):
    """Runtime and coverage of greedy / lazy greedy / local search as candidate sites grow."""
    N = 12
    counts = [100, 250, 500, 1000] if quick else [100, 250, 500, 1000, 2000, 4000]
    nodes, w = demand_sample(city, "clustered", 1500, 7)
    rng = np.random.default_rng(0)
    rows = []
    for S in counts:
        sites = candidate_sites(city, S, 11)
        t0 = time.perf_counter()
        inst = build_instance(city.graph, sites, nodes, w, target=TARGET, t0=T0)
        build = time.perf_counter() - t0
        g, lz, ls = greedy(inst, N), lazy_greedy(inst, N), local_search(inst, N)
        rnd = random_placement(inst, N, rng, trials=50)
        rows.append([S, inst.D, round(build, 3), round(g.seconds, 5), round(lz.seconds, 5),
                     round(ls.seconds, 4), g.evals, lz.evals, ls.evals, ls.info["swaps"],
                     pct(rnd.value / inst.total), pct(g.value / inst.total), pct(ls.value / inst.total),
                     round(mean_nearest_time(inst, g.chosen) / 60, 2),
                     round(mean_nearest_time(inst, ls.chosen) / 60, 2)])
    save("e2_scaling_sites", ["S", "D", "build_s", "greedy_s", "lazy_s", "local_s", "greedy_evals",
                              "lazy_evals", "local_evals", "swaps", "random_cov_pct", "greedy_cov_pct",
                              "local_cov_pct", "greedy_mean_min", "local_mean_min"], rows)
    S = [r[0] for r in rows]
    line_plot("e2_runtime", S, {"build time matrix": [r[2] for r in rows], "greedy": [r[3] for r in rows],
                                "lazy greedy": [r[4] for r in rows], "local search": [r[5] for r in rows]},
              "candidate sites S", "seconds", "Pre-positioning runtime (N=12, D=%d)" % rows[0][1],
              logx=True, logy=True)
    line_plot("e2_coverage", S, {"random": [r[10] for r in rows], "greedy": [r[11] for r in rows],
                                 "greedy + local search": [r[12] for r in rows]},
              "candidate sites S", "demand covered within 8 min (%)", "Coverage of 12 ambulances", logx=True)
    print("e2 done: coverage at S=%d random %.1f%% greedy %.1f%% local %.1f%%" %
          (S[-1], rows[-1][10], rows[-1][11], rows[-1][12]))


# ------------------------------------------------------------------ E3: placement -> response time
def e3(city, quick, patterns, n_amb=12, rate=8.0):
    """Do better posts give better simulated response times? Same incidents for every placement."""
    seeds = range(1, 3 if quick else 4)
    stations = station_nodes(city)
    all_rows, agg = [], []
    for pattern in patterns:
        train_nodes, train_w = demand_sample(city, pattern, 1200, 1000)
        test_nodes, test_w = demand_sample(city, pattern, 1500, 2000)
        rng = random.Random(5)
        random_homes = [rng.choice(city.nodes) for _ in range(n_amb)]
        sites = sorted(set(candidate_sites(city, 1500, 3)) | set(stations) | set(random_homes))
        inst = build_instance(city.graph, sites, train_nodes, train_w, target=TARGET, t0=T0)
        test = build_instance(city.graph, sites, test_nodes, test_w, target=TARGET, t0=T0)
        g = greedy(inst, n_amb)
        ls = local_search(inst, n_amb)
        placements = {
            "random posts": random_homes,
            "real stations": [stations[i % len(stations)] for i in range(n_amb)],
            "greedy": g.nodes(inst),
            "greedy + local search": ls.nodes(inst),
        }
        for name, homes in placements.items():
            idx = [sites.index(h) if h in sites else None for h in homes]
            if None in idx:
                cov_test, mean_test = float("nan"), float("nan")
            else:
                cov_test, mean_test = coverage_value(test, idx) / test.total, mean_nearest_time(test, idx) / 60
            per_seed = []
            for seed in seeds:
                inc = IncidentGenerator(city.graph, city.nodes, pattern, seed=seed).poisson(START, HOURS * 3600, rate)
                d = Dispatcher(city.graph, city.hospitals(), method="hungarian")
                res = Simulator(d, seed=seed).run(inc, fleet(homes))
                s = summarize(res, TARGET)
                per_seed.append(s)
                all_rows.append([pattern, name, seed, len(inc)] + [round(s[k], 4) for k in
                                 ("resp_mean", "resp_p90", "crit_mean", "crit_p90", "within_target",
                                  "utilization", "decision_p95_s")])
            m = {k: mean([s[k] for s in per_seed]) for k in per_seed[0]}
            agg.append([pattern, name, pct(cov_test), round(mean_test, 2), round(m["resp_mean"], 2),
                        round(m["resp_p90"], 2), round(m["crit_mean"], 2), pct(m["within_target"]),
                        pct(m["utilization"]), round(m["decision_p95_s"], 3)])
            print("  e3 %s / %s done" % (pattern, name), flush=True)
    for fname, header, rows in (
            ("e3_runs", ["pattern", "placement", "seed", "incidents", "resp_mean_min", "resp_p90_min",
                         "crit_mean_min", "crit_p90_min", "within_target", "utilization", "decision_p95_s"], all_rows),
            ("e3_placement", ["pattern", "placement", "demand_covered_pct", "mean_min_to_nearest_post",
                              "resp_mean_min", "resp_p90_min", "crit_mean_min", "within_8min_pct",
                              "utilization_pct", "decision_p95_s"], agg)):
        path = OUT / (fname + ".csv")
        old = []
        if path.exists():
            with open(path) as f:
                r = csv.reader(f)
                next(r, None)
                old = [row for row in r if row[0] not in patterns]
        save(fname, header, old + [list(map(str, r)) for r in rows])
    # plot from whatever is in the aggregate file
    with open(OUT / "e3_placement.csv") as f:
        r = csv.reader(f)
        next(r)
        data = list(r)
    pats = sorted({d[0] for d in data})
    names = ["random posts", "real stations", "greedy", "greedy + local search"]
    bar_plot("e3_resp_mean", pats, {n: [float([d for d in data if d[0] == p and d[1] == n][0][4]) for p in pats]
                                    for n in names}, "mean response time (min)",
             "Effect of ambulance posts on simulated response (12 ambulances)")
    bar_plot("e3_resp_p90", pats, {n: [float([d for d in data if d[0] == p and d[1] == n][0][5]) for p in pats]
                                   for n in names}, "90th percentile response time (min)",
             "Effect of ambulance posts, 90th percentile")


# ------------------------------------------------------------------ E4: dispatch methods under bursts
def e4(city, quick, n_amb=14):
    """Greedy vs Hungarian when calls arrive together (bursts), same incidents for all methods."""
    seeds = range(1, 4 if quick else 6)
    stations = station_nodes(city)
    homes = [stations[i % len(stations)] for i in range(n_amb)]
    rows, agg = [], []
    for method in ("greedy", "sorted_pairs", "hungarian"):
        per_seed = []
        for seed in seeds:
            gen = IncidentGenerator(city.graph, city.nodes, "clustered", seed=seed)
            inc = gen.bursts(START, HOURS * 3600, 3.0, size=(2, 4))
            inc += gen.poisson(START, HOURS * 3600, 3.0)
            inc.sort(key=lambda i: i.reported)
            for k, i in enumerate(inc):
                i.id = k + 1
            d = Dispatcher(city.graph, city.hospitals(), method=method)
            res = Simulator(d, seed=seed).run(inc, fleet(homes), batch_window=30.0)
            s = summarize(res, TARGET)
            per_seed.append(s)
            rows.append([method, seed, len(inc)] + [round(s[k], 4) for k in
                         ("resp_mean", "resp_p90", "crit_mean", "crit_p90", "minor_mean", "within_target",
                          "utilization", "decision_p95_s")])
        m = {k: mean([s[k] for s in per_seed]) for k in per_seed[0]}
        agg.append([method, round(m["resp_mean"], 2), round(m["resp_p90"], 2), round(m["crit_mean"], 2),
                    round(m["crit_p90"], 2), round(m["minor_mean"], 2), pct(m["within_target"]),
                    round(m["decision_mean_s"], 3), round(m["decision_p95_s"], 3)])
        print("  e4 %s done" % method, flush=True)
    save("e4_runs", ["method", "seed", "incidents", "resp_mean_min", "resp_p90_min", "crit_mean_min",
                     "crit_p90_min", "minor_mean_min", "within_target", "utilization", "decision_p95_s"], rows)
    save("e4_methods", ["method", "resp_mean_min", "resp_p90_min", "crit_mean_min", "crit_p90_min",
                        "minor_mean_min", "within_8min_pct", "decision_mean_s", "decision_p95_s"], agg)
    bar_plot("e4_methods", ["all (mean)", "all (p90)", "critical (mean)", "minor (mean)"],
             {a[0]: [a[1], a[2], a[3], a[5]] for a in agg}, "response time (min)",
             "Dispatch method under bursts of calls (14 ambulances)")


# ------------------------------------------------------------------ E5: graph size scaling
def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def e5(sizes, quick):
    header = ["nodes", "edges", "build_s", "dijkstra_ms", "astar_ms", "bidir_ms", "dijkstra_settled",
              "astar_settled", "bidir_settled", "dispatch_s", "prepos_matrix_s", "queries"]
    for n in sizes:
        (g, _), build = timed(lambda: (Graph.from_dict(build_city(n)), None))
        rng = random.Random(n)
        nodes = list(g.ids)
        router = Router(g)
        q = 40 if n <= 2000 else 20 if n <= 20000 else 10 if n <= 50000 else 6
        pairs = [(rng.choice(nodes), rng.choice(nodes)) for _ in range(q)]
        stats = {}
        for name in ("dijkstra", "astar", "bidirectional"):
            ms, settled = [], []
            for s, t in pairs:
                router.shortest_path(s, t, T0, name)
                ms.append(router.last["ms"])
                settled.append(router.last["settled"])
            stats[name] = (mean(ms), mean(settled))
        hosp = [Hospital("H%d" % k, rng.choice(nodes), 50, 10, True) for k in range(8)]
        times = []
        for rep in range(3):
            ambs = fleet([rng.choice(nodes) for _ in range(12)])
            inc = IncidentGenerator(g, nodes, "uniform", seed=rep).sample_nodes(4)
            from assignment.models import Incident
            batch = [Incident(i + 1, nd, 1 + i % 3, T0) for i, nd in enumerate(inc)]
            d = Dispatcher(g, [Hospital(h.name, h.node, h.capacity, h.occupied, h.trauma) for h in hosp])
            _, dt = timed(lambda: d.assign(batch, ambs, T0))
            times.append(dt)
        sites = rng.sample(nodes, 50)
        dem = rng.sample(nodes, 200)
        _, mt = timed(lambda: build_instance(g, sites, dem, target=TARGET, t0=T0))
        row = [len(g), len(g.eu), round(build, 2), round(stats["dijkstra"][0], 2), round(stats["astar"][0], 2),
               round(stats["bidirectional"][0], 2), round(stats["dijkstra"][1]), round(stats["astar"][1]),
               round(stats["bidirectional"][1]), round(mean(times), 3), round(mt, 3), q]
        merge_rows("e5_scaling", header, [row])
        print("  e5 n=%d done: %s" % (n, row), flush=True)
    with open(OUT / "e5_scaling.csv") as f:
        r = csv.reader(f)
        next(r)
        data = [[float(x) for x in row] for row in r]
    ns = [d[0] for d in data]
    line_plot("e5_query_ms", ns, {"Dijkstra": [d[3] for d in data], "A*": [d[4] for d in data],
                                  "bidirectional": [d[5] for d in data]},
              "graph nodes", "ms per shortest-path query", "Routing query time vs graph size", logx=True, logy=True)
    line_plot("e5_dispatch_s", ns, {"dispatch decision (4 calls, 12 ambulances, 8 hospitals)": [d[9] for d in data]},
              "graph nodes", "seconds", "Dispatch decision time vs graph size", logx=True, logy=True,
              hline=(1.0, "1 second target"))
    if len(data) >= 3:
        lx = np.log(ns)
        fits = []
        for label, col in (("dijkstra", 3), ("astar", 4), ("bidirectional", 5), ("dispatch", 9),
                           ("dijkstra_settled", 6), ("astar_settled", 7)):
            slope = float(np.polyfit(lx, np.log([d[col] for d in data]), 1)[0])
            fits.append([label, round(slope, 3)])
        save("e5_slopes", ["measure", "loglog_slope"], fits)
        print("  slopes:", fits)


# ------------------------------------------------------------------ E6: disruptions and rerouting
def e6(city, quick):
    """Repair (local detour) vs full recompute after a closure or congestion on an en-route path."""
    seeds = range(1, 3 if quick else 6)
    stations = station_nodes(city)
    homes = [stations[i % len(stations)] for i in range(12)]
    ev, rows = [], []
    for seed in seeds:
        inc = IncidentGenerator(city.graph, city.nodes, "uniform", seed=seed).poisson(START, HOURS * 3600, 10)
        for rate in (0.0, 12.0):
            for strategy in (("repair",) if rate == 0 else ("repair", "full")):
                d = Dispatcher(city.graph, city.hospitals(), method="hungarian")
                res = Simulator(d, seed=seed).run(inc, fleet(homes), disruption_rate=rate,
                                                  reroute_strategy=strategy, compare_full=(strategy == "repair"))
                s = summarize(res, TARGET)
                rows.append([seed, rate, strategy, len(res.disruptions), round(s["resp_mean"], 3),
                             round(s["resp_p90"], 3), pct(s["within_target"])])
                if strategy == "repair":
                    for r in res.disruptions:
                        ev.append([seed, r["kind"], r["action"], r["settled"], round(r["ms"], 3),
                                   r["settled_full"], round(r["ms_full"], 3), round(r["eta_old_path"], 1),
                                   round(r["eta_new"], 1), round(r["eta_full"], 1)])
        print("  e6 seed %d done" % seed, flush=True)
    save("e6_events", ["seed", "kind", "action", "settled_repair", "ms_repair", "settled_full", "ms_full",
                       "eta_old_path_s", "eta_repair_s", "eta_full_s"], ev)
    save("e6_runs", ["seed", "disruptions_per_hour", "strategy", "events", "resp_mean_min", "resp_p90_min",
                     "within_8min_pct"], rows)
    fin = [e for e in ev if math.isfinite(float(e[9])) and float(e[9]) > 0]
    if fin:
        gap = [float(e[8]) / float(e[9]) - 1 for e in fin]
        speed = [float(e[6]) / max(float(e[4]), 1e-9) for e in fin]
        saved = [(float(e[7]) - float(e[8])) for e in fin if math.isfinite(float(e[7]))]
        actions = {}
        for e in fin:
            actions[e[2].split(" ")[0]] = actions.get(e[2].split(" ")[0], 0) + 1
        save("e6_summary", ["measure", "value"], [
            ["events", len(fin)], ["actions", ";".join("%s=%d" % kv for kv in sorted(actions.items()))],
            ["mean_ms_repair", round(mean([float(e[4]) for e in fin]), 3)],
            ["mean_ms_full", round(mean([float(e[6]) for e in fin]), 3)],
            ["mean_settled_repair", round(mean([float(e[3]) for e in fin]), 1)],
            ["mean_settled_full", round(mean([float(e[5]) for e in fin]), 1)],
            ["mean_eta_gap_pct_repair_vs_full", round(100 * mean(gap), 3)],
            ["max_eta_gap_pct_repair_vs_full", round(100 * max(gap), 3)],
            ["mean_seconds_saved_vs_keeping_old_path", round(mean(saved), 1) if saved else "n/a"]])
        plt.figure(figsize=(7, 4.5))
        plt.scatter([float(e[5]) for e in fin], [float(e[3]) for e in fin], s=14, alpha=0.6)
        m = max(max(float(e[5]) for e in fin), max(float(e[3]) for e in fin))
        plt.plot([0, m], [0, m], "k--", lw=1, label="same work")
        plt.xlabel("nodes settled, full A*")
        plt.ylabel("nodes settled, repair")
        plt.title("Rerouting cost: repair vs full recompute")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(OUT / "e6_reroute_cost.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("  e6: mean eta gap repair vs full %.3f%%, mean settled repair %.0f vs full %.0f" %
              (100 * mean(gap), mean([float(e[3]) for e in fin]), mean([float(e[5]) for e in fin])))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="e1,e2,e3,e4,e5,e6")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--pattern", default="uniform,clustered")
    ap.add_argument("--sizes", default=None, help="e5 graph sizes, e.g. 1000,10000,100000")
    ap.add_argument("--data", default=None)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    todo = a.only.split(",")
    city = City(a.data) if any(x in todo for x in ("e1", "e2", "e3", "e4", "e6")) else None
    t0 = time.time()
    if "e1" in todo:
        e1(city, a.quick)
    if "e2" in todo:
        e2(city, a.quick)
    if "e3" in todo:
        e3(city, a.quick, a.pattern.split(","))
    if "e4" in todo:
        e4(city, a.quick)
    if "e5" in todo:
        sizes = [int(x) for x in a.sizes.split(",")] if a.sizes else \
            ([1000, 5000, 20000] if a.quick else [1000, 2000, 5000, 10000, 20000, 50000, 100000])
        e5(sizes, a.quick)
    if "e6" in todo:
        e6(city, a.quick)
    print("finished in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
