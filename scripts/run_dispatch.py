# Demo: one batch of calls, greedy vs Hungarian, a road closure, and a map
#   python scripts/run_dispatch.py --incidents 6 --ambulances 8
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from assignment import Dispatcher
from assignment.data import City
from assignment.models import WEIGHT


def draw(city, incidents, ambulances, result, out):
    g = city.graph
    fig, ax = plt.subplots(figsize=(10, 10))
    lines = [[(g.lon[u], g.lat[u]), (g.lon[v], g.lat[v])] for u, v in zip(g.eu, g.ev)]
    ax.add_collection(LineCollection(lines, colors="#cccccc", linewidths=0.4))

    def xy(nodes):
        pts = [g.node_xy(n) for n in nodes]
        return [p[1] for p in pts], [p[0] for p in pts]

    for r in result:
        ax.plot(*xy(r.path), color="tab:blue", linewidth=2)
        if r.hospital_path:
            ax.plot(*xy(r.hospital_path), color="tab:green", linewidth=1.5, linestyle="--")
    ax.scatter(*xy([a.node for a in ambulances]), c="tab:blue", marker="s", label="ambulance", zorder=3)
    ax.scatter(*xy([i.node for i in incidents]), c="tab:red", marker="x", label="incident", zorder=4)
    ax.scatter(*xy([h.node for h in city.hospitals()]), c="tab:green", marker="+", label="hospital", zorder=3)
    ax.autoscale()
    ax.legend()
    ax.set_title("Dispatch result (blue: to patient, green: to hospital)")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="folder with Person A's json files")
    ap.add_argument("--incidents", type=int, default=6)
    ap.add_argument("--ambulances", type=int, default=8)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    city = City(args.data)
    calls = city.incidents(args.incidents, seed=args.seed)
    by_id = {c.id: c for c in calls}
    print("roads: %d nodes, hospitals: %d" % (len(city.graph), len(city.hospitals())))
    for method in ("greedy", "hungarian"):
        fleet = city.ambulances(args.ambulances, seed=args.seed)
        d = Dispatcher(city.graph, city.hospitals(), method=method)
        result = d.assign(calls, fleet)
        print("\n%s" % method)
        for r in result:
            print("  call %2d (severity %d) <- ambulance %2d  %5.1f min  -> %s" % (
                r.incident, by_id[r.incident].severity, r.ambulance, r.eta / 60, r.hospital))
        print("  weighted total: %.1f" % (sum(WEIGHT[by_id[r.incident].severity] * r.eta for r in result) / 60))

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    draw(city, calls, city.ambulances(args.ambulances, seed=args.seed), result, out / "dispatch_map.png")

    # close one road on the longest route and repair it
    r = max(result, key=lambda r: len(r.path))
    if len(r.path) > 4:
        j = len(r.path) // 2
        u, v = r.path[j], r.path[j + 1]
        now = calls[0].reported
        city.graph.close_road(u, v)
        new = d.reroute(r, r.path[1], now)
        if new.path:
            print("\nroad %s-%s closed: new ETA %.1f min (%s)" % (u, v, new.eta / 60, new.info["action"]))
        else:
            print("\nroad %s-%s closed: no other way, dispatch another ambulance" % (u, v))
    print("map saved to results/dispatch_map.png")


if __name__ == "__main__":
    main()
