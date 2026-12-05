"""Road graph with time-dependent edge weights.

Units: lengths in metres, travel times in SECONDS, clock time in seconds since
midnight. Node ids are the original OSM / file ids; internally everything is
dense integer indexes (lists instead of dicts) for speed.

Edge weight at clock time t:

    w(e, t) = base[e] * profile[class(e)][minute(t)]

* base[e]    current free-flow travel time. Starts as length / speed, changed
             by update_edge() for closures (inf) or congestion.
* profile    rush-hour multiplier table per road class, always >= 1.

FIFO property: a vehicle that leaves later never arrives earlier (the profile
changes by a tiny fraction per minute compared with the edge time), so
Dijkstra / A* stay correct with time-dependent weights.

A* heuristic: h(v) = k * euclid(v, target) on projected metres, where
k = min over edges of base / euclid(u, v). Because the projected distance is a
metric, h is admissible and consistent by construction, whatever the length
data looks like, and update_edge() keeps k valid when an edge gets faster.
"""
import json
import math
from pathlib import Path

from .geo import project

INF = math.inf
ROAD_CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary",
                "unclassified", "residential"]
CLASS_INDEX = {c: i for i, c in enumerate(ROAD_CLASSES)}
DEFAULT_SPEED = {"motorway": 100.0, "trunk": 80.0, "primary": 60.0, "secondary": 50.0,
                 "tertiary": 40.0, "unclassified": 35.0, "residential": 30.0}
# extra delay at the worst of rush hour (0.9 means 90 % slower)
RUSH_PEAK = {"motorway": 0.35, "trunk": 0.6, "primary": 0.9, "secondary": 0.8,
             "tertiary": 0.5, "unclassified": 0.3, "residential": 0.15}
CELL = 500.0  # metres, spatial grid for nearest_node


def _bump(h, centre, width):
    return math.exp(-0.5 * ((h - centre) / width) ** 2)


def make_profile(peak):
    """1440 per-minute multipliers: morning peak ~08:30, evening peak ~17:30."""
    return [1.0 + peak * (_bump(m / 60.0, 8.5, 1.1) + 0.9 * _bump(m / 60.0, 17.5, 1.4))
            for m in range(1440)]


class Graph:
    def __init__(self):
        self.ids, self.index = [], {}
        self.lat, self.lon = [], []
        self.adj, self.radj = [], []          # per node: list of (neighbour, edge)
        self.eu, self.ev = [], []             # edge endpoints (dense indexes)
        self.length, self.cls = [], []
        self.free = []                        # original free-flow seconds
        self.base = []                        # current free-flow seconds (inf = closed)
        self.edge_ids = {}                    # (u, v) -> [edge, ...] (parallel edges)
        self.tables = [make_profile(RUSH_PEAK[c]) for c in ROAD_CLASSES]
        self.version = 0                      # bumped by every update_edge
        self.changes = []                     # (version, edge, old, new)
        self.k = INF
        self.px, self.py = [], []
        self._origin = (0.0, 0.0)
        self.grid, self._extent = {}, 0
        self.ready = False

    # ---- building -------------------------------------------------------
    def add_node(self, nid, lat, lon):
        if nid in self.index:
            return self.index[nid]
        i = len(self.ids)
        self.index[nid] = i
        self.ids.append(nid)
        self.lat.append(lat)
        self.lon.append(lon)
        self.adj.append([])
        self.radj.append([])
        return i

    def _add_directed(self, ui, vi, length, seconds, ci):
        e = len(self.eu)
        self.eu.append(ui)
        self.ev.append(vi)
        self.length.append(length)
        self.cls.append(ci)
        self.free.append(seconds)
        self.base.append(seconds)
        self.adj[ui].append((vi, e))
        self.radj[vi].append((ui, e))
        self.edge_ids.setdefault((ui, vi), []).append(e)

    def add_edge(self, u, v, length_m, speed_kph, road_class="residential", oneway=False):
        if u == v or u not in self.index or v not in self.index or length_m <= 0:
            return
        ci = CLASS_INDEX.get(road_class, CLASS_INDEX["residential"])
        speed = max(5.0, float(speed_kph) if speed_kph else DEFAULT_SPEED[ROAD_CLASSES[ci]])
        seconds = length_m / (speed / 3.6)
        ui, vi = self.index[u], self.index[v]
        self._add_directed(ui, vi, length_m, seconds, ci)
        if not oneway:
            self._add_directed(vi, ui, length_m, seconds, ci)
        self.ready = False

    def finalize(self):
        """Project nodes, compute heuristic scale k, build the nearest-node grid."""
        if not self.ids:
            self._origin = (0.0, 0.0)
            self.px, self.py = [], []
            self.grid, self._extent = {}, 0
            self.k = 0.0
            self.ready = True
            return self
        lat0 = sum(self.lat) / len(self.lat)
        lon0 = sum(self.lon) / len(self.lon)
        self._origin = (lat0, lon0)
        self.px, self.py = [], []
        for la, lo in zip(self.lat, self.lon):
            x, y = project(la, lo, lat0, lon0)
            self.px.append(x)
            self.py.append(y)
        self.k = INF
        for e in range(len(self.eu)):
            self._tighten_k(e, self.base[e])
        if not math.isfinite(self.k):
            self.k = 0.0
        self.grid = {}
        for i in range(len(self.ids)):
            self.grid.setdefault((int(self.px[i] // CELL), int(self.py[i] // CELL)), []).append(i)
        self._extent = int(max(max(self.px) - min(self.px), max(self.py) - min(self.py)) // CELL) + 2
        self.ready = True
        return self

    def _tighten_k(self, e, seconds):
        if not math.isfinite(seconds):
            return
        d = math.hypot(self.px[self.eu[e]] - self.px[self.ev[e]],
                       self.py[self.eu[e]] - self.py[self.ev[e]])
        if d > 1e-9:
            self.k = min(self.k, seconds / d)

    # ---- loading --------------------------------------------------------
    @classmethod
    def from_dict(cls, data):
        g = cls()
        for nid, lat, lon in data["nodes"]:
            g.add_node(nid, lat, lon)
        for u, v, length, speed, rclass, oneway in data["edges"]:
            g.add_edge(u, v, length, speed, rclass, bool(oneway))
        return g.finalize()

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    # ---- live updates ---------------------------------------------------
    def update_edge(self, u, v, new_weight, both=False):
        """Set the free-flow travel time (seconds) of edge u->v. inf closes it.

        The rush-hour profile is still applied on top of new_weight.
        """
        if not (new_weight >= 0):
            raise ValueError("new_weight must be >= 0 seconds (or math.inf)")
        ui, vi = self.index[u], self.index[v]
        key = (ui, vi)
        if key not in self.edge_ids:
            raise KeyError("no edge %s -> %s" % (u, v))
        targets = [key]
        if both:
            rkey = (vi, ui)
            if rkey in self.edge_ids:
                targets.append(rkey)
        for key in targets:
            for e in self.edge_ids[key]:
                old = self.base[e]
                if old == new_weight:
                    continue
                self.base[e] = new_weight
                self.version += 1
                self.changes.append((self.version, e, old, new_weight))
                self._tighten_k(e, new_weight)  # keeps the heuristic admissible

    def congest(self, u, v, factor, both=False):
        """Make u->v `factor` times slower than free flow (factor=1 restores)."""
        key = (self.index[u], self.index[v])
        base_free = min(self.free[e] for e in self.edge_ids[key])
        self.update_edge(u, v, base_free * factor, both)

    def close_road(self, u, v, both=True):
        self.update_edge(u, v, INF, both)

    def changes_since(self, version):
        out = []
        for c in reversed(self.changes):
            if c[0] <= version:
                break
            out.append(c)
        return out[::-1]

    # ---- helpers --------------------------------------------------------
    def multipliers(self, t):
        tm = int(t // 60) % 1440
        return [tab[tm] for tab in self.tables]

    def nearest_node(self, lat, lon):
        """Node id closest to a coordinate (used to snap incidents/ambulances)."""
        if not self.ids:
            raise ValueError("graph has no nodes")
        x, y = project(lat, lon, *self._origin)
        cx, cy = int(x // CELL), int(y // CELL)
        best, bd, r = None, INF, 0
        while r <= self._extent:
            for gx in range(cx - r, cx + r + 1):
                for gy in range(cy - r, cy + r + 1):
                    if max(abs(gx - cx), abs(gy - cy)) != r:
                        continue
                    for i in self.grid.get((gx, gy), ()):
                        d = math.hypot(self.px[i] - x, self.py[i] - y)
                        if d < bd:
                            best, bd = i, d
            if best is not None and bd <= r * CELL:
                break
            r += 1
        if best is None:
            best = min(range(len(self.ids)),
                       key=lambda i: (self.px[i] - x) ** 2 + (self.py[i] - y) ** 2)
        return self.ids[best]

    def node_xy(self, nid):
        i = self.index[nid]
        return self.lat[i], self.lon[i]

    def __len__(self):
        return len(self.ids)


def load_default_graph(root=None):
    """data/roads.json if it exists (real OSM), else a synthetic city."""
    root = Path(root) if root else Path(__file__).resolve().parent.parent
    f = root / "data" / "roads.json"
    if f.exists():
        return Graph.from_json(f)
    from .synthetic_city import build_city
    return Graph.from_dict(build_city(4000))