"""Routing engine: Dijkstra, A*, bidirectional Dijkstra and dynamic rerouting.

Public interface for the other modules (node ids are the ids in roads.json):

    router = Router(graph)
    path, eta = router.shortest_path(src, dst, time)   # eta in seconds, ([], inf) if unreachable
    router.update_edge(u, v, new_weight)               # seconds, math.inf closes the road

`time` is the clock time of departure in seconds since midnight.

Complexity (n nodes, m edges, binary heap): Dijkstra and A* are O((n+m) log n)
worst case; A* settles far fewer nodes in practice. Bidirectional Dijkstra
searches two balls of half the radius.
"""
import heapq
import math
import time as _time
from dataclasses import dataclass, field

INF = math.inf
heappush, heappop = heapq.heappush, heapq.heappop


@dataclass
class Route:
    path: list                 # node ids
    eta: float                 # seconds from t_start
    t_start: float
    version: int               # graph.version when computed
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------- helpers
def _rebuild(prev, s, t):
    path = [t]
    seen = {t}
    while path[-1] != s:
        p = prev.get(path[-1])
        if p is None or p in seen:
            return None
        path.append(p)
        seen.add(p)
    path.reverse()
    return path


def path_eta(g, path, t0=0.0):
    """Exact travel time (s) along a path of node ids, weights evaluated as the vehicle
    reaches each edge. inf if any edge on the path is closed."""
    idx = [g.index[x] for x in path]
    return _path_eta_idx(g, idx, t0)


def _path_eta_idx(g, idx, t0):
    d, base, cls, edge_ids = 0.0, g.base, g.cls, g.edge_ids
    last, mult = None, None
    for a, b in zip(idx, idx[1:]):
        tm = int((t0 + d) // 60) % 1440
        if tm != last:
            mult, last = [tab[tm] for tab in g.tables], tm
        w = min(base[e] * mult[cls[e]] for e in edge_ids[(a, b)])
        if w == INF:
            return INF
        d += w
    return d


# ---------------------------------------------------------------- algorithms
# All three work on dense indexes and return (path_idx | None, eta, settled).
def dijkstra(g, s, t, t0=0.0):
    if s == t:
        return [s], 0.0, 0
    adj, base, cls, tables = g.adj, g.base, g.cls, g.tables
    dist, prev, done = {s: 0.0}, {}, set()
    heap = [(0.0, s)]
    last, mult = None, None
    while heap:
        d, u = heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == t:
            return _rebuild(prev, s, t), d, len(done)
        tm = int((t0 + d) // 60) % 1440
        if tm != last:
            mult, last = [tab[tm] for tab in tables], tm
        for v, e in adj[u]:
            w = base[e]
            if w == INF:
                continue
            nd = d + w * mult[cls[e]]
            if nd < dist.get(v, INF):
                dist[v] = nd
                prev[v] = u
                heappush(heap, (nd, v))
    return None, INF, len(done)


def astar(g, s, t, t0=0.0):
    if s == t:
        return [s], 0.0, 0
    adj, base, cls, tables = g.adj, g.base, g.cls, g.tables
    px, py, k, hyp = g.px, g.py, g.k, math.hypot
    tx, ty = px[t], py[t]
    dist, prev, done = {s: 0.0}, {}, set()
    heap = [(k * hyp(px[s] - tx, py[s] - ty), 0.0, s)]
    last, mult = None, None
    while heap:
        _, d, u = heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == t:
            return _rebuild(prev, s, t), d, len(done)
        tm = int((t0 + d) // 60) % 1440
        if tm != last:
            mult, last = [tab[tm] for tab in tables], tm
        for v, e in adj[u]:
            w = base[e]
            if w == INF:
                continue
            nd = d + w * mult[cls[e]]
            if nd < dist.get(v, INF):
                dist[v] = nd
                prev[v] = u
                heappush(heap, (nd + k * hyp(px[v] - tx, py[v] - ty), nd, v))
    return None, INF, len(done)


def bidirectional(g, s, t, t0=0.0):
    """Bidirectional Dijkstra on the weights frozen at the departure time.

    A backward search cannot know the arrival time, so it needs static weights.
    The path is optimal for that snapshot and its eta is then re-evaluated
    exactly with the time-dependent weights (so eta >= the true optimum).
    """
    if s == t:
        return [s], 0.0, 0
    base, cls = g.base, g.cls
    mult = g.multipliers(t0)
    dist = ({s: 0.0}, {t: 0.0})
    prev = ({}, {})
    heaps = ([(0.0, s)], [(0.0, t)])
    adjs = (g.adj, g.radj)
    mu, meet, settled = INF, None, 0
    while heaps[0] and heaps[1]:
        if heaps[0][0][0] + heaps[1][0][0] >= mu:
            break
        side = 0 if len(heaps[0]) <= len(heaps[1]) else 1
        d, u = heappop(heaps[side])
        if d > dist[side].get(u, INF):
            continue
        settled += 1
        other = dist[1 - side]
        for v, e in adjs[side][u]:
            w = base[e]
            if w == INF:
                continue
            nd = d + w * mult[cls[e]]
            if nd < dist[side].get(v, INF):
                dist[side][v] = nd
                prev[side][v] = u
                heappush(heaps[side], (nd, v))
                if v in other and nd + other[v] < mu:
                    mu, meet = nd + other[v], v
    if meet is None:
        return None, INF, settled
    left = _rebuild(prev[0], s, meet)
    if left is None:
        return None, INF, settled
    right = [meet]
    seen = {meet}
    while right[-1] != t:
        nxt = prev[1].get(right[-1])
        if nxt is None or nxt in seen:
            return None, INF, settled
        right.append(nxt)
        seen.add(nxt)
    path = left + right[1:]
    return path, _path_eta_idx(g, path, t0), settled


ALGORITHMS = {"dijkstra": dijkstra, "astar": astar, "bidirectional": bidirectional}


def _detour(g, cur, rest, t):
    """Local repair. Search outward from `cur` (the node before the damaged road) and rejoin the old remaining path
    `rest` wherever that is cheapest (candidate = dist to rejoin node + old tail).
    Stops as soon as the next node is already costlier than the best candidate.
    Weights are frozen at time t. Returns (path_idx | None, settled)."""
    base, cls = g.base, g.cls
    mult = g.multipliers(t)
    n = len(rest)
    tail = [0.0] * n
    for j in range(n - 2, -1, -1):
        w = min(base[e] * mult[cls[e]] for e in g.edge_ids[(rest[j], rest[j + 1])])
        tail[j] = tail[j + 1] + w
    pos = {node: j for j, node in enumerate(rest) if tail[j] < INF}
    dist, prev = {cur: 0.0}, {}
    heap, best, best_node, settled = [(0.0, cur)], INF, None, 0
    while heap:
        d, u = heappop(heap)
        if d > dist.get(u, INF):
            continue
        if d >= best:
            break
        settled += 1
        if u in pos and d + tail[pos[u]] < best:
            best, best_node = d + tail[pos[u]], u
        for v, e in g.adj[u]:
            w = base[e]
            if w == INF:
                continue
            nd = d + w * mult[cls[e]]
            if nd < dist.get(v, INF):
                dist[v] = nd
                prev[v] = u
                heappush(heap, (nd, v))
    if best_node is None:
        return None, settled
    p = _rebuild(prev, cur, best_node)
    if p is None:
        return None, settled
    return p + rest[pos[best_node] + 1:], settled


# ---------------------------------------------------------------- router
class Router:
    def __init__(self, graph, algorithm="astar"):
        if not graph.ready:
            graph.finalize()
        self.g = graph
        self.algorithm = algorithm
        self.last = {}  # stats of the most recent call (for the experiments)

    def route(self, src, dst, time=0.0, algorithm=None):
        g, name = self.g, algorithm or self.algorithm
        s, t = g.index[src], g.index[dst]
        c0 = _time.perf_counter()
        path, eta, settled = ALGORITHMS[name](g, s, t, time)
        ms = (_time.perf_counter() - c0) * 1000
        self.last = {"algorithm": name, "settled": settled, "ms": ms}
        ids = [g.ids[i] for i in path] if path else []
        return Route(ids, eta, time, g.version, dict(self.last))

    def shortest_path(self, src, dst, time=0.0, algorithm=None):
        r = self.route(src, dst, time, algorithm)
        return r.path, r.eta

    def update_edge(self, u, v, new_weight, both=False):
        self.g.update_edge(u, v, new_weight, both)

    def reroute(self, route, current, time, strategy="repair"):
        """New route from `current` (a node on route.path) to the same destination.

        strategy "full"   : A* from the current node (always optimal).
        strategy "repair" : look at what changed since `route` was computed.
            - nothing worse on the remaining path and nothing got faster off
              it -> keep the path, no search (still optimal if the ambulance is
              on schedule, because only other paths can have changed, and only
              for the worse);
            - a road on the path got slower or closed -> keep the path up to that
              road and search a local detour from there that rejoins the old
              path (small search, may be slightly suboptimal);
            - a road got faster elsewhere -> full A* (a better path may exist).
        """
        g = self.g
        if not route.path:
            return Route([], INF, time, g.version, {"action": "empty", "settled": 0, "ms": 0.0})
        ci = g.index[current]
        idx = [g.index[x] for x in route.path]
        c0 = _time.perf_counter()
        action, settled, new = "full", 0, None
        if strategy == "repair" and ci in idx:
            rest = idx[idx.index(ci):]
            on_path = {(a, b): j for j, (a, b) in enumerate(zip(rest, rest[1:]))}
            first_bad, faster_elsewhere = None, False
            for _, e, old, nw in g.changes_since(route.version):
                j = on_path.get((g.eu[e], g.ev[e]))
                if j is not None:
                    if nw > old:
                        first_bad = j if first_bad is None else min(first_bad, j)
                elif nw < old:
                    faster_elsewhere = True
            if faster_elsewhere:
                action = "full (road got faster elsewhere)"
            elif first_bad is None:
                action, new = "kept", rest
            else:
                det, settled = _detour(g, rest[first_bad], rest[first_bad:], time)
                new = rest[:first_bad] + det if det else None
                action = "detour" if new else "full (no detour found)"
        if new is None:
            new, _, settled = astar(g, ci, idx[-1], time)
        ms = (_time.perf_counter() - c0) * 1000
        eta = _path_eta_idx(g, new, time) if new else INF
        info = {"action": action, "settled": settled, "ms": ms}
        self.last = info
        return Route([g.ids[i] for i in new] if new else [], eta, time, g.version, info)


# module-level functions with the signatures agreed in the team split
_default = None


def set_default_router(router):
    global _default
    _default = router


def shortest_path(src, dst, time=0.0):
    return _default.shortest_path(src, dst, time)


def update_edge(u, v, new_weight):
    _default.update_edge(u, v, new_weight)