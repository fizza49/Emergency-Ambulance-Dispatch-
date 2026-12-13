"""Ambulance pre-positioning = maximum coverage (NP-hard).

Choose N posts out of S candidate sites so that the demand weight reachable within
the time target T is as large as possible. Site s covers demand point d when the
travel time s -> d (at departure time t0) is <= T.

Algorithms (all return a Placement):
  brute_force   exact, O(C(S, N) * D)
  greedy        (1 - 1/e)-approximation, O(N * S * D)  (lazy_greedy: same result, fewer evaluations)
  local_search  best-improvement single swaps, starts from greedy
"""
import heapq
import itertools
import math
import time as _time
from dataclasses import dataclass, field

import numpy as np

INF = math.inf


@dataclass
class CoverageInstance:
    sites: list              # node ids of candidate posts
    demand: list             # node ids of demand points
    weights: np.ndarray      # demand weight (expected calls) per demand point
    times: np.ndarray        # S x D travel seconds, capped at cap
    target: float            # T in seconds
    cap: float
    cover: np.ndarray = field(init=False)     # S x D bool
    coverf: np.ndarray = field(init=False)    # S x D float32 (for matrix-vector products)

    def __post_init__(self):
        self.cover = self.times <= self.target
        self.coverf = self.cover.astype(np.float32)

    @property
    def S(self):
        return len(self.sites)

    @property
    def D(self):
        return len(self.demand)

    @property
    def total(self):
        return float(self.weights.sum())


@dataclass
class Placement:
    chosen: list             # indices into instance.sites
    value: float             # covered demand weight
    seconds: float           # wall-clock time of the algorithm
    evals: int = 0           # number of coverage / gain evaluations
    info: dict = field(default_factory=dict)

    def nodes(self, inst):
        return [inst.sites[i] for i in self.chosen]


# ---------------------------------------------------------------- building
def bounded_dijkstra(g, s, cutoff, t0=0.0):
    """Travel time from dense node index s to every node within `cutoff` seconds,
    with the same time-dependent weights as the router. Returns {node: seconds}."""
    adj, base, cls, tables = g.adj, g.base, g.cls, g.tables
    dist, done = {s: 0.0}, set()
    heap = [(0.0, s)]
    last, mult = None, None
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        tm = int((t0 + d) // 60) % 1440
        if tm != last:
            mult, last = [tab[tm] for tab in tables], tm
        for v, e in adj[u]:
            w = base[e]
            if w == INF:
                continue
            nd = d + w * mult[cls[e]]
            if nd <= cutoff and nd < dist.get(v, INF):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return {u: dist[u] for u in done}


def build_instance(g, sites, demand_nodes, weights=None, target=480.0, t0=8.5 * 3600,
                   cap_factor=2.0):
    """Travel-time matrix site -> demand via one bounded Dijkstra per site.
    Times above cap_factor * target are stored as the cap (mean-time metric stays finite)."""
    cap = cap_factor * target
    D = len(demand_nodes)
    w = np.ones(D) if weights is None else np.asarray(weights, dtype=float)
    col = {g.index[v]: j for j, v in enumerate(demand_nodes)}
    times = np.full((len(sites), D), cap, dtype=np.float32)
    for i, s in enumerate(sites):
        for node, d in bounded_dijkstra(g, g.index[s], cap, t0).items():
            j = col.get(node)
            if j is not None:
                times[i, j] = d
    return CoverageInstance(list(sites), list(demand_nodes), w, times, float(target), cap)


def demand_from_incidents(incidents):
    """Aggregate incidents into (nodes, weights): weight = number of calls at that node."""
    counts = {}
    for inc in incidents:
        counts[inc.node] = counts.get(inc.node, 0) + 1
    nodes = sorted(counts)
    return nodes, np.array([counts[n] for n in nodes], dtype=float)


# ---------------------------------------------------------------- objective
def coverage_value(inst, chosen):
    if len(chosen) == 0:
        return 0.0
    return float(inst.weights @ inst.cover[list(chosen)].any(axis=0))


def mean_nearest_time(inst, chosen):
    """p-median objective: weighted mean over demand of the time to the closest post."""
    if len(chosen) == 0:
        return float(inst.cap)
    best = inst.times[list(chosen)].min(axis=0)
    return float(inst.weights @ best / inst.weights.sum())


# ---------------------------------------------------------------- algorithms
def brute_force(inst, n, max_combos=5_000_000):
    """Exact optimum by trying every N-subset. Only for small S and N."""
    n = min(n, inst.S)
    combos = math.comb(inst.S, n)
    if combos > max_combos:
        raise ValueError("brute force would test %d subsets (limit %d)" % (combos, max_combos))
    t0 = _time.perf_counter()
    best, best_val = (), -1.0
    w, cover = inst.weights, inst.cover
    for c in itertools.combinations(range(inst.S), n):
        v = w @ cover[list(c)].any(axis=0)
        if v > best_val:
            best, best_val = c, v
    return Placement(list(best), float(best_val), _time.perf_counter() - t0, combos)


def greedy(inst, n):
    """Pick the site with the largest marginal coverage, N times.
    Coverage is monotone submodular, so the result is >= (1 - 1/e) * OPT."""
    n = min(n, inst.S)
    t0 = _time.perf_counter()
    covered = np.zeros(inst.D, dtype=bool)
    chosen, evals = [], 0
    for _ in range(n):
        gains = inst.coverf @ (inst.weights * ~covered)
        evals += inst.S
        gains[chosen] = -1.0
        j = int(np.argmax(gains))
        chosen.append(j)
        covered |= inst.cover[j]
    return Placement(chosen, float(inst.weights @ covered), _time.perf_counter() - t0, evals)


def lazy_greedy(inst, n):
    """Same selection as greedy, but marginal gains are re-evaluated lazily:
    a stale gain is an upper bound (submodularity), so most sites are never re-evaluated."""
    n = min(n, inst.S)
    t0 = _time.perf_counter()
    covered = np.zeros(inst.D, dtype=bool)
    heap = [(-float(inst.weights @ inst.cover[i]), i, 0) for i in range(inst.S)]
    heapq.heapify(heap)
    evals, chosen = inst.S, []
    while len(chosen) < n and heap:
        negg, i, stamp = heapq.heappop(heap)
        if stamp == len(chosen):
            chosen.append(i)
            covered |= inst.cover[i]
        else:
            g = float(inst.weights @ (inst.cover[i] & ~covered))
            evals += 1
            heapq.heappush(heap, (-g, i, len(chosen)))
    return Placement(chosen, float(inst.weights @ covered), _time.perf_counter() - t0, evals)


def local_search(inst, n, start=None, max_passes=200):
    """Best-improvement swap local search. Each pass tries every (post in, site out) swap
    and applies the best one; stops at a swap-local optimum. Starts from greedy by default,
    so the result is never worse than greedy."""
    t0 = _time.perf_counter()
    first = start if start is not None else greedy(inst, n).chosen
    chosen = list(first)
    w = inst.weights
    counts = inst.cover[chosen].sum(axis=0).astype(np.int32)
    value = float(w @ (counts > 0))
    swaps, evals, passes = 0, 0, 0
    while passes < max_passes:
        passes += 1
        best_delta, best = 1e-9, None
        for pos, s in enumerate(chosen):
            cs = inst.cover[s]
            lose = float(w @ (cs & (counts == 1)))
            uncovered = (counts - cs) == 0
            gains = inst.coverf @ (w * uncovered)
            evals += inst.S
            gains[chosen] = -np.inf
            j = int(np.argmax(gains))
            delta = float(gains[j]) - lose
            if delta > best_delta:
                best_delta, best = delta, (pos, s, j)
        if best is None:
            break
        pos, s, j = best
        counts += inst.cover[j].astype(np.int32) - inst.cover[s].astype(np.int32)
        chosen[pos] = j
        value += best_delta
        swaps += 1
    value = float(w @ (counts > 0))
    return Placement(chosen, value, _time.perf_counter() - t0, evals,
                     {"swaps": swaps, "passes": passes})


def random_placement(inst, n, rng, trials=1):
    """Average-quality baseline: best-of-nothing, mean value of `trials` random N-subsets."""
    t0 = _time.perf_counter()
    vals, last = [], None
    for _ in range(trials):
        last = [int(i) for i in rng.choice(inst.S, size=min(n, inst.S), replace=False)]
        vals.append(coverage_value(inst, last))
    return Placement(last, float(np.mean(vals)), _time.perf_counter() - t0, trials)
