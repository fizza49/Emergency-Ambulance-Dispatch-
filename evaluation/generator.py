"""Incident generator: uniform or clustered locations, rush-hour arrival rate, bursts.

Arrivals follow a non-homogeneous Poisson process (thinning). The rate is scaled by
rush_factor(t), which has the same morning/evening peaks as the traffic profile in
dispatch/graph.py, so more calls arrive exactly when the roads are slowest.
"""
import math

import numpy as np

from assignment.models import Incident


def _bump(h, centre, width):
    return math.exp(-0.5 * ((h - centre) / width) ** 2)


def rush_factor(t):
    """Arrival-rate multiplier at clock time t (seconds since midnight). 1.0 off-peak."""
    h = (t / 3600.0) % 24
    return 1.0 + 0.8 * (_bump(h, 8.5, 1.1) + 0.9 * _bump(h, 17.5, 1.4))


RUSH_MAX = max(rush_factor(m * 60.0) for m in range(1440))


class IncidentGenerator:
    """pattern: "uniform" (every road node equally likely) or "clustered"
    (hotspots: Gaussian blobs around random centres plus a uniform background)."""

    def __init__(self, graph, nodes, pattern="uniform", seed=0, hotspots=5,
                 sigma_m=2500.0, background=0.1, severity_mix=(2, 3, 5)):
        if pattern not in ("uniform", "clustered"):
            raise ValueError("pattern must be 'uniform' or 'clustered'")
        self.g, self.nodes, self.pattern = graph, list(nodes), pattern
        self.rng = np.random.default_rng(seed)
        self.severity_mix = np.array(severity_mix, dtype=float) / sum(severity_mix)
        self.background = background
        n = len(self.nodes)
        idx = [graph.index[v] for v in self.nodes]
        self._x = np.array([graph.px[i] for i in idx])
        self._y = np.array([graph.py[i] for i in idx])
        self.centres, self._probs = [], None
        if pattern == "clustered":
            picks = self.rng.choice(n, size=min(hotspots, n), replace=False)
            self.centres = [self.nodes[i] for i in picks]
            probs = []
            for c in picks:
                d2 = (self._x - self._x[c]) ** 2 + (self._y - self._y[c]) ** 2
                p = np.exp(-d2 / (2 * sigma_m ** 2))
                probs.append(p / p.sum())
            self._probs = np.array(probs)

    # ---- locations ---------------------------------------------------------
    def sample_nodes(self, k):
        n = len(self.nodes)
        if k <= 0:
            return []
        if self.pattern == "uniform":
            return [self.nodes[i] for i in self.rng.integers(0, n, size=k)]
        out = []
        comp = self.rng.choice(len(self._probs) + 1, size=k,
                               p=[(1 - self.background) / len(self._probs)] * len(self._probs)
                               + [self.background])
        for c in comp:
            i = self.rng.integers(0, n) if c == len(self._probs) else \
                self.rng.choice(n, p=self._probs[c])
            out.append(self.nodes[i])
        return out

    def sample_severities(self, k):
        return [int(s) for s in self.rng.choice([1, 2, 3], size=k, p=self.severity_mix)]

    def _make(self, times, nodes=None):
        times = sorted(times)
        nodes = nodes if nodes is not None else self.sample_nodes(len(times))
        sev = self.sample_severities(len(times))
        return [Incident(i + 1, nodes[i], sev[i], float(times[i])) for i in range(len(times))]

    # ---- arrival processes -------------------------------------------------
    def poisson(self, start, duration, rate_per_hour, rush=True):
        """Incidents in [start, start+duration). rate_per_hour is the off-peak rate."""
        lam_max = rate_per_hour / 3600.0 * (RUSH_MAX if rush else 1.0)
        t, times = start, []
        while True:
            t += self.rng.exponential(1.0 / lam_max)
            if t >= start + duration:
                break
            keep = (rush_factor(t) / RUSH_MAX) if rush else 1.0
            if self.rng.random() < keep:
                times.append(t)
        return self._make(times)

    def bursts(self, start, duration, bursts_per_hour, size=(2, 5), spread_m=1500.0):
        """Several calls at (almost) the same moment near one place (crash, fire, crowd).
        Calls of a burst share a reported time, so the dispatcher gets a real batch."""
        times, nodes = [], []
        t = start
        lam = bursts_per_hour / 3600.0
        while True:
            t += self.rng.exponential(1.0 / lam)
            if t >= start + duration:
                break
            k = int(self.rng.integers(size[0], size[1] + 1))
            centre = self.sample_nodes(1)[0]
            ci = self.nodes.index(centre)
            d2 = (self._x - self._x[ci]) ** 2 + (self._y - self._y[ci]) ** 2
            p = np.exp(-d2 / (2 * spread_m ** 2))
            p /= p.sum()
            for i in self.rng.choice(len(self.nodes), size=k, p=p):
                times.append(t)
                nodes.append(self.nodes[i])
        order = sorted(range(len(times)), key=lambda i: times[i])
        return self._make([times[i] for i in order], [nodes[i] for i in order])
