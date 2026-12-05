# Load the data files made by Person A's code, and create the generated parts
import json
import random
import re
from pathlib import Path

from dispatch.graph import Graph 

from .models import Ambulance, Hospital, Incident

ROOT = Path(__file__).resolve().parent.parent

# names that suggest a place cannot take emergency patients (judged by name only)
NOT_EMERGENCY = re.compile(
    r"\b(clinics?|diagnostics?|dignostics?|laboratory|lab|dental|dentists?|eye|skin|kidney|"
    r"physiotherapy|rehab\w*|homo?eo\w*|veterinary|pharmacy|psychiatr\w*)\b", re.IGNORECASE)


def _read(path):
    if not path.exists():
        raise FileNotFoundError("%s not found. Copy the data folder from Person A into the project." % path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def largest_scc(g):
    # Kosaraju: nodes that can all reach each other (real roads have one-way streets)
    n = len(g)
    seen, order = [False] * n, []
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = True
        stack = [(s, iter(g.adj[s]))]
        while stack:
            u, it = stack[-1]
            for v, _ in it:
                if not seen[v]:
                    seen[v] = True
                    stack.append((v, iter(g.adj[v])))
                    break
            else:
                order.append(u)
                stack.pop()
    done, best = [False] * n, []
    for s in reversed(order):
        if done[s]:
            continue
        done[s] = True
        comp, stack = [], [s]
        while stack:
            u = stack.pop()
            comp.append(u)
            for v, _ in g.radj[u]:
                if not done[v]:
                    done[v] = True
                    stack.append(v)
        if len(comp) > len(best):
            best = comp
    return [g.ids[i] for i in best]


class City:
    def __init__(self, data_dir=None):
        d = Path(data_dir) if data_dir else ROOT / "data"
        _read_check = d / "roads.json"
        if not _read_check.exists():
            raise FileNotFoundError("%s not found. Copy the data folder from Person A into the project." % _read_check)
        self.graph = Graph.from_json(_read_check)
        self.nodes = largest_scc(self.graph)
        self._ok = set(self.nodes)
        listed = _read(d / "hospitals.json")["hospitals"]
        self._hospitals = [h for h in listed if not NOT_EMERGENCY.search(h["name"])]
        self.excluded = [h["name"] for h in listed if NOT_EMERGENCY.search(h["name"])]
        self._stations = _read(d / "stations.json")["stations"]

    def snap(self, lat, lon):
        # nearest road node that is connected both ways to the main network
        nid = self.graph.nearest_node(lat, lon)
        if nid in self._ok:
            return nid
        if not self.nodes:
            return nid
        def gap(n):
            a, b = self.graph.node_xy(n)
            return (a - lat) ** 2 + (b - lon) ** 2
        return min(self.nodes, key=gap)

    def hospitals(self):
        # fresh objects each call, so experiments do not share bed counts
        return [Hospital(h["name"], self.snap(h["lat"], h["lon"]), h["capacity"],
                         h["occupied"], h["trauma"]) for h in self._hospitals]

    def ambulances(self, count, seed=1):
        # based at real stations; extra ambulances reuse stations in turn
        rng = random.Random(seed)
        bases = [self.snap(s["lat"], s["lon"]) for s in self._stations]
        if not bases:
            bases = [h.node for h in self.hospitals()]
        rng.shuffle(bases)
        return [Ambulance(i + 1, bases[i % len(bases)], bases[i % len(bases)]) for i in range(count)]

    def incidents(self, count, seed=2, start=8.5 * 3600, spread=0.0):
        # generated: severity mix 20% critical, 30% serious, 50% minor
        rng = random.Random(seed)
        return [Incident(i + 1, rng.choice(self.nodes), rng.choices((1, 2, 3), (2, 3, 5))[0],
                         start + rng.uniform(0, spread)) for i in range(count)]