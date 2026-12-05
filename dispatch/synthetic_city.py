"""Synthetic Islamabad-Rawalpindi style road graph (jittered grid with a road hierarchy).

Same format as data/roads.json:
  nodes: [id, lat, lon]
  edges: [u, v, length_m, speed_kph, road_class, oneway_flag]   (flag 0 = both directions)
"""
import math
import random
from collections import deque

from .geo import haversine_m

BBOX = (33.52, 72.95, 33.78, 73.20)  # south, west, north, east
SPEED = {"trunk": 80.0, "primary": 60.0, "secondary": 50.0,
         "tertiary": 40.0, "unclassified": 35.0, "residential": 30.0}


def _line_class(i, side):
    if i == side // 2:
        return "trunk"
    if i % 24 == 0:
        return "primary"
    if i % 12 == 0:
        return "secondary"
    if i % 6 == 0:
        return "tertiary"
    if i % 3 == 0:
        return "unclassified"
    return "residential"


def build_city(target_nodes=4000, seed=7, bbox=BBOX):
    rng = random.Random(seed)
    s, w, n, e = bbox
    side = max(3, round(math.sqrt(target_nodes)))
    dlat, dlon = (n - s) / (side - 1), (e - w) / (side - 1)
    nodes = []
    for r in range(side):
        for c in range(side):
            jr = rng.uniform(-0.15, 0.15) if 0 < r < side - 1 else 0
            jc = rng.uniform(-0.15, 0.15) if 0 < c < side - 1 else 0
            nodes.append([r * side + c + 1, round(s + (r + jr) * dlat, 6),
                          round(w + (c + jc) * dlon, 6)])
    edges = []
    for r in range(side):
        for c in range(side):
            a = r * side + c
            for b, line in ((a + 1, r) if c + 1 < side else (None, 0),
                            (a + side, c) if r + 1 < side else (None, 0)):
                if b is None:
                    continue
                cls = _line_class(line, side)
                if cls == "residential" and rng.random() < 0.04:
                    continue  # missing street
                length = haversine_m(nodes[a][1], nodes[a][2], nodes[b][1], nodes[b][2])
                length *= 1 + rng.random() * 0.2
                speed = SPEED[cls] * rng.uniform(0.9, 1.1)
                edges.append([a + 1, b + 1, round(length, 1), round(speed, 1), cls, 0])
    # keep the largest connected component
    adj = {}
    for u, v, *_ in edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    best, seen = set(), set()
    for st in adj:
        if st in seen:
            continue
        comp, q = {st}, deque([st])
        while q:
            x = q.popleft()
            for y in adj[x]:
                if y not in comp:
                    comp.add(y)
                    q.append(y)
        seen |= comp
        if len(comp) > len(best):
            best = comp
    nodes = [nd for nd in nodes if nd[0] in best]
    edges = [ed for ed in edges if ed[0] in best and ed[1] in best]
    return {"source": "synthetic", "bbox": list(bbox), "nodes": nodes, "edges": edges}
