# Assignment algorithms on a cost matrix. cost[i][j] = incident i, ambulance j.
# Rows must already be in priority order. math.inf means unreachable.
# All return a sorted list of (row, column) pairs.
import math
from itertools import permutations

BIG = 1e12   # stands for "unreachable" inside the solver


def hungarian(cost):
    # Kuhn-Munkres with potentials, O(n^2 m) for n <= m
    if not cost or not cost[0]:
        return []
    flipped = len(cost) > len(cost[0])
    a = [list(c) for c in zip(*cost)] if flipped else cost
    a = [[min(c, BIG) for c in row] for row in a]
    n, m = len(a), len(a[0])
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    match, way = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        slack = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = match[j0], math.inf, 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < slack[j]:
                    slack[j], way[j] = cur, j0
                if slack[j] < delta:
                    delta, j1 = slack[j], j
            for j in range(m + 1):
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:
            match[j0] = match[way[j0]]
            j0 = way[j0]
    pairs = [(match[j] - 1, j - 1) for j in range(1, m + 1) if match[j]]
    if flipped:
        pairs = [(c, r) for r, c in pairs]
    return sorted((r, c) for r, c in pairs if cost[r][c] < BIG)


def greedy(cost):
    # each incident, in priority order, takes the nearest free ambulance
    used, out = set(), []
    for i, row in enumerate(cost):
        options = [(c, j) for j, c in enumerate(row) if j not in used and c < BIG]
        if options:
            j = min(options)[1]
            used.add(j)
            out.append((i, j))
    return out


def sorted_pairs(cost):
    # sort every (cost, incident, ambulance) triple and take them cheapest first
    triples = sorted((c, i, j) for i, row in enumerate(cost) for j, c in enumerate(row) if c < BIG)
    rows, cols, out = set(), set(), []
    for _, i, j in triples:
        if i not in rows and j not in cols:
            rows.add(i)
            cols.add(j)
            out.append((i, j))
    return sorted(out)


def brute_force(cost):
    # exact oracle for small matrices, used to verify hungarian
    n, m = len(cost), len(cost[0])
    if n == 0 or m == 0:
        return []
    best, best_total = None, math.inf
    if n <= m:
        options = ([(i, j) for i, j in enumerate(p)] for p in permutations(range(m), n))
    else:
        options = ([(i, j) for j, i in enumerate(p)] for p in permutations(range(n), m))
    for pairs in options:
        total = sum(min(cost[i][j], BIG) for i, j in pairs)
        if total < best_total:
            best, best_total = pairs, total
    return sorted((i, j) for i, j in (best or []) if cost[i][j] < BIG)


METHODS = {"greedy": greedy, "sorted_pairs": sorted_pairs, "hungarian": hungarian}