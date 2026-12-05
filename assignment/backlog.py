# Hard sub-problem: more incidents than ambulances, so each ambulance serves a
# sequence of incidents. Minimising total severity-weighted arrival time is a
# multi-vehicle weighted latency problem, which is NP-hard.
#
# start[a][i]  seconds from ambulance a to incident i
# between[i][j] seconds from finishing incident i to reaching incident j
# service      fixed seconds spent at each incident
#
# exact_dp: exact, for small n. heuristic: greedy insertion + local search.
# Both return (total_weighted_arrival, routes).
import math


def route_cost(a, route, start, between, weight, service):
    t, total, prev = 0.0, 0.0, None
    for i in route:
        t += start[a][i] if prev is None else service + between[prev][i]
        total += weight[i] * t
        prev = i
    return total


def total_cost(routes, start, between, weight, service):
    return sum(route_cost(a, r, start, between, weight, service) for a, r in enumerate(routes))


def exact_dp(start, between, weight, service=600.0):
    # O(A * 2^n * n^2) per ambulance + O(A * 3^n) to split work between ambulances.
    n, fleet = len(weight), len(start)
    if n > 12:
        raise ValueError("exact_dp is limited to 12 incidents")
    if fleet == 0:
        return (0.0, []) if n == 0 else (math.inf, [])
    full = (1 << n) - 1

    # For each ambulance and each target subset, compute the best order and cost
    # of serving *exactly* that subset (single-vehicle Held-Karp).
    single, orders = [], []
    for a in range(fleet):
        # dp[mask][last] = (cost, time_at_last)
        # We track both because the cost of the NEXT step depends on arrival time.
        dp = [dict() for _ in range(full + 1)]
        par = [dict() for _ in range(full + 1)]
        
        # Base case: Ambulance 'a' goes directly to incident 'i'
        for i in range(n):
            m = 1 << i
            dp[m][i] = (start[a][i] * weight[i], start[a][i])
            
        for mask in range(1, full + 1):
            if not dp[mask]:
                continue
            for last, (cost, time_last) in list(dp[mask].items()):
                for j in range(n):
                    if mask >> j & 1:
                        continue
                    nm = mask | (1 << j)
                    travel_time = service + between[last][j]
                    arrive_j = time_last + travel_time
                    new_cost = cost + arrive_j * weight[j]
                    
                    # Keep the best (lowest cost) way to reach this state
                    if j not in dp[nm] or new_cost < dp[nm][j][0]:
                        dp[nm][j] = (new_cost, arrive_j)
                        par[nm][j] = last
                        
        best = [math.inf] * (full + 1)
        order = [[] for _ in range(full + 1)]
        best[0] = 0.0
        
        for target in range(1, full + 1):
            if not dp[target]:
                continue
            end = min(dp[target], key=lambda i: dp[target][i][0])
            best[target] = dp[target][end][0]
            
            # Reconstruct the route
            seq, mask, node = [], target, end
            while node is not None:
                seq.append(node)
                prev = par[mask].get(node)
                mask ^= 1 << node
                node = prev
            seq.reverse()
            order[target] = seq
            
        single.append(best)
        orders.append(order)

    # Split the incident set between ambulances (set-partition DP over subsets).
    dp = [math.inf] * (full + 1)
    dp[0] = 0.0
    choice = []
    for a in range(fleet):
        new, pick = [math.inf] * (full + 1), [0] * (full + 1)
        for mask in range(full + 1):
            sub = mask
            while True:
                prev = mask ^ sub
                c = dp[prev] + single[a][sub]
                if c < new[mask]:
                    new[mask], pick[mask] = c, sub
                if sub == 0:
                    break
                sub = (sub - 1) & mask
        dp = new
        choice.append(pick)

    routes, mask = [[] for _ in range(fleet)], full
    for a in range(fleet - 1, -1, -1):
        sub = choice[a][mask]
        routes[a] = orders[a][sub]
        mask ^= sub
    return dp[full], routes


def insertion(start, between, weight, service=600.0):
    # take incidents by weight, put each where it raises the total the least
    if not start:
        return (0.0, []) if not weight else (math.inf, [])
    routes = [[] for _ in start]
    for i in sorted(range(len(weight)), key=lambda i: (-weight[i], i)):
        best = None
        for a, r in enumerate(routes):
            old = route_cost(a, r, start, between, weight, service)
            for p in range(len(r) + 1):
                inc = route_cost(a, r[:p] + [i] + r[p:], start, between, weight, service) - old
                if best is None or inc < best[0]:
                    best = (inc, a, p)
        if best is not None:
            routes[best[1]].insert(best[2], i)
    return total_cost(routes, start, between, weight, service), routes


def heuristic(start, between, weight, service=600.0, max_rounds=200):
    # insertion followed by "move one incident to a better place" local search
    if not start:
        return (0.0, []) if not weight else (math.inf, [])
    cost, routes = insertion(start, between, weight, service)
    for _ in range(max_rounds):
        improved = False
        for i in range(len(weight)):
            base = [[x for x in r if x != i] for r in routes]
            for a in range(len(base)):
                for p in range(len(base[a]) + 1):
                    cand = [list(r) for r in base]
                    cand[a].insert(p, i)
                    c = total_cost(cand, start, between, weight, service)
                    if c < cost - 1e-6:
                        cost, routes, improved = c, cand, True
        if not improved:
            break
    return cost, routes