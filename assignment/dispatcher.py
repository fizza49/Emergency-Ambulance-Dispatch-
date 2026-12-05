# Dispatcher: candidates from the spatial index, ETAs from Person A's router,
# matching by greedy or Hungarian, then a hospital with a free bed
import math

from dispatch.routing import Route, Router

from .incident_queue import IncidentQueue
from .matching import BIG, METHODS
from .models import Assignment, State, WEIGHT
from .spatial import GridIndex
from .backlog import heuristic, exact_dp

class Dispatcher:
    def __init__(self, graph, hospitals=(), router=None, method="hungarian", candidates=5,
                 index=GridIndex):
        self.graph = graph
        self.router = router or Router(graph)
        self.hospitals = list(hospitals)
        self.method = method
        self.candidates = candidates
        self.index = index
        self.queue = IncidentQueue()

    def eta(self, src, dst, time):
        return self.router.shortest_path(src, dst, time)

    def _xy(self, node):
        i = self.graph.index[node]
        return self.graph.px[i], self.graph.py[i]

    def cost_matrix(self, incidents, ambulances, time):
        by_id = {a.id: a for a in ambulances}
        index = self.index([self._xy(a.node) + (a.id,) for a in ambulances])
        column = {a.id: j for j, a in enumerate(ambulances)}
        eta = [[math.inf] * len(ambulances) for _ in incidents]
        paths = {}
        for i, inc in enumerate(incidents):
            k = len(ambulances) if self.candidates is None else self.candidates
            x, y = self._xy(inc.node)
            found = False
            while not found and ambulances:
                for key in index.nearest(x, y, k):
                    j = column[key]
                    path, t = self.eta(by_id[key].node, inc.node, time)
                    if path:
                        eta[i][j], paths[(i, j)], found = t, path, True
                if k >= len(ambulances):
                    break
                k *= 2   
        return eta, paths

    def choose_hospital(self, inc, time):
        options = [h for h in self.hospitals if h.free_beds > 0 and (h.trauma or inc.severity > 1)]
        best = (None, None, math.inf)
        for h in options:
            path, t = self.eta(inc.node, h.node, time)
            if path and t < best[2]:
                best = (h, path, t)
        return best

    def assign(self, incidents, ambulances, time=None):
        free = [a for a in ambulances if a.free]
        if not incidents or not free:
            return []
        if time is None:
            time = max(i.reported for i in incidents)
            
        q = IncidentQueue()
        for inc in incidents:
            q.push(inc)
        order = [q.pop() for _ in range(len(q))]

        # NEW: If backlogs exist, trigger the heuristic/exact planner
        if len(order) > len(free):
            # We cap to top N so we don't blow up DP, then plan multi-routes
            order = order[:min(len(order), 20)]
            n = len(order)
            start = [[self.eta(a.node, inc.node, time)[1] for inc in order] for a in free]
            between = [[self.eta(order[i].node, order[j].node, time)[1] if i != j else 0.0 for j in range(n)] for i in range(n)]
            weight = [WEIGHT[inc.severity] for inc in order]
            
            if n <= 12:
                _, routes = exact_dp(start, between, weight)
            else:
                _, routes = heuristic(start, between, weight)
                
            out = []
            for a_idx, route in enumerate(routes):
                if not route:
                    continue
                amb = free[a_idx]
                # Just assign the first incident in their optimized sequence for this turn
                first_inc_idx = route[0]
                inc = order[first_inc_idx]
                
                path, t = self.eta(amb.node, inc.node, time)
                a = Assignment(inc.id, amb.id, t, path, version=self.graph.version)
                h, h_path, h_t = self.choose_hospital(inc, time + t)
                if h:
                    h.occupied += 1
                    a.hospital, a.hospital_path, a.hospital_eta = h.name, h_path, h_t
                amb.set_state(State.EN_ROUTE)
                out.append(a)
            return out

        # Normal assignment (1-to-1)
        order = order[:len(free)]
        eta, paths = self.cost_matrix(order, free, time)
        cost = [[WEIGHT[inc.severity] * t if t < math.inf else BIG for t in row] for inc, row in zip(order, eta)]
        pairs = METHODS[self.method](cost)
        
        if len(pairs) < len(order) and self.candidates is not None and self.candidates < len(free):
            full = Dispatcher(self.graph, router=self.router, candidates=None, index=self.index)
            eta, paths = full.cost_matrix(order, free, time)
            cost = [[WEIGHT[inc.severity] * t if t < math.inf else BIG for t in row] for inc, row in zip(order, eta)]
            pairs = METHODS[self.method](cost)
            
        out = []
        for i, j in pairs:
            inc, amb = order[i], free[j]
            a = Assignment(inc.id, amb.id, eta[i][j], paths[(i, j)], version=self.graph.version)
            h, path, t = self.choose_hospital(inc, time + a.eta)
            if h:
                h.occupied += 1
                a.hospital, a.hospital_path, a.hospital_eta = h.name, path, t
            amb.set_state(State.EN_ROUTE)
            out.append(a)
        return out

    def report(self, incident):
        self.queue.push(incident)

    def dispatch_waiting(self, ambulances, time):
        n = min(len(self.queue), sum(a.free for a in ambulances))
        batch = [self.queue.pop() for _ in range(n)]
        out = self.assign(batch, ambulances, time)
        served = {a.incident for a in out}
        for inc in batch:
            if inc.id not in served:
                self.queue.push(inc)
        return out

    def reroute(self, assignment, current_node, time, destination="patient"):
        path = assignment.path if destination == "patient" else assignment.hospital_path
        old = Route(list(path), 0.0, time, assignment.version)
        return self.router.reroute(old, current_node, time, "repair")

_default = None

def set_default_dispatcher(dispatcher):
    global _default
    _default = dispatcher

def assign(incidents, ambulances):
    if _default is None:
        raise RuntimeError("call set_default_dispatcher() first")
    return _default.assign(incidents, ambulances)