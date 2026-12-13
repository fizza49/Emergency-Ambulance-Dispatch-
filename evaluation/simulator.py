"""Event-driven simulator that ties Person A (routing) and Person B (dispatch) together.

Life of one call:
  arrive -> queued -> dispatched (B.dispatch_waiting, ETAs from A's router)
         -> at scene (response time is measured here) -> on scene for a while
         -> transport to hospital (if B found a bed) -> handover -> return to post -> available
A bed reserved by B is released after a random stay. A returning ambulance can be
re-dispatched; its position is then estimated along its return path.

Optional disruptions: at random times a road on an ambulance's remaining path is closed or
congested (graph.update_edge from A) and the ambulance is rerouted by A's router
("repair" = local detour, "full" = new A* search). The road is restored later.
"""
import heapq
import math
import random
import statistics
import time as _time
from dataclasses import dataclass, field

import numpy as np

from assignment.models import State
from dispatch.routing import Route, path_eta

INF = math.inf
# at equal times, free things up before new calls are looked at
PRIO = {"restore": 0, "bed": 0, "base": 1, "depart_hospital": 1, "hospital": 2,
        "leave_scene": 2, "scene": 2, "disrupt": 3, "arrive": 4, "flush": 5}


@dataclass
class SimResult:
    records: list = field(default_factory=list)         # one dict per served incident
    decisions: list = field(default_factory=list)       # (wall seconds, batch size)
    disruptions: list = field(default_factory=list)
    unserved: int = 0
    no_hospital: int = 0
    busy_seconds: float = 0.0
    n_ambulances: int = 0
    t_start: float = 0.0
    t_end: float = 0.0

    @property
    def utilization(self):
        span = max(self.t_end - self.t_start, 1.0)
        return self.busy_seconds / (self.n_ambulances * span) if self.n_ambulances else 0.0


class Simulator:
    def __init__(self, dispatcher, scene_time=(300.0, 600.0), handover=(300.0, 900.0),
                 bed_stay=(3600.0, 4 * 3600.0), seed=0):
        self.d = dispatcher
        self.g = dispatcher.graph
        self.router = dispatcher.router
        self.scene_time, self.handover, self.bed_stay = scene_time, handover, bed_stay
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------ helpers
    def _push(self, t, kind, *data):
        self._seq += 1
        heapq.heappush(self.heap, (t, PRIO[kind], self._seq, kind, data))

    def _position(self, a, t):
        st = self.st[a.id]
        path = st.get("ret_path")
        if not path or a.state != State.RETURNING:
            return a.node
        frac = min(1.0, max(0.0, (t - st["ret_start"]) / max(st["ret_eta"], 1e-9)))
        return path[int(round(frac * (len(path) - 1)))]

    def _begin_return(self, a, t, from_node):
        st = self.st[a.id]
        if st.get("busy_start") is not None:
            self.res.busy_seconds += t - st["busy_start"]
            st["busy_start"] = None
        a.set_state(State.RETURNING)
        a.node = from_node
        path, eta = self.router.shortest_path(from_node, a.home, t)
        st["token"] += 1
        if not path or eta == INF:
            path, eta = [from_node], 0.0
            a.node = a.home
        st["ret_path"], st["ret_start"], st["ret_eta"] = path, t, eta
        self._push(t + eta, "base", a.id, st["token"])

    def _hospital_node(self, name):
        for h in self.d.hospitals:
            if h.name == name:
                return h
        return None

    # ------------------------------------------------------------------ dispatch
    def _try_dispatch(self, t):
        while len(self.d.queue) > 0 and any(a.free for a in self.ambs):
            for a in self.ambs:
                if a.state == State.RETURNING:
                    a.node = self._position(a, t)
            t0 = _time.perf_counter()
            out = self.d.dispatch_waiting(self.ambs, t)
            wall = _time.perf_counter() - t0
            if not out:
                break
            self.res.decisions.append((wall, len(out)))
            for asg in out:
                a = self.amb_by_id[asg.ambulance]
                st = self.st[a.id]
                st["token"] += 1
                st["ret_path"] = None
                st["busy_start"] = t
                st.update(inc=self.inc_by_id[asg.incident], asg=asg, t_dispatch=t,
                          path=list(asg.path), version=asg.version, leg_start=t,
                          leg_eta=asg.eta, leg="to_scene", reroutes=0)
                if asg.hospital is None:
                    self.res.no_hospital += 1
                self._push(t + asg.eta, "scene", a.id, st["token"])

    # ------------------------------------------------------------------ events
    def _on_scene(self, t, aid, token):
        st = self.st[aid]
        if token != st["token"]:
            return
        inc, asg = st["inc"], st["asg"]
        self.res.records.append({
            "incident": inc.id, "severity": inc.severity, "reported": inc.reported,
            "dispatched": st["t_dispatch"], "wait": st["t_dispatch"] - inc.reported,
            "travel": t - st["t_dispatch"], "response": t - inc.reported,
            "ambulance": aid, "reroutes": st["reroutes"], "hospital": asg.hospital})
        st["leg"] = "on_scene"
        self.amb_by_id[aid].node = inc.node
        self._push(t + self.rng.uniform(*self.scene_time), "leave_scene", aid, token)

    def _on_leave_scene(self, t, aid, token):
        st = self.st[aid]
        if token != st["token"]:
            return
        a, asg = self.amb_by_id[aid], st["asg"]
        if asg.hospital is None:
            self._begin_return(a, t, st["inc"].node)
        else:
            a.set_state(State.TRANSPORTING)
            st["leg"] = "transport"
            self._push(t + asg.hospital_eta, "hospital", aid, token)

    def _on_hospital(self, t, aid, token):
        st = self.st[aid]
        if token != st["token"]:
            return
        a, asg = self.amb_by_id[aid], st["asg"]
        h = self._hospital_node(asg.hospital)
        a.node = h.node
        self._push(t + self.rng.uniform(*self.bed_stay), "bed", asg.hospital)
        self._push(t + self.rng.uniform(*self.handover), "depart_hospital", aid, token)

    def _on_depart(self, t, aid, token):
        st = self.st[aid]
        if token != st["token"]:
            return
        a = self.amb_by_id[aid]
        self._begin_return(a, t, a.node)

    def _on_base(self, t, aid, token):
        st = self.st[aid]
        if token != st["token"]:
            return
        a = self.amb_by_id[aid]
        a.node = a.home
        a.set_state(State.AVAILABLE)
        st["ret_path"] = None

    def _on_bed(self, t, name):
        h = self._hospital_node(name)
        if h is not None and h.occupied > 0:
            h.occupied -= 1

    # ------------------------------------------------------------------ disruptions
    def _on_disrupt(self, t):
        g = self.g
        cands = [a for a in self.ambs if a.state == State.EN_ROUTE
                 and self.st[a.id].get("leg") == "to_scene" and len(self.st[a.id]["path"]) >= 6]
        if not cands:
            return
        a = self.rng.choice(cands)
        st = self.st[a.id]
        path = st["path"]
        frac = min(0.95, max(0.0, (t - st["leg_start"]) / max(st["leg_eta"], 1e-9)))
        p = int(frac * (len(path) - 1))
        if p >= len(path) - 3:
            return
        q = self.rng.randint(p + 1, len(path) - 2)
        u, v = path[q], path[q + 1]
        closure = self.rng.random() < 0.5
        keys = [(g.index[u], g.index[v])] + ([(g.index[v], g.index[u])] if closure else [])
        saved = []
        for key in keys:
            if key in g.edge_ids:
                saved.append((g.ids[key[0]], g.ids[key[1]],
                              min(g.base[e] for e in g.edge_ids[key])))
        if closure:
            for x, y, _ in saved:
                g.update_edge(x, y, INF)
        else:
            x, y, old = saved[0]
            g.update_edge(x, y, old * 6.0)
        current = path[p]
        rest = path[p:]
        no_reroute = path_eta(g, rest, t)
        old_route = Route(list(rest), 0.0, t, st["version"])
        new = self.router.reroute(old_route, current, t, self.reroute_strategy)
        rec = {"time": t, "kind": "closure" if closure else "congestion",
               "action": new.info.get("action"), "settled": new.info.get("settled", 0),
               "ms": new.info.get("ms", 0.0), "eta_old_path": no_reroute,
               "eta_new": new.eta, "ok": bool(new.path)}
        if self.compare_full:
            full = self.router.reroute(old_route, current, t, "full")
            rec.update(eta_full=full.eta, ms_full=full.info.get("ms", 0.0),
                       settled_full=full.info.get("settled", 0))
        self.res.disruptions.append(rec)
        if new.path:
            st["path"], st["version"] = new.path, g.version
            st["leg_start"], st["leg_eta"] = t, new.eta
            st["token"] += 1
            st["reroutes"] += 1
            a.node = current
            self._push(t + new.eta, "scene", a.id, st["token"])
        else:   # no way around: reopen immediately
            for x, y, old in saved:
                g.update_edge(x, y, old)
            return
        self._push(t + self.restore_after, "restore", saved)

    def _on_restore(self, t, saved):
        for x, y, old in saved:
            self.g.update_edge(x, y, old)

    # ------------------------------------------------------------------ run
    def run(self, incidents, ambulances, disruption_rate=0.0, restore_after=1200.0,
            reroute_strategy="repair", compare_full=False, batch_window=0.0):
        """Simulate. incidents sorted by reported time.

        disruption_rate : road closures/congestions per hour (0 = none)
        compare_full    : at each disruption also compute the "full" reroute (not applied)
                          so the quality of the chosen strategy can be compared on the same state
        batch_window    : seconds the call centre waits to collect calls before dispatching
                          (0 = only calls with the same timestamp are dispatched together)
        """
        self.compare_full = compare_full
        self.batch_window, self._flush_pending = batch_window, False
        self.ambs = ambulances
        self.amb_by_id = {a.id: a for a in ambulances}
        self.inc_by_id = {i.id: i for i in incidents}
        self.st = {a.id: {"token": 0, "busy_start": None} for a in ambulances}
        self.heap, self._seq = [], 0
        self.res = SimResult(n_ambulances=len(ambulances))
        self.restore_after, self.reroute_strategy = restore_after, reroute_strategy
        if not incidents:
            return self.res
        t_first, t_last = incidents[0].reported, incidents[-1].reported
        self.res.t_start = t_first
        for inc in incidents:
            self._push(inc.reported, "arrive", inc)
        if disruption_rate > 0:
            t = t_first
            while True:
                t += self.rng.expovariate(disruption_rate / 3600.0)
                if t > t_last:
                    break
                self._push(t, "disrupt")
        handlers = {"scene": self._on_scene, "leave_scene": self._on_leave_scene,
                    "hospital": self._on_hospital, "depart_hospital": self._on_depart,
                    "base": self._on_base, "bed": self._on_bed, "disrupt": self._on_disrupt,
                    "restore": self._on_restore}
        now = t_first
        while self.heap:
            now, _, _, kind, data = heapq.heappop(self.heap)
            if kind == "arrive":
                self.d.report(data[0])
                while self.heap and self.heap[0][3] == "arrive" and self.heap[0][0] == now:
                    self.d.report(heapq.heappop(self.heap)[4][0])
                if self.batch_window > 0:
                    if not self._flush_pending:
                        self._flush_pending = True
                        self._push(now + self.batch_window, "flush")
                else:
                    self._try_dispatch(now)
                continue
            if kind == "flush":
                self._flush_pending = False
                self._try_dispatch(now)
                continue
            handlers[kind](now, *data)
            if kind in ("base", "depart_hospital", "leave_scene"):
                self._try_dispatch(now)
        self.res.t_end = max([r["response"] + r["reported"] for r in self.res.records] + [t_last])
        self.res.unserved = len(self.d.queue)
        return self.res


# ------------------------------------------------------------------ metrics
def _stats(xs):
    if not xs:
        return {"n": 0, "mean": float("nan"), "median": float("nan"),
                "p90": float("nan"), "max": float("nan")}
    a = np.array(xs, dtype=float)
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)), "max": float(a.max())}


def summarize(res, target=480.0):
    """Flat dict of the numbers used in the report. Times in minutes unless noted."""
    resp = [r["response"] / 60.0 for r in res.records]
    out = {"served": len(res.records), "unserved": res.unserved}
    s = _stats(resp)
    out.update({"resp_mean": s["mean"], "resp_median": s["median"],
                "resp_p90": s["p90"], "resp_max": s["max"]})
    for sev, name in ((1, "crit"), (2, "serious"), (3, "minor")):
        ss = _stats([r["response"] / 60.0 for r in res.records if r["severity"] == sev])
        out["%s_n" % name], out["%s_mean" % name], out["%s_p90" % name] = ss["n"], ss["mean"], ss["p90"]
    out["wait_mean_s"] = float(np.mean([r["wait"] for r in res.records])) if res.records else float("nan")
    out["within_target"] = (float(np.mean([r["response"] <= target for r in res.records]))
                            if res.records else float("nan"))
    crit = [r for r in res.records if r["severity"] == 1]
    out["crit_within_target"] = (float(np.mean([r["response"] <= target for r in crit]))
                                 if crit else float("nan"))
    out["utilization"] = res.utilization
    if res.decisions:
        w = np.array([d[0] for d in res.decisions])
        out.update({"decision_mean_s": float(w.mean()), "decision_p95_s": float(np.percentile(w, 95)),
                    "decision_max_s": float(w.max()), "decisions": len(w)})
    else:
        out.update({"decision_mean_s": float("nan"), "decision_p95_s": float("nan"),
                    "decision_max_s": float("nan"), "decisions": 0})
    out["no_hospital"] = res.no_hospital
    return out
