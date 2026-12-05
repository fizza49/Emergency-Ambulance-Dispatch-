import random
import sys
import unittest
from itertools import permutations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assignment import backlog
from assignment.incident_queue import IncidentQueue
from assignment.matching import brute_force, greedy, hungarian
from assignment.models import Ambulance, Incident, State
from assignment.spatial import BruteIndex, GridIndex, KDTree


def total(cost, pairs):
    return sum(cost[i][j] for i, j in pairs)


class MatchingTests(unittest.TestCase):
    def test_hungarian_is_optimal(self):
        rng = random.Random(1)
        for _ in range(300):
            n, m = rng.randint(1, 6), rng.randint(1, 6)
            cost = [[rng.randint(0, 50) for _ in range(m)] for _ in range(n)]
            h = hungarian(cost)
            self.assertEqual(len(h), min(n, m))
            self.assertAlmostEqual(total(cost, h), total(cost, brute_force(cost)))

    def test_greedy_can_be_worse(self):
        cost = [[1, 2], [2, 100]]
        self.assertGreater(total(cost, greedy(cost)), total(cost, hungarian(cost)))

    def test_unreachable_is_not_assigned(self):
        inf = float("inf")
        self.assertEqual(hungarian([[inf, inf], [3, inf]]), [(1, 0)])


class QueueTests(unittest.TestCase):
    def test_severity_then_aging(self):
        q = IncidentQueue()
        q.push(Incident(1, 0, 3, 0))
        q.push(Incident(2, 0, 1, 100))
        q.push(Incident(3, 0, 1, 5000))
        self.assertEqual([q.pop().id for _ in range(3)], [2, 1, 3])

    def test_cancel(self):
        q = IncidentQueue()
        q.push(Incident(1, 0, 1))
        q.push(Incident(2, 0, 2))
        q.cancel(1)
        self.assertEqual(len(q), 1)
        self.assertEqual(q.pop().id, 2)


class SpatialTests(unittest.TestCase):
    def test_indexes_agree(self):
        rng = random.Random(2)
        for _ in range(60):
            pts = [(rng.uniform(-9000, 9000), rng.uniform(-9000, 9000), i) for i in range(rng.randint(1, 80))]
            x, y, k = rng.uniform(-20000, 20000), rng.uniform(-20000, 20000), rng.randint(1, 10)
            want = BruteIndex(pts).nearest(x, y, k)
            self.assertEqual(GridIndex(pts).nearest(x, y, k), want)
            self.assertEqual(KDTree(pts).nearest(x, y, k), want)


class BacklogTests(unittest.TestCase):
    def test_exact_matches_enumeration(self):
        rng = random.Random(3)
        for _ in range(25):
            n, fleet = rng.randint(1, 4), rng.randint(1, 2)
            start = [[rng.randint(1, 900) for _ in range(n)] for _ in range(fleet)]
            between = [[rng.randint(1, 900) for _ in range(n)] for _ in range(n)]
            w = [rng.choice((1, 3, 10)) for _ in range(n)]
            best = float("inf")
            for order in permutations(range(n)):
                for owner in product(range(fleet), repeat=n):
                    routes = [[i for i in order if owner[i] == a] for a in range(fleet)]
                    best = min(best, backlog.total_cost(routes, start, between, w, 600.0))
            cost, routes = backlog.exact_dp(start, between, w)
            self.assertAlmostEqual(cost, best)
            self.assertAlmostEqual(backlog.total_cost(routes, start, between, w, 600.0), best)
            self.assertGreaterEqual(backlog.heuristic(start, between, w)[0], best - 1e-6)


class StateTests(unittest.TestCase):
    def test_illegal_transition(self):
        a = Ambulance(1, 0, 0)
        with self.assertRaises(ValueError):
            a.set_state(State.TRANSPORTING)


if __name__ == "__main__":
    unittest.main()
