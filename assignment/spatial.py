# Nearest-k search over ambulance positions: brute force, uniform grid, k-d tree
# points: list of (x, y, key) in metres
import heapq
import math


class BruteIndex:
    def __init__(self, points):
        self.points = list(points)

    def nearest(self, x, y, k):
        best = heapq.nsmallest(k, self.points, key=lambda p: ((p[0] - x) ** 2 + (p[1] - y) ** 2, p[2]))
        return [p[2] for p in best]


class GridIndex:
    def __init__(self, points, cell=2000.0):
        self.cell = cell
        self.cells = {}
        self.size = 0
        for p in points:
            self.cells.setdefault((int(p[0] // cell), int(p[1] // cell)), []).append(p)
            self.size += 1

    def nearest(self, x, y, k):
        k = min(k, self.size)
        if k <= 0:
            return []
        cx, cy = int(x // self.cell), int(y // self.cell)
        heap, seen, r = [], 0, 0   # heap keeps the k best as (-dist2, -key)
        while True:
            for gx in range(cx - r, cx + r + 1):
                for gy in range(cy - r, cy + r + 1):
                    if max(abs(gx - cx), abs(gy - cy)) != r:
                        continue
                    for px, py, key in self.cells.get((gx, gy), ()):
                        seen += 1
                        item = (-((px - x) ** 2 + (py - y) ** 2), -key)
                        if len(heap) < k:
                            heapq.heappush(heap, item)
                        elif item > heap[0]:
                            heapq.heapreplace(heap, item)
            # anything outside ring r is at least r * cell away
            if seen == self.size or (len(heap) == k and -heap[0][0] <= (r * self.cell) ** 2):
                break
            r += 1
        return [-key for _, key in sorted(heap, reverse=True)]


class KDTree:
    def __init__(self, points):
        self.root = self._build(list(points), 0)

    def _build(self, pts, axis):
        if not pts:
            return None
        pts.sort(key=lambda p: p[axis])
        m = len(pts) // 2
        return (pts[m], axis, self._build(pts[:m], 1 - axis), self._build(pts[m + 1:], 1 - axis))

    def nearest(self, x, y, k):
        heap = []
        if k <= 0:
            return []

        def visit(node):
            if node is None:
                return
            (px, py, key), axis, left, right = node
            item = (-((px - x) ** 2 + (py - y) ** 2), -key)
            if len(heap) < k:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
            diff = (x, y)[axis] - (px, py)[axis]
            near, far = (left, right) if diff < 0 else (right, left)
            visit(near)
            if len(heap) < k or diff * diff <= -heap[0][0]:
                visit(far)

        visit(self.root)
        return [-key for _, key in sorted(heap, reverse=True)]