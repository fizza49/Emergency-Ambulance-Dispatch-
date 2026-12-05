"""Small geometry helpers shared by the whole project."""
import math

EARTH_R = 6371008.8  # metres


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(min(1.0, math.sqrt(a)))


def project(lat, lon, lat0, lon0):
    """Equirectangular projection to metres around (lat0, lon0).

    Planar Euclidean distance on these coordinates is a true metric, which is
    what makes the A* heuristic provably consistent (see graph.py).
    """
    x = EARTH_R * math.radians(lon - lon0) * math.cos(math.radians(lat0))
    y = EARTH_R * math.radians(lat - lat0)
    return x, y
