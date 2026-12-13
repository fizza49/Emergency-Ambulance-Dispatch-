"""Person C: pre-positioning (hard sub-problem), incident generator, simulator."""
from .generator import IncidentGenerator, rush_factor
from .coverage import (CoverageInstance, build_instance, brute_force, greedy, lazy_greedy,
                       local_search, random_placement, coverage_value, mean_nearest_time)
from .simulator import Simulator, summarize
