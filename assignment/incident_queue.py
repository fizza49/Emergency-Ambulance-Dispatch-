# Binary heap of waiting incidents, ordered by severity and waiting time
#
# score(t) = HEAD_START[severity] + (t - reported)
# Every score grows at the same rate, so the order never changes with time and
# the fixed heap key reported - HEAD_START[severity] is enough. This also
# prevents starvation: an old minor call eventually passes a new critical one.
import heapq

from .models import HEAD_START


class IncidentQueue:
    def __init__(self):
        self._heap = []
        self._live = {}

    def push(self, inc):
        if inc.id in self._live:
            raise ValueError("incident %d already queued" % inc.id)
        entry = [inc.reported - HEAD_START[inc.severity], inc.severity, inc.id, inc]
        self._live[inc.id] = entry
        heapq.heappush(self._heap, entry)

    def cancel(self, incident_id):
        # lazy deletion, O(1)
        entry = self._live.pop(incident_id, None)
        if entry:
            entry[3] = None

    def pop(self):
        while self._heap:
            inc = heapq.heappop(self._heap)[3]
            if inc is not None:
                del self._live[inc.id]
                return inc
        raise IndexError("queue is empty")

    def __len__(self):
        return len(self._live)
