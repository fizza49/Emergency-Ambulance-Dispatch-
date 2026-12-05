# Data classes shared by the dispatch modules
from dataclasses import dataclass
from enum import Enum

# severity: 1 = critical, 2 = serious, 3 = minor
WEIGHT = {1: 10.0, 2: 3.0, 3: 1.0}      # cost of one second of waiting
HEAD_START = {1: 1800.0, 2: 600.0, 3: 0.0}  # seconds of queue priority


class State(Enum):
    AVAILABLE = "available"
    EN_ROUTE = "en_route"
    TRANSPORTING = "transporting"
    RETURNING = "returning"


# allowed ambulance state changes
TRANSITIONS = {
    State.AVAILABLE: {State.EN_ROUTE},
    State.EN_ROUTE: {State.TRANSPORTING, State.RETURNING},
    State.TRANSPORTING: {State.RETURNING},
    State.RETURNING: {State.AVAILABLE, State.EN_ROUTE},
}


@dataclass
class Incident:
    id: int
    node: int
    severity: int
    reported: float = 0.0   # seconds since midnight


@dataclass
class Ambulance:
    id: int
    node: int
    home: int
    state: State = State.AVAILABLE

    def set_state(self, new):
        if new not in TRANSITIONS[self.state]:
            raise ValueError("ambulance %d: %s -> %s not allowed" % (self.id, self.state.value, new.value))
        self.state = new

    @property
    def free(self):
        return self.state in (State.AVAILABLE, State.RETURNING)


@dataclass
class Hospital:
    name: str
    node: int
    capacity: int
    occupied: int
    trauma: bool

    @property
    def free_beds(self):
        return self.capacity - self.occupied


@dataclass
class Assignment:
    incident: int
    ambulance: int
    eta: float              # seconds to reach the patient
    path: list
    hospital: str = None
    hospital_eta: float = None
    hospital_path: list = None
    version: int = 0        # road graph version when the paths were computed
