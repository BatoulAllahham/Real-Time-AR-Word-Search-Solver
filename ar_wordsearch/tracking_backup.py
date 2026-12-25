from enum import Enum


class TrackingState(Enum):
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


class TrackingStateMachine:
    TRANSITIONS = {
        (TrackingState.SEARCH, "grid_detected"): TrackingState.LOCK,
        (TrackingState.LOCK, "paper_stable"): TrackingState.READ,
        (TrackingState.LOCK, "grid_lost"): TrackingState.SEARCH,
        (TrackingState.READ, "read_complete"): TrackingState.TRACK,
        (TrackingState.READ, "grid_lost"): TrackingState.SEARCH,
        (TrackingState.TRACK, "tracking_failed"): TrackingState.LOST,
        (TrackingState.TRACK, "page_changed"): TrackingState.SEARCH,
        (TrackingState.LOST, "retry_search"): TrackingState.SEARCH,
    }

    def __init__(self):
        self.state = TrackingState.SEARCH

    def transition(self, event):
        key = (self.state, event)
        if key not in self.TRANSITIONS:
            raise ValueError(f"Invalid event '{event}' in state {self.state.value}")
        self.state = self.TRANSITIONS[key]
        return self.state

    def get_state(self):
        return self.state.value


import cv2


def draw_state(frame, state_machine):
    state_text = f"STATE: {state_machine.get_state()}"
    cv2.putText(frame, state_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    return frame
