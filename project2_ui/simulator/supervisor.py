"""Unit-testable red-light arbitration for the M0 fixture scenarios."""
from perception_core.contracts import Action, EgoState, RouteGeometry, SceneState, SupervisorResult


class Supervisor:
    version = "m0-red-fixture-v1"

    def __init__(self, max_age_s=0.25):
        if not 0 < max_age_s < float("inf"):
            raise ValueError("max_age_s must be positive and finite")
        self.max_age_s = max_age_s
        self.episode_id = None

    def reset(self, episode_id: str):
        self.episode_id = episode_id
        self.source = None
        self.last_frame_id = -1
        self.last_capture = -1.0
        self.held_signal = None

    def evaluate(self, proposed_action: Action, scene: SceneState,
                 ego: EgoState, route: RouteGeometry) -> SupervisorResult:
        frame = scene.frame
        age = ego.monotonic_s - frame.captured_monotonic_s
        status = "ok"
        if frame.episode_id != self.episode_id:
            status = "cross_episode"
        elif self.source is not None and frame.source != self.source:
            status = "cross_source"
        elif age < 0:
            status = "future"
        elif scene.stale or age > self.max_age_s:
            status = "stale"
        elif frame.frame_id <= self.last_frame_id or frame.captured_monotonic_s < self.last_capture:
            status = "out_of_order"

        if status == "ok":
            self.source = frame.source
            self.last_frame_id = frame.frame_id
            self.last_capture = frame.captured_monotonic_s
            distance = route.stop_line_distance_m
            if (scene.association == "matched" and not scene.unknown and scene.confidence >= 0.8
                    and len(scene.relevant_signal_ids) == 1):
                signal, = scene.relevant_signal_ids
                if (scene.observed_label == "red" and distance is not None and 0 <= distance <= 15
                        and self.held_signal is None):
                    self.held_signal = signal
                elif scene.observed_label == "green" and signal == self.held_signal:
                    self.held_signal = None

        holding = self.held_signal is not None
        action = Action(steering=proposed_action.steering, throttle_brake=-1.0) if holding else proposed_action
        return SupervisorResult(applied_action=action, intervention=action != proposed_action,
                                reason="red_hold" if holding else "pass_through",
                                source_frame_id=frame.frame_id, policy_version=self.version, status=status)
