"""Experimental longitudinal policy for the isolated MetaDrive evaluation scenes."""

import math

from .ground_range import HAZARD_CLASSES, estimate


class HazardSupervisor:
    def __init__(self, *, minimum_deceleration, corridor_half_width):
        if not math.isfinite(minimum_deceleration) or minimum_deceleration <= 0:
            raise ValueError("A measured positive deceleration bound is required")
        self.a_min = minimum_deceleration
        self.corridor = corridor_half_width
        self.last_tick = -math.inf
        self.epoch = None
        self.track_history = {}
        self.held = None
        self.clear_count = 0

    def decide(self, *, calibration, rows, speed, stamp, packet_hash, response_hash, episode, base_action):
        if self.epoch != episode:
            self.epoch = episode
            self.last_tick, self.track_history, self.held, self.clear_count = -math.inf, {}, None, 0
        if (calibration is None or not packet_hash or packet_hash != response_hash
                or not math.isfinite(stamp) or stamp <= self.last_tick):
            return -1., "hazard_unknown_hold", []

        self.last_tick = stamp
        buffer = 1.75 + speed * .3 + speed ** 2 / (2 * self.a_min)
        candidates, confirmed_clear, history, measured = [], set(), {}, []
        for row in rows:
            if row["coarse_class"] not in HAZARD_CLASSES:
                continue
            measurement = estimate(calibration, row)
            measured.append(measurement)
            if measurement.status != "valid":
                continue
            lo, hi = measurement.lateral_m
            overlap = lo <= self.corridor and hi >= -self.corridor
            gap = measurement.gap_m - measurement.uncertainty_m
            track = measurement.track
            if track is not None:
                lateral = (lo + hi) * .5
                history[track] = (stamp, lateral)
                if measurement.category == "person" and track in self.track_history:
                    old_time, old_lateral = self.track_history[track]
                    if .05 < stamp - old_time <= .6:
                        lateral_forecast = (lateral - old_lateral) / (stamp - old_time) * .8
                        if abs(lateral_forecast) <= 2.4:
                            overlap |= min(lo, lo + lateral_forecast) <= self.corridor <= max(hi, hi + lateral_forecast) +                                or min(lo, lo + lateral_forecast) <= -self.corridor <= max(hi, hi + lateral_forecast)
                if not overlap or gap > buffer + 1.25:
                    confirmed_clear.add(track)
            if overlap:
                candidates.append((gap, measurement))
        self.track_history = history
        nearest = min(candidates, key=lambda pair: pair[0]) if candidates else None
        if nearest and nearest[0] <= buffer:
            measurement = nearest[1]
            self.held = measurement.track if measurement.track is not None else -1
            self.clear_count = 0
            return -1., "yield_to_person" if measurement.category == "person" else "brake_for_lead", measured
        if self.held is not None:
            self.clear_count = self.clear_count + 1 if self.held in confirmed_clear else 0
            if self.clear_count < 2:
                return -1., "hazard_unknown_hold", measured
            self.held = None
        if nearest and nearest[0] < buffer + 3:
            return min(base_action, (1.8 - speed) * .4), "keep_distance", measured
        return base_action, "base", measured
