"""Simulation-only longitudinal decisions. No world actors, signal schedule or future state."""

from dataclasses import dataclass

VIEWS = ("chase", "driver", "hood", "overhead")
JOURNEY = "J01"


def associated_label(rows, category, pixel):
    if pixel is None:
        return None
    x, y = pixel
    known = []
    for row in rows:
        if row["coarse_class"] != category or row["classifier_status"] != "known":
            continue
        left, top, right, bottom = row["bbox_xyxy_px"]
        if left - 5 <= x <= right + 5 and top - 5 <= y <= bottom + 5:
            known.append(row)
    if not known:
        return None
    nearest = min(known, key=lambda row: (
        ((row["bbox_xyxy_px"][0] + row["bbox_xyxy_px"][2]) / 2 - x) ** 2
        + ((row["bbox_xyxy_px"][1] + row["bbox_xyxy_px"][3]) / 2 - y) ** 2,
        -row["detector_score"],
    ))
    return nearest["classifier_label"]


@dataclass
class Supervisor:
    stop_seen: bool = False
    stopped_ticks: int = 0
    stop_released: bool = False
    signal_cleared: bool = False

    def decide(self, pose, rows, pace):
        """Returns action and audit reason for the exact unchanged simulation pose."""
        stop_label = associated_label(rows, "traffic_sign", pose["stop_pixel"])
        light = associated_label(rows, "traffic_light", pose["signal_pixel"])
        d_stop, d_light = pose["stop_offset_m"], pose["signal_offset_m"]
        speed = pose["speed_mps"]
        if not self.stop_released and d_stop <= 22:
            self.stop_seen |= stop_label == "Stop"
            if d_stop <= 4.2 or speed < .15 and d_stop <= 6:
                if self.stop_seen and 0 < d_stop <= 6 and speed < .15:
                    self.stopped_ticks += 1
                    if self.stopped_ticks >= 4:
                        self.stop_released = True
                        return pace, "stop_observed_release", stop_label, light
                else:
                    self.stopped_ticks = 0
                return -1., "stop_observed_brake" if self.stop_seen else "stop_unknown_hold", stop_label, light
            if d_stop <= 10.0:
                return min(pace, (2.2 - speed) * .35), "stop_approach", stop_label, light
        if not self.signal_cleared and d_light <= 20 and self.stop_released:
            if light == "green" and d_light <= 3.8:
                self.signal_cleared = True
                return pace, "signal_observed_green", stop_label, light
            if d_light <= 4.2 or (light in {"red", "yellow"} and d_light <= 6.0):
                reason = f"signal_observed_{light}" if light in {"red", "yellow"} else "signal_unknown_hold"
                return -1., reason, stop_label, light
            if d_light <= 10:
                return min(pace, (2.2 - speed) * .35), "signal_approach", stop_label, light
        return pace, "route_following", stop_label, light
