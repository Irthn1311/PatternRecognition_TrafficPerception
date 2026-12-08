"""Episode-local IoU identities and conservative per-track temporal labels."""
from dataclasses import dataclass

from perception_core.contracts import Detection, FrameIdentity
from perception_core.detectors import iou


@dataclass
class Track:
    box: tuple
    category: str
    last_frame: int
    last_time: float
    candidate: str | None = None
    votes: int = 0
    label: str | None = None
    evidence_start_s: float | None = None


class Tracker:
    def __init__(self, min_iou=.3, max_missed=4, max_age_s=1., max_label_age_s=.35, allow_id_gaps=False):
        self.min_iou = min_iou
        self.max_missed = max_missed
        self.max_age_s = max_age_s
        self.max_label_age_s = max_label_age_s
        self.allow_id_gaps = allow_id_gaps
        self.reset()

    def reset(self):
        self.last_frame = None
        self.next_id = 0
        self.tracks = {}

    def _check_frame(self, frame):
        last = self.last_frame
        if last is None:
            return
        if (frame.episode_id, frame.source) != (last.episode_id, last.source):
            raise ValueError("Frame belongs to a different episode/source")
        if frame.frame_id <= last.frame_id or frame.captured_monotonic_s <= last.captured_monotonic_s:
            raise ValueError("Duplicate, stale or out-of-order frame")

    @staticmethod
    def _fuse(track, detection, continuous):
        incoming = detection.classifier_label if detection.classifier_status == "known" else None
        if incoming is None:
            track.candidate, track.votes, track.label = None, 0, None
            track.evidence_start_s = None
            return
        if continuous and track.candidate == incoming:
            track.votes += 1
        else:
            track.candidate, track.votes = incoming, 1
        needed = ({"red": 1, "yellow": 2, "green": 3}.get(incoming, 2)
                  if track.category == "traffic_light" else 2)
        # A contradictory/new observation cannot retain the previous green.
        track.label = incoming if track.votes >= needed else None

    def update(self, frame: FrameIdentity, detections: tuple[Detection, ...]):
        self._check_frame(frame)
        timestamp = frame.captured_monotonic_s
        self.tracks = {i: track for i, track in self.tracks.items()
                       if (self.allow_id_gaps or frame.frame_id - track.last_frame <= self.max_missed + 1)
                       and timestamp - track.last_time <= self.max_age_s}
        proposals = []
        for number, track in self.tracks.items():
            for index, detection in enumerate(detections):
                if track.category == detection.coarse_class:
                    similarity = iou(track.box, detection.bbox_xyxy_px)
                    if similarity >= self.min_iou:
                        proposals.append((-similarity, number, index))
        assignments, used = {}, set()
        for _, number, index in sorted(proposals):
            if index not in assignments and number not in used:
                assignments[index] = number
                used.add(number)
        output, states = [], []
        for index, detection in enumerate(detections):
            number = assignments.get(index)
            if number is None:
                number = self.next_id
                self.next_id += 1
                self.tracks[number] = Track(detection.bbox_xyxy_px, detection.coarse_class,
                                            frame.frame_id, timestamp)
            track = self.tracks[number]
            preceding = self.last_frame.frame_id if self.last_frame is not None else -1
            adjacent = track.last_frame == preceding if self.allow_id_gaps else track.last_frame + 1 == frame.frame_id
            continuous = (adjacent
                          and timestamp - track.last_time <= self.max_label_age_s)
            self._fuse(track, detection, continuous)
            if track.votes == 1:
                track.evidence_start_s = timestamp
            track.box, track.last_frame, track.last_time = detection.bbox_xyxy_px, frame.frame_id, timestamp
            used.add(number)
            output.append(detection.model_copy(update={"track_id": str(number)}))
            if track.category in {"traffic_light", "traffic_sign"}:
                status = {"track_id": str(number), "label": track.label, "observed": True,
                          "status": "known" if track.label else "unknown"}
                if self.allow_id_gaps:
                    status.update(accepted_observations=track.votes, clock_s=timestamp,
                                  evidence_span_s=timestamp-track.evidence_start_s if track.votes else None)
                states.append(status)
        for number, track in self.tracks.items():
            if number not in used:
                track.candidate, track.votes, track.label = None, 0, None
                track.evidence_start_s = None
                if track.category in {"traffic_light", "traffic_sign"}:
                    states.append({"track_id": str(number), "label": None, "observed": False, "status": "unknown"})
        if len(self.tracks) > 256:
            oldest = sorted(self.tracks, key=lambda i: self.tracks[i].last_frame)
            for i in oldest[:-256]:
                del self.tracks[i]
        self.last_frame = frame
        return tuple(output), states
