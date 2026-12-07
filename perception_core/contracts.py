"""Public perception contracts. Evaluator annotations live outside this module."""
from typing import Annotated, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Name = Annotated[str, Field(min_length=1)]
Index = Annotated[int, Field(ge=0)]
Command = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, arbitrary_types_allowed=True,
                              str_strip_whitespace=True)


class FrameIdentity(Contract):
    episode_id: Name
    frame_id: Index
    captured_monotonic_s: Nonnegative
    source: Name


class Frame(FrameIdentity):
    sim_time_s: Nonnegative | None
    width: Annotated[int, Field(gt=0)]
    height: Annotated[int, Field(gt=0)]
    rgb: np.ndarray = Field(exclude=True, repr=False)
    intrinsics: tuple[tuple[Finite, Finite, Finite], ...] | None = None
    extrinsics: tuple[tuple[Finite, Finite, Finite, Finite], ...] | None = None
    range_reference: Name | None = None

    @model_validator(mode="after")
    def validate_image(self):
        if self.rgb.shape != (self.height, self.width, 3) or self.rgb.dtype != np.uint8:
            raise ValueError("Expected HWC RGB uint8 matching frame dimensions")
        if self.intrinsics is not None and len(self.intrinsics) != 3:
            raise ValueError("Expected 3x3 intrinsics")
        if self.extrinsics is not None and len(self.extrinsics) != 4:
            raise ValueError("Expected 4x4 extrinsics")
        return self


class CalibratedRange(Contract):
    value_m: Nonnegative | None
    method: Name
    valid: bool
    uncertainty_m: Nonnegative | None

    @model_validator(mode="after")
    def validate_range(self):
        if self.valid != (self.value_m is not None) or self.valid != (self.uncertainty_m is not None):
            raise ValueError("Valid range requires a value and uncertainty")
        return self


class Detection(Contract):
    bbox_xyxy_px: tuple[Index, Index, Index, Index]
    coarse_class: Name
    detector_score: Score
    classifier_status: Literal["known", "unknown", "rejected", "not_run"]
    classifier_label: Name | None = None
    classifier_score: Score | None = None
    model_id: Name
    track_id: Name | None = None
    calibrated_range: CalibratedRange | None = None

    @model_validator(mode="after")
    def validate_detection(self):
        x1, y1, x2, y2 = self.bbox_xyxy_px
        if x1 >= x2 or y1 >= y2:
            raise ValueError("Expected a nonempty half-open box")
        if self.classifier_status == "known":
            if self.classifier_label in (None, "unknown", "rejected") or self.classifier_score is None:
                raise ValueError("Known classifications require a label and score")
        elif self.classifier_label is not None:
            raise ValueError("Only known classifications may carry a label")
        if self.classifier_status == "not_run" and self.classifier_score is not None:
            raise ValueError("Classifier score requires a classifier run")
        return self


class DetectionResult(Contract):
    frame: FrameIdentity
    width: Annotated[int, Field(gt=0)]
    height: Annotated[int, Field(gt=0)]
    model_versions: tuple[Name, ...]
    latency_ms: Nonnegative
    detections: tuple[Detection, ...]
    status: Literal["ok", "error"]

    @model_validator(mode="after")
    def validate_result(self):
        if self.status == "error" and self.detections:
            raise ValueError("Error results cannot carry detections")
        for detection in self.detections:
            _, _, x2, y2 = detection.bbox_xyxy_px
            if x2 > self.width or y2 > self.height:
                raise ValueError("Detection box outside the original frame")
        return self


class SceneState(Contract):
    frame: FrameIdentity
    tracked_objects: tuple[Detection, ...] = ()
    relevant_signal_ids: tuple[Name, ...] = ()
    observed_label: Name | None = None
    confidence: Score | None = None
    association: Literal["matched", "unmatched", "ambiguous"] = "unmatched"
    speed_limit_mps: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    speed_limit_provenance: Name | None = None
    stop_line_distance_m: Finite | None = None
    stale: bool = False
    unknown: bool

    @model_validator(mode="after")
    def validate_scene(self):
        if self.unknown == (self.observed_label is not None):
            raise ValueError("Unknown scenes must expose no observed label")
        if not self.unknown and self.confidence is None:
            raise ValueError("Known scenes require confidence")
        if (self.speed_limit_mps is None) != (self.speed_limit_provenance is None):
            raise ValueError("Speed limit and provenance are required together")
        return self


class Action(Contract):
    steering: Command
    throttle_brake: Command


class ControllerContext(Contract):
    episode_id: Name


class EgoState(Contract):
    speed_mps: Nonnegative
    monotonic_s: Nonnegative


class RouteGeometry(Contract):
    stop_line_distance_m: Finite | None = None


class DrivingController(Protocol):
    def reset(self, context: ControllerContext) -> None: ...
    def propose(self, observation: object) -> Action: ...


class ActionAdapter(Protocol):
    def apply(self, action: Action) -> None: ...


class SupervisorResult(Contract):
    applied_action: Action
    intervention: bool
    reason: Name
    source_frame_id: Index
    policy_version: Name
    status: Literal["ok", "stale", "cross_episode", "cross_source", "future", "out_of_order"]
