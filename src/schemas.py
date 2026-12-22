"""Pydantic schemas for frames, Map observations, and Reduce outputs."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator

from config import APP_VERSION


_PLACEHOLDER_VALUES = {
    "none",
    "n/a",
    "null",
    "none observed",
    "no uncertainties",
    "no uncertainties are present in the image.",
    "no visible text",
    "no specific text is visible.",
    "no specific text is visible in the image.",
    "no subjects are present in the image.",
    "no visible people or animals.",
    "no visible subjects such as people or animals.",
    "no visible actions are occurring.",
    "visible_text",
    "uncertainties",
    "subjects",
    "objects",
    "actions",
    "people, animals, or primary visible entities",
}


def _coerce_str_list(value: Any) -> list[str]:
    """Accept list[str], single string, or None and normalize to a clean list[str]."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in _PLACEHOLDER_VALUES:
            return []
        return [text]
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            s = str(item).strip()
            if s and s.lower() not in _PLACEHOLDER_VALUES:
                out.append(s)
        return out
    return [str(value).strip()]


class FrameInfo(BaseModel):
    frame_id: str = Field(..., description="Zero-padded sequential ID such as 0001")
    file: str = Field(..., description="Filename inside work/frames/")
    source_path: str = Field(..., description="Original local image or video path")
    timestamp_sec: float | None = Field(
        default=None, description="Timestamp in seconds if extracted from video"
    )
    width: int
    height: int
    sha256: str


class FramesManifest(BaseModel):
    source_type: Literal["images", "video"]
    source: str
    fps: float | None = None
    interval_sec: float | None = None
    max_side: int
    frame_count: int
    frames: list[FrameInfo]


class MapModelResponse(BaseModel):
    """Strict factual description returned by the local VLM during Map."""

    setting: str = Field(..., description="Concise factual description of the visible setting")
    subjects: list[str] = Field(
        default_factory=list,
        description="People, animals, or primary visible entities",
    )
    objects: list[str] = Field(
        default_factory=list,
        description="Notable visible objects in the scene",
    )
    actions: list[str] = Field(
        default_factory=list,
        description="Directly observable actions or changes",
    )
    visible_text: list[str] = Field(
        default_factory=list,
        description="Exact legible text visible in the image (empty if none)",
    )
    factual_summary: str = Field(
        ..., description="1-3 concise factual sentences describing only what is visible"
    )
    uncertainties: list[str] = Field(
        default_factory=list,
        description="Unclear, occluded, or ambiguous details (do not guess)",
    )

    @field_validator("subjects", "objects", "actions", "visible_text", "uncertainties", mode="before")
    @classmethod
    def _normalize_lists(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


class ObservationRecord(MapModelResponse):
    """Single JSONL line persisted in work/observations.jsonl."""

    item_key: str = Field(..., description="Deterministic idempotency key")
    frame_ids: list[str]
    files: list[str]
    timestamps_sec: list[float | None] = Field(default_factory=list)
    model: str
    elapsed_sec: float
    created_at: str


class SceneBeat(BaseModel):
    scene_number: int = Field(default=1, ge=1)
    frame_ids: list[str] = Field(default_factory=list)
    time_range: str | None = Field(
        default=None, description="Formatted timestamp range if available, e.g. 00:00-00:06"
    )
    heading: str = Field(default="Scene")
    text: str = Field(default="", description="Scene narrative, narration line, or factual log entry")
    observed_elements: list[str] = Field(
        default_factory=list,
        description="Observed subjects/objects/text from observations.jsonl used in this scene",
    )

    @field_validator("frame_ids", "observed_elements", mode="before")
    @classmethod
    def _normalize_scene_lists(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


class ReduceModelResponse(BaseModel):
    """Structured English output produced by the Reduce stage."""

    title: str = Field(default="Visual Sequence Summary")
    summary: str = Field(default="", description="Short 2-4 sentence grounded overview in English")
    narrative: str = Field(
        default="",
        description="Full cohesive English output matching the requested mode (story, script, or event_log)",
    )
    scenes: list[SceneBeat] = Field(default_factory=list)
    grounded_entities: list[str] = Field(
        default_factory=list,
        description="Only entities/objects that appeared in observations.jsonl",
    )
    grounded_visible_text: list[str] = Field(
        default_factory=list,
        description="Only text strings that appeared in observations.jsonl visible_text",
    )
    speculations: list[str] = Field(
        default_factory=list,
        description="Any interpretive or inferred detail NOT directly observed, explicitly marked",
    )

    @field_validator("grounded_entities", "grounded_visible_text", "speculations", mode="before")
    @classmethod
    def _normalize_reduce_lists(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


class StructuredStoryOutput(ReduceModelResponse):
    """Final validated JSON artifact written to output/."""

    app_version: str = APP_VERSION
    mode: Literal["story", "script", "event_log"]
    language: str = "en"
    model: str
    source_frame_ids: list[str]
    created_at: str


# ---------------------------------------------------------------------------
# Functional Visual Analytics & Cross-Frame Target Tracking Schemas
# ---------------------------------------------------------------------------


def _normalize_bbox(value: Any) -> list[int] | None:
    """Normalize a 4-element bounding box to [x1, y1, x2, y2] integers clamped to 0..1000."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 4:
        try:
            nums = [float(x) for x in value]
        except (TypeError, ValueError):
            return None
        # If model returned 0..1 normalized floats, convert to 0..1000
        if all(0.0 <= n <= 1.0 for n in nums) and any(0.0 < n < 1.0 for n in nums):
            nums = [n * 1000.0 for n in nums]
        x1 = max(0, min(1000, int(round(nums[0]))))
        y1 = max(0, min(1000, int(round(nums[1]))))
        x2 = max(0, min(1000, int(round(nums[2]))))
        y2 = max(0, min(1000, int(round(nums[3]))))
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2, y2]
    return None


class DetectedObject(BaseModel):
    label: str = Field(default="object", description="Short object label e.g. white sedan, red bus, pedestrian")
    category: Literal["vehicle", "pedestrian", "traffic_signal", "other"] = "other"
    color: str = Field(default="", description="Primary visible color if applicable")
    maneuver: str = Field(
        default="unknown",
        description="Observed maneuver e.g. straight, turning_right, turning_left, stopped, crossing, unknown",
    )
    bbox_1000: list[int] | None = Field(
        default=None,
        description="Normalized [x1, y1, x2, y2] bounding box in 0..1000 coordinates",
    )
    track_id: str | None = Field(
        default=None,
        description="Assigned persistent tracking ID (e.g. TRK-1) if tracked across frames",
    )
    is_target: bool = Field(
        default=False,
        description="True if this object matches the user's tracking criteria",
    )

    @field_validator("category", mode="before")
    @classmethod
    def _coerce_category(cls, v: Any) -> str:
        s = str(v or "other").strip().lower()
        if s in {"vehicle", "car", "bus", "truck", "motorcycle", "van", "bike"}:
            return "vehicle"
        if s in {"pedestrian", "person", "people", "walker"}:
            return "pedestrian"
        if s in {"traffic_signal", "traffic_light", "sign", "signal"}:
            return "traffic_signal"
        return "other"

    @field_validator("bbox_1000", mode="before")
    @classmethod
    def _coerce_bbox(cls, v: Any) -> list[int] | None:
        return _normalize_bbox(v)


class TrafficViolation(BaseModel):
    violation_type: str = Field(
        default="possible_violation",
        description="Type of directly observed traffic violation e.g. crosswalk_obstruction, red_light_run, illegal_turn",
    )
    vehicle_description: str = Field(default="vehicle", description="Visible description of the involved vehicle")
    evidence: str = Field(default="", description="Strictly observable visual evidence in this frame")
    confidence: Literal["low", "medium", "high"] = "low"
    bbox_1000: list[int] | None = Field(
        default=None,
        description="Normalized [x1, y1, x2, y2] box around the violating vehicle (0..1000)",
    )

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_conf(cls, v: Any) -> str:
        s = str(v or "low").strip().lower()
        return s if s in {"low", "medium", "high"} else "low"

    @field_validator("bbox_1000", mode="before")
    @classmethod
    def _coerce_bbox(cls, v: Any) -> list[int] | None:
        return _normalize_bbox(v)


class TrackedTargetMatch(BaseModel):
    track_id: str = Field(default="", description="Persistent track ID such as TRK-1")
    description: str = Field(default="tracked vehicle", description="Consistent visual description (color, vehicle type)")
    matched_criteria: str = Field(default="", description="Why this object matches or continues the target track")
    status: Literal["newly_matched", "continuing", "exited"] = "continuing"
    maneuver: str = Field(default="unknown")
    bbox_1000: list[int] | None = Field(
        default=None,
        description="Normalized [x1, y1, x2, y2] box in 0..1000 coordinates",
    )

    @field_validator("status", mode="before")
    @classmethod
    def _coerce_status(cls, v: Any) -> str:
        s = str(v or "continuing").strip().lower()
        return s if s in {"newly_matched", "continuing", "exited"} else "continuing"

    @field_validator("bbox_1000", mode="before")
    @classmethod
    def _coerce_bbox(cls, v: Any) -> list[int] | None:
        return _normalize_bbox(v)


class FunctionalMapResponse(BaseModel):
    """Per-frame structured output returned by the local VLM in Functional Analysis mode."""

    vehicle_count: int = Field(default=0, ge=0)
    pedestrian_count: int = Field(default=0, ge=0)
    detected_objects: list[DetectedObject] = Field(default_factory=list)
    traffic_violations: list[TrafficViolation] = Field(default_factory=list)
    tracked_targets: list[TrackedTargetMatch] = Field(default_factory=list)
    custom_findings: list[str] = Field(
        default_factory=list,
        description="Answers or findings matching the user's custom functional request",
    )
    frame_summary: str = Field(default="", description="Concise 1-2 sentence factual summary for this frame")
    uncertainties: list[str] = Field(default_factory=list)

    @field_validator("vehicle_count", "pedestrian_count", mode="before")
    @classmethod
    def _coerce_nonneg_int(cls, v: Any) -> int:
        try:
            return max(0, int(round(float(v))))
        except (TypeError, ValueError):
            return 0

    @field_validator("custom_findings", "uncertainties", mode="before")
    @classmethod
    def _normalize_func_lists(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


class FunctionalObservationRecord(FunctionalMapResponse):
    """Single JSONL line persisted in work/functional_observations.jsonl."""

    item_key: str
    frame_id: str
    file: str
    timestamp_sec: float | None = None
    preset: str
    track_criteria: str = ""
    custom_prompt: str = ""
    model: str
    elapsed_sec: float
    created_at: str


class TrackPoint(BaseModel):
    frame_id: str
    timestamp_sec: float | None = None
    status: str
    maneuver: str = "unknown"
    bbox_1000: list[int] | None = None


class TrackSummary(BaseModel):
    track_id: str
    description: str
    matched_criteria: str
    first_frame_id: str
    last_frame_id: str
    frame_count: int
    trajectory: list[TrackPoint] = Field(default_factory=list)


class FunctionalReduceModelResponse(BaseModel):
    """Executive summary synthesized by Reduce over all functional frame records."""

    title: str
    executive_summary: str
    key_findings: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    speculations_and_limits: list[str] = Field(default_factory=list)

    @field_validator("key_findings", "recommendations", "speculations_and_limits", mode="before")
    @classmethod
    def _normalize_red_lists(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


class FunctionalReportOutput(FunctionalReduceModelResponse):
    """Final validated JSON report written to output/ in Functional mode."""

    app_version: str = APP_VERSION
    analysis_type: Literal["functional"] = "functional"
    preset: str
    custom_prompt: str = ""
    track_criteria: str = ""
    language: str = "en"
    model: str
    frame_count: int
    avg_vehicle_count: float
    peak_vehicle_count: int
    avg_pedestrian_count: float
    peak_pedestrian_count: int
    total_violation_events: int
    violations: list[dict[str, Any]] = Field(default_factory=list)
    tracks: list[TrackSummary] = Field(default_factory=list)
    per_frame_metrics: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str
