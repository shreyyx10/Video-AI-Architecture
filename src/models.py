"""SafeSight – shared data models.

These dataclasses mirror the JSON contracts used on the Kafka topics
(`detections.frame`, `events.candidate`, `alerts.raised`) so the demo
exercises the same shapes as the production design.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Detection:
    """A single person detection from the edge detector (Layer 2)."""
    track_id: int
    bbox: tuple  # (x, y, w, h) in pixels @ 720p
    confidence: float

    @property
    def aspect_ratio(self) -> float:
        x, y, w, h = self.bbox
        return w / max(h, 1)

    @property
    def centroid(self) -> tuple:
        x, y, w, h = self.bbox
        return (x + w / 2, y + h / 2)


@dataclass
class FrameObservation:
    """Per-sampled-frame output of the edge lightweight layer."""
    camera_id: str
    room_id: str
    ts: float                      # epoch seconds
    detections: list               # list[Detection]
    motion_energy: float           # normalized frame-diff energy 0..1

    @property
    def occupancy(self) -> int:
        return len(self.detections)


@dataclass
class CandidateEvent:
    """Layer 4 escalation payload published to events.candidate."""
    event_id: str
    event_type: str                # fall_candidate | stillness | conflict_candidate
    room_id: str
    camera_ids: list
    ts: float
    trigger_reason: str
    severity_hint: str
    clip_ref: str                  # object-storage key of pre/post evidence clip
    edge_features: dict = field(default_factory=dict)


@dataclass
class DeepAnalysisResult:
    """Layer 5 output. In the demo this layer is SIMULATED (see deep_analysis.py)."""
    event_id: str
    pose_summary: str
    action_class: str
    action_confidence: float
    trajectory_summary: str
    vlm_summary: Optional[str]
    combined_score: float
    simulated: bool = True


@dataclass
class Alert:
    """Layer 6 output – the contract consumed by the review dashboard."""
    alert_id: str
    room_id: str
    camera_ids: list
    timestamp: str                 # ISO-8601, site-local
    event_type: str
    severity: str                  # low | medium | high | critical
    description: str
    trigger_reason: str
    evidence_clip: str
    evidence_frame: str
    confidence: float
    uncertainty_note: str
    recommended_action: str
    analysis_path: list            # which layers fired, for explainability
    deduplicated_cameras: int = 1

    def to_dict(self) -> dict:
        return asdict(self)
