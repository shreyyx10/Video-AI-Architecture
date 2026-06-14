"""SafeSight Layer 5 – Deep Analysis (SIMULATED in demo).

In production this layer runs on the site GPU server, consuming
events.candidate from Kafka:
  1. RTMPose / MediaPipe pose estimation on the evidence clip
  2. LSTM temporal classifier over engineered pose+velocity features
     (same approach I used for theft-behaviour detection in my
     Grab & Go Smart Checkout project)
  3. ByteTrack trajectory features (dwell, velocity profile)
  4. Optional Moondream2 (1.8B) VLM for natural-language explanation,
     invoked only in the 0.45–0.80 confidence band (SmolVLM as a
     smaller-footprint fallback)

The demo returns deterministic, scenario-annotated results so the
end-to-end flow, contracts, and decision thresholds are exercised
without claiming live model inference. simulated=True is stamped on
every result for transparency.
"""
from __future__ import annotations

from src.models import CandidateEvent, DeepAnalysisResult

_SIMULATED_RESULTS = {
    "fall_candidate": dict(
        pose_summary=("17-keypoint skeleton: hip/shoulder keypoints within 40px of "
                      "floor plane for 9.2s after rapid vertical displacement; "
                      "no recovery to standing posture detected"),
        action_class="fall",
        action_confidence=0.87,
        trajectory_summary=("Track 7: walking 1.1 m/s → vertical drop 0.6s → "
                            "stationary; no other tracks in room"),
        vlm_summary=("A single person walks across the room, drops rapidly to the "
                     "floor near the bed, and remains lying without movement. "
                     "Consistent with an unassisted fall. No staff visible in frame."),
        combined_score=0.86),
    "prolonged_stillness": dict(
        pose_summary=("Skeleton in lying posture, limb keypoint variance "
                      "< 4px over full analysis window"),
        action_class="lying_still",
        action_confidence=0.81,
        trajectory_summary="Track 7: stationary 142s post-fall, zero displacement",
        vlm_summary=("The person remains motionless on the floor in the same "
                     "position. Stillness follows a fall event in the same room "
                     "within the merge window."),
        combined_score=0.83),
    "conflict_candidate": dict(
        pose_summary=("Two skeletons interleaved; rapid upper-limb keypoint "
                      "velocity spikes on both tracks"),
        action_class="struggle",
        action_confidence=0.74,
        trajectory_summary=("Tracks 3 & 4 converged, sustained contact-range "
                            "proximity 6s with high mutual motion"),
        vlm_summary=("Two people are in close contact with fast, irregular arm "
                     "movements. Could be physical conflict or vigorous play; "
                     "human review recommended."),
        combined_score=0.71),
}


class DeepAnalyzer:
    def __init__(self, cfg: dict):
        self.cfg = cfg["deep_analysis"]

    def analyze(self, event: CandidateEvent) -> DeepAnalysisResult:
        sim = _SIMULATED_RESULTS.get(event.event_type, dict(
            pose_summary="n/a", action_class="normal_activity",
            action_confidence=0.30, trajectory_summary="n/a",
            vlm_summary=None, combined_score=0.30))
        return DeepAnalysisResult(event_id=event.event_id, simulated=True, **sim)

    def decide(self, result: DeepAnalysisResult) -> str:
        """alert | alert_low_confidence | suppress (per escalation.yaml thresholds)."""
        d = self.cfg["decision"]
        if result.combined_score >= d["alert_threshold"]:
            return "alert"
        if result.combined_score <= d["suppress_threshold"]:
            return "suppress"
        return "alert_low_confidence"
