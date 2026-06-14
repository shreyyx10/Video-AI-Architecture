"""SafeSight Layer 6 – Alert Engine (REAL in demo).

Responsibilities:
  * Severity assignment from the configurable severity matrix
  * Room-level deduplication (cooldown window per room+event type)
  * Multi-camera merge: candidate events from different cameras covering
    the same room within the merge window collapse into ONE alert
  * Reviewer-workload guard (max alerts/room/hour)
  * Explainable alert assembly (analysis path, trigger reason, uncertainty)

Production: Kafka consumer on events.analyzed, Redis for dedup keys
(SETNX with TTL), PostgreSQL for the alert store. Demo: same logic,
in-process dicts standing in for Redis.
"""
from __future__ import annotations

import datetime as dt
import uuid

from src.models import Alert, CandidateEvent, DeepAnalysisResult

_ACTIONS = {
    "fall": "Dispatch staff to room immediately; check resident; log incident per facility protocol.",
    "lying_still": "Dispatch staff to room immediately; verify responsiveness.",
    "struggle": "Send two staff members to assess; de-escalate per behavioral-health protocol.",
    "off_hours_presence": "Verify identity on dashboard feed; dispatch staff if person is unexpected.",
    "overcrowding": "Review room feed; redirect occupants per facility capacity policy.",
}

_EVENT_LABEL = {
    "fall_candidate": "fall", "prolonged_stillness": "lying_still",
    "conflict_candidate": "struggle",
}


class AlertEngine:
    def __init__(self, rules: dict, severity_matrix: dict, tz_offset_h: int = 10):
        self.rules = rules["alerting"]
        self.matrix = severity_matrix
        self.tz = tz_offset_h
        self._dedup: dict = {}        # (room, type) -> last alert ts   [Redis SETNX+TTL in prod]
        self._room_hour: dict = {}    # room -> [ts, ...]
        self.suppressed_duplicates = 0

    def _iso(self, ts: float) -> str:
        return (dt.datetime.utcfromtimestamp(ts)
                + dt.timedelta(hours=self.tz)).isoformat() + "+10:00"

    def _dedup_ok(self, room_id: str, etype: str, ts: float) -> bool:
        key = (room_id, etype)
        last = self._dedup.get(key)
        if last is not None and ts - last < self.rules["dedup_window_seconds"]:
            self.suppressed_duplicates += 1
            return False
        self._dedup[key] = ts
        hist = [t for t in self._room_hour.get(room_id, []) if ts - t < 3600]
        if len(hist) >= self.rules["max_alerts_per_room_per_hour"]:
            self.suppressed_duplicates += 1
            return False
        hist.append(ts)
        self._room_hour[room_id] = hist
        return True

    def _severity(self, etype: str, confirmed: bool) -> str:
        m = self.matrix.get(etype.replace("_candidate", ""),
                            self.matrix.get(etype, {"default": "medium"}))
        if "default" in m:
            return m["default"]
        return m["confirmed"] if confirmed else m["unconfirmed"]

    # ---- rule-based alerts (Layer 3 -> Layer 6 direct path) -------------
    def from_rule(self, finding: dict, room_id: str, camera_ids: list,
                  ts: float, occupancy: int) -> Alert | None:
        etype = finding["type"]
        if not self._dedup_ok(room_id, etype, ts):
            return None
        n_cams = len(camera_ids)
        return Alert(
            alert_id=f"ALR-{uuid.uuid4().hex[:8].upper()}",
            room_id=room_id, camera_ids=camera_ids, timestamp=self._iso(ts),
            event_type=etype, severity=finding["severity"],
            description=finding["reason"],
            trigger_reason=f"Rule engine (Layer 3): {finding['reason']}",
            evidence_clip=f"s3://safesight-evidence/{camera_ids[0]}/{int(ts)}_rule.mp4",
            evidence_frame=f"s3://safesight-evidence/{camera_ids[0]}/{int(ts)}.jpg",
            confidence=0.93,
            uncertainty_note=("Detection-count based; possible miscount under heavy "
                              "occlusion. Verify on evidence frame."),
            recommended_action=_ACTIONS.get(etype, "Review evidence and follow facility protocol."),
            analysis_path=["L2 person detection", "L3 rule engine", "L6 alert engine"],
            deduplicated_cameras=n_cams)

    # ---- escalated alerts (Layer 5 -> Layer 6 path) ----------------------
    def from_deep_analysis(self, event: CandidateEvent, result: DeepAnalysisResult,
                           decision: str) -> Alert | None:
        if decision == "suppress":
            return None
        if not self._dedup_ok(event.room_id, event.event_type, event.ts):
            return None
        label = _EVENT_LABEL.get(event.event_type, event.event_type)
        confirmed = decision == "alert"
        low = "" if confirmed else " [LOW CONFIDENCE – Moondream2 VLM explanation attached]"
        return Alert(
            alert_id=f"ALR-{uuid.uuid4().hex[:8].upper()}",
            room_id=event.room_id, camera_ids=event.camera_ids,
            timestamp=self._iso(event.ts),
            event_type=event.event_type.replace("_candidate", ""),
            severity=self._severity(event.event_type, confirmed),
            description=(result.vlm_summary or result.trajectory_summary) + low,
            trigger_reason=(f"Edge heuristic (L4): {event.trigger_reason} → "
                            f"Deep analysis (L5): action='{result.action_class}' "
                            f"conf={result.action_confidence:.2f}, "
                            f"combined={result.combined_score:.2f}"),
            evidence_clip=event.clip_ref,
            evidence_frame=event.clip_ref.replace(".mp4", "_keyframe.jpg"),
            confidence=result.combined_score,
            uncertainty_note=("Deep-analysis outputs are SIMULATED in this demo. "
                              "Production: pose+LSTM+Moondream2 VLM ensemble; occlusion and "
                              "unusual furniture layouts are known failure modes."),
            recommended_action=_ACTIONS.get(result.action_class,
                                            "Review evidence clip and dispatch if confirmed."),
            analysis_path=["L2 person detection", "L4 escalation heuristic",
                           "L5 pose+LSTM+trajectory (+Moondream2 VLM)", "L6 alert engine"],
            deduplicated_cameras=len(event.camera_ids))

    def merge_room_events(self, events: list) -> list:
        """Multi-camera merge: same room + same type within window -> one event."""
        merged, seen = [], {}
        for e in sorted(events, key=lambda x: x.ts):
            key = (e.room_id, e.event_type)
            prev = seen.get(key)
            if prev and e.ts - prev.ts < self.rules["dedup_window_seconds"]:
                prev.camera_ids = sorted(set(prev.camera_ids) | set(e.camera_ids))
                self.suppressed_duplicates += 1
            else:
                seen[key] = e
                merged.append(e)
        return merged
