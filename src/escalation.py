"""SafeSight Layer 4 – Escalation Detector (REAL in demo).

Cheap geometric/temporal heuristics over track history decide when a
camera's stream deserves expensive analysis. Heuristics are deliberately
high-recall: their job is to nominate candidates, not to be right —
Layer 5 confirms or suppresses.
"""
from __future__ import annotations

import uuid
from collections import defaultdict, deque

from src.models import FrameObservation, CandidateEvent


class EscalationDetector:
    def __init__(self, rules: dict, escalation_cfg: dict):
        self.rules = rules
        self.cfg = escalation_cfg
        self.history = defaultdict(lambda: deque(maxlen=240))   # camera -> frames
        self._still_since: dict = {}
        self._conflict_since: dict = {}
        self._fired: set = set()    # (camera, type) one-shot per episode

    def _clip_ref(self, camera_id: str, ts: float) -> str:
        pre = self.cfg["escalation"]["clip_buffer"]["pre_event_seconds"]
        post = self.cfg["escalation"]["clip_buffer"]["post_event_seconds"]
        return f"s3://safesight-evidence/{camera_id}/{int(ts)}_pre{pre}_post{post}.mp4"

    def _make(self, etype: str, obs: FrameObservation, reason: str,
              hint: str, feats: dict) -> CandidateEvent:
        return CandidateEvent(
            event_id=f"EVT-{uuid.uuid4().hex[:8].upper()}",
            event_type=etype, room_id=obs.room_id, camera_ids=[obs.camera_id],
            ts=obs.ts, trigger_reason=reason, severity_hint=hint,
            clip_ref=self._clip_ref(obs.camera_id, obs.ts), edge_features=feats)

    def process(self, obs: FrameObservation) -> list:
        cam = obs.camera_id
        hist = self.history[cam]
        hist.append(obs)
        out = []

        # ---- Fall candidate: aspect-ratio flip + downward centroid velocity
        fc = self.rules["fall_candidate"]
        if fc["enabled"] and len(hist) >= 2 and (cam, "fall") not in self._fired:
            prev, cur = hist[-2], hist[-1]
            for d in cur.detections:
                pd = next((p for p in prev.detections if p.track_id == d.track_id), None)
                if pd is None:
                    continue
                dt_s = max(cur.ts - prev.ts, 1e-3)
                v_down = (d.centroid[1] - pd.centroid[1]) / dt_s
                if d.aspect_ratio >= fc["aspect_ratio_flip"] and pd.aspect_ratio < 1.0 \
                        and v_down >= fc["vertical_velocity_px_s"]:
                    self._fired.add((cam, "fall"))
                    out.append(self._make(
                        "fall_candidate", obs,
                        f"Track {d.track_id}: bbox aspect ratio flipped "
                        f"{pd.aspect_ratio:.2f}→{d.aspect_ratio:.2f} with downward "
                        f"centroid velocity {v_down:.0f}px/s (threshold "
                        f"{fc['vertical_velocity_px_s']}px/s)",
                        "high",
                        {"aspect_before": round(pd.aspect_ratio, 2),
                         "aspect_after": round(d.aspect_ratio, 2),
                         "v_down_px_s": round(v_down)}))

        # ---- Prolonged stillness: person present + motion below floor
        sc = self.rules["stillness"]
        if sc["enabled"] and (cam, "still") not in self._fired:
            still = obs.occupancy > 0 and obs.motion_energy < sc["motion_threshold"]
            if still:
                self._still_since.setdefault(cam, obs.ts)
                dur = obs.ts - self._still_since[cam]
                if dur >= sc["min_duration_seconds"]:
                    self._fired.add((cam, "still"))
                    out.append(self._make(
                        "prolonged_stillness", obs,
                        f"Person present with motion energy "
                        f"{obs.motion_energy:.3f} < {sc['motion_threshold']} for "
                        f"{dur:.0f}s (threshold {sc['min_duration_seconds']}s)",
                        "medium",
                        {"still_duration_s": round(dur),
                         "motion_energy": obs.motion_energy}))
            else:
                self._still_since.pop(cam, None)

        # ---- Conflict candidate: >=2 tracks, close proximity, high motion
        cc = self.rules["conflict_candidate"]
        if cc["enabled"] and (cam, "conflict") not in self._fired:
            close_pair = False
            dets = obs.detections
            for i in range(len(dets)):
                for j in range(i + 1, len(dets)):
                    dx = dets[i].centroid[0] - dets[j].centroid[0]
                    dy = dets[i].centroid[1] - dets[j].centroid[1]
                    if (dx * dx + dy * dy) ** 0.5 <= cc["proximity_px"]:
                        close_pair = True
            active = (len(dets) >= cc["min_tracks"] and close_pair
                      and obs.motion_energy >= cc["motion_energy_threshold"])
            if active:
                self._conflict_since.setdefault(cam, obs.ts)
                if obs.ts - self._conflict_since[cam] >= cc["sustain_seconds"]:
                    self._fired.add((cam, "conflict"))
                    out.append(self._make(
                        "conflict_candidate", obs,
                        f"{len(dets)} tracks within {cc['proximity_px']}px with motion "
                        f"energy {obs.motion_energy:.2f} ≥ {cc['motion_energy_threshold']} "
                        f"sustained {cc['sustain_seconds']}s",
                        "high",
                        {"tracks": len(dets), "motion_energy": obs.motion_energy}))
            else:
                self._conflict_since.pop(cam, None)
        return out
