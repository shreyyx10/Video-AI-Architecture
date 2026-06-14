"""SafeSight Layer 3 – Rule Engine (REAL in demo).

Stateless per-frame evaluation plus small per-room state machines
(sustain windows) so single-frame flickers never raise alerts.
Runs on the edge node; input is lightweight detection output only.
"""
from __future__ import annotations

import datetime as dt
from collections import defaultdict

from src.models import FrameObservation


class RuleEngine:
    def __init__(self, rooms: dict, rules: dict):
        self.rooms = rooms                      # room_id -> room config
        self.rules = rules
        self._sustain: dict = defaultdict(dict)  # room_id -> {rule: first_ts}

    # ---------- helpers -------------------------------------------------
    def _in_off_hours(self, room: dict, ts: float, tz_offset_h: int = 10) -> bool:
        off = room.get("off_hours")
        if not off:
            return False
        local = dt.datetime.utcfromtimestamp(ts) + dt.timedelta(hours=tz_offset_h)
        t = local.time()
        start = dt.time.fromisoformat(off["start"])
        end = dt.time.fromisoformat(off["end"])
        if start <= end:
            return start <= t <= end
        return t >= start or t <= end          # window crosses midnight

    def _sustained(self, room_id: str, rule: str, ts: float, active: bool, need_s: float) -> bool:
        state = self._sustain[room_id]
        if not active:
            state.pop(rule, None)
            return False
        state.setdefault(rule, ts)
        return (ts - state[rule]) >= need_s

    # ---------- main entry ----------------------------------------------
    def evaluate(self, obs: FrameObservation) -> list:
        """Returns a list of rule findings: dicts with type/severity/reason."""
        findings = []
        room = self.rooms[obs.room_id]

        # Gate: empty room -> nothing else runs (compute saver)
        if obs.occupancy == 0 and self.rules["occupancy"]["empty_room_skip"]:
            self._sustain[obs.room_id].clear()
            return findings

        # Off-hours presence
        oh = self.rules["off_hours_presence"]
        if oh["enabled"] and self._in_off_hours(room, obs.ts):
            confident = any(d.confidence >= oh["min_confidence"] for d in obs.detections)
            if self._sustained(obs.room_id, "off_hours", obs.ts, confident, oh["sustain_seconds"]):
                findings.append({
                    "type": "off_hours_presence",
                    "severity": oh["severity"],
                    "reason": (f"{obs.occupancy} person(s) detected in {room['name']} during "
                               f"configured off-hours window "
                               f"({room['off_hours']['start']}–{room['off_hours']['end']})"),
                })

        # Overcrowding
        oc = self.rules["occupancy"]["overcrowding"]
        if oc["enabled"]:
            over = obs.occupancy > room["occupancy_limit"]
            if self._sustained(obs.room_id, "overcrowd", obs.ts, over, oc["sustain_seconds"]):
                findings.append({
                    "type": "overcrowding",
                    "severity": oc["severity"],
                    "reason": (f"Occupancy {obs.occupancy} exceeds configured limit "
                               f"{room['occupancy_limit']} for {room['name']} "
                               f"(sustained > {oc['sustain_seconds']}s)"),
                })
        return findings
