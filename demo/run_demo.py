"""SafeSight demo runner.

Replays synthetic detection streams (standing in for live YOLO26n+ByteTrack
edge output) through the REAL rule engine, REAL escalation heuristics,
SIMULATED deep analysis, and REAL alert engine, then writes:
  * demo/alerts/alerts_<scenario>.json
  * demo/alerts/sample_alerts.json (all scenarios)
  * demo/dashboard.html (Layer 7 human-review mock UI)

Usage:
  python demo/run_demo.py            # all three scenarios
  python demo/run_demo.py --scenario 3
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.models import Detection, FrameObservation  # noqa: E402
from src.rule_engine import RuleEngine  # noqa: E402
from src.escalation import EscalationDetector  # noqa: E402
from src.deep_analysis import DeepAnalyzer  # noqa: E402
from src.alert_engine import AlertEngine  # noqa: E402
from demo.make_dashboard import render_dashboard  # noqa: E402

SCEN = {
    "1": ("scenario1_normal_daytime", "Scenario 1 – Normal Daytime Occupancy"),
    "2": ("scenario2_offhours_overcrowding", "Scenario 2 – Off-Hours Presence + Overcrowding"),
    "3": ("scenario3_fall_stillness", "Scenario 3 – Fall → Prolonged Stillness (safety event)"),
}

# Real-vs-assumed data provenance shown in the run log. See
# docs/datasets/epfl-rlc-dataset.md and docs/datasets/ur-fall-dataset.md for
# the full writeup. Detection bounding boxes below are REAL dataset ground
# truth; detector confidence scores and temporal persistence/extension are
# ASSUMED or SIMULATED as noted.
DATASET_NOTES = {
    "1": "REAL bboxes: EPFL-RLC frame 100352 (cam0+cam2, 2 people). "
         "ASSUMED: detections persist across the 30s window; confidence/motion values.",
    "2": "REAL bboxes: EPFL-RLC frame 100445 (1 person, off-hours corridor) + "
         "frame 101984 (4 people, Activity Room B). "
         "ASSUMED: detections persist across each sample window; confidence/motion values.",
    "3": "REAL bboxes (frames 1-23 of stream): UR Fall Detection Dataset, "
         "sequence fall-01-cam0-rgb, frames 1-160 sampled every 7th (~4 fps of 30 fps source); "
         "real grayscale frame-diff motion energy. "
         "fall_candidate triggers on real aspect-ratio flip + downward velocity, no threshold changes. "
         "SIMULATED (frames 24+): post-clip lying-still continuation to reach the 120s stillness window.",
}


def load_cfg():
    cfg_dir = ROOT / "demo" / "config"
    cams = yaml.safe_load((cfg_dir / "cameras.yaml").read_text())
    rules = yaml.safe_load((cfg_dir / "rules.yaml").read_text())
    esc = yaml.safe_load((cfg_dir / "escalation.yaml").read_text())
    rooms = {r["room_id"]: r for r in cams["rooms"]}
    cam_room = {c["camera_id"]: c["room_id"] for c in cams["cameras"]}
    return rooms, cam_room, rules, esc


def obs_from_json(j: dict) -> FrameObservation:
    return FrameObservation(
        camera_id=j["camera_id"], room_id=j["room_id"], ts=j["ts"],
        detections=[Detection(d["track_id"], tuple(d["bbox"]), d["confidence"])
                    for d in j["detections"]],
        motion_energy=j["motion_energy"])


def run_scenario(key: str, rooms, rules, esc_cfg, log) -> list:
    name, title = SCEN[key]
    stream = json.loads((ROOT / "demo" / "scenarios" / f"{name}.json").read_text())
    log(f"\n{'='*78}\n{title}\n{'='*78}")
    log(f"Input: detection stream ({len(stream)} frames @ ~4 fps) — "
        f"stands in for edge YOLO26n+ByteTrack output")
    log(f"Data: {DATASET_NOTES[key]}")

    rule_engine = RuleEngine(rooms, rules)                     # REAL
    escalator = EscalationDetector(rules, esc_cfg)             # REAL
    deep = DeepAnalyzer(esc_cfg)                               # SIMULATED
    alerts_engine = AlertEngine(rules, esc_cfg["severity_matrix"])  # REAL

    rule_alerts, candidates = [], []
    rule_fired, rule_alert_map = set(), {}
    for j in sorted(stream, key=lambda x: x["ts"]):
        obs = obs_from_json(j)
        for f in rule_engine.evaluate(obs):
            tag = (obs.room_id, f["type"])
            if tag not in rule_fired:
                rule_fired.add(tag)
                log(f"  [L3 RULE] {obs.camera_id} t={obs.ts:.1f}: {f['type']} -> {f['reason']}")
            a = alerts_engine.from_rule(f, obs.room_id, [obs.camera_id], obs.ts, obs.occupancy)
            if a:
                rule_alert_map[tag] = a
                rule_alerts.append(a)
            elif tag in rule_alert_map and obs.camera_id not in rule_alert_map[tag].camera_ids:
                ex = rule_alert_map[tag]          # multi-camera merge onto existing card
                ex.camera_ids = sorted(set(ex.camera_ids + [obs.camera_id]))
                ex.deduplicated_cameras = len(ex.camera_ids)
                log(f"  [L6 MERGE] {ex.alert_id}: {obs.camera_id} covers same room/event "
                    f"-> merged, no second alert")
        for ev in escalator.process(obs):
            candidates.append(ev)
            log(f"  [L4 ESCALATE] {ev.event_type} ({ev.event_id}) on {obs.camera_id}: "
                f"{ev.trigger_reason}")
            log(f"               evidence clip buffered: {ev.clip_ref}")

    # multi-camera merge before deep analysis
    merged = alerts_engine.merge_room_events(candidates)
    deep_alerts = []
    for ev in merged:
        res = deep.analyze(ev)
        decision = deep.decide(res)
        log(f"  [L5 DEEP-SIM] {ev.event_id}: action='{res.action_class}' "
            f"conf={res.action_confidence:.2f} combined={res.combined_score:.2f} "
            f"-> decision: {decision}  [SIMULATED]")
        a = alerts_engine.from_deep_analysis(ev, res, decision)
        if a:
            deep_alerts.append(a)

    all_alerts = rule_alerts + deep_alerts
    # consolidate multi-camera rule alerts (same room+type) into one card
    final, seen = [], {}
    for a in all_alerts:
        k = (a.room_id, a.event_type)
        if k in seen:
            seen[k].camera_ids = sorted(set(seen[k].camera_ids) | set(a.camera_ids))
            seen[k].deduplicated_cameras = len(seen[k].camera_ids)
        else:
            seen[k] = a
            final.append(a)

    if not final:
        log("  [L6 ALERT] No alert generated — ordinary activity logged to "
            "occupancy time-series only.  ✔ expected for this scenario")
    for a in final:
        log(f"  [L6 ALERT] {a.alert_id} | {a.event_type} | severity={a.severity} | "
            f"conf={a.confidence:.2f} | cams={','.join(a.camera_ids)}")
    log(f"  [L6 DEDUP] duplicate/merged suppressions this run: "
        f"{alerts_engine.suppressed_duplicates}")
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["1", "2", "3", "all"], default="all")
    args = ap.parse_args()
    rooms, _, rules, esc_cfg = load_cfg()
    keys = ["1", "2", "3"] if args.scenario == "all" else [args.scenario]

    out_dir = ROOT / "demo" / "alerts"
    out_dir.mkdir(exist_ok=True)
    everything = {}
    for k in keys:
        alerts = run_scenario(k, rooms, rules, esc_cfg, print)
        payload = [a.to_dict() for a in alerts]
        (out_dir / f"alerts_scenario{k}.json").write_text(json.dumps(payload, indent=2))
        everything[SCEN[k][1]] = payload
    (out_dir / "sample_alerts.json").write_text(json.dumps(everything, indent=2))
    render_dashboard(everything, ROOT / "demo" / "dashboard.html")
    print(f"\nWrote alert JSON to demo/alerts/ and review UI to demo/dashboard.html")


if __name__ == "__main__":
    main()
