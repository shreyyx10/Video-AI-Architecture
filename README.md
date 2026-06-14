# SafeSight Demo — Layered Video AI for Room Safety Monitoring

**By Shreyansh Srivastava** · Sydney, Australia · shreyyys99@gmail.com ·
[linkedin.com/in/shreyanshss](https://linkedin.com/in/shreyanshss)

This is the runnable demo for **SafeSight**, a layered, edge-first video AI design
for monitoring supervised indoor environments (residential care, education,
behavioral health) and surfacing safety-relevant events — off-hours presence,
overcrowding, possible falls, prolonged stillness, physical conflict — for
**human review** within seconds, at a scale of **1,000+ cameras**, without
running expensive AI on every frame.

> This is an **architecture + demo** submission, not production code. The demo
> replays detection streams whose bounding boxes are **real ground truth** from
> two public datasets (EPFL-RLC Multi-Camera Pedestrian Dataset, UR Fall
> Detection Dataset) through the **real** rule, escalation, deduplication and
> alert layers; the detector itself and the Layer 5 deep-analysis models are
> **simulated** and clearly labelled as such. See
> [Real vs Simulated](#real-vs-simulated) below.

---

## The one-paragraph design

Video never leaves the site. Each edge node (one mid-range GPU, ~48 cameras)
samples streams at 4 fps and runs continuous lightweight analysis: YOLO26n
person detection, ByteTrack IDs, occupancy counting, motion energy. A
YAML-configured rule engine turns detections directly into fast alerts
(off-hours, overcrowding, 5–15 s). Cheap high-recall heuristics nominate
*candidate* safety events (fall, stillness, conflict), cut a ±10 s evidence
clip from a RAM ring buffer, and publish to a message queue. Only those
candidates (~1–5% of streams at any time) reach the site GPU server, where
pose estimation, an LSTM action classifier, trajectory analysis and a
selectively-invoked Moondream2 (1.8B) VLM confirm or suppress the event
(10–30 s). The alert engine deduplicates per room, merges multi-camera views,
caps reviewer workload, and pushes explainable alert cards to a review
dashboard. Reviewer dismissals feed a false-positive feedback loop.

## Repository layout

| Path | What it is |
|---|---|
| `demo/run_demo.py` | End-to-end demo: replays 3 scenarios through the real pipeline |
| `demo/scenarios/` | Detection streams + generator — bounding boxes are **real**, taken from `demo/data/real_frame_data.json` |
| `demo/data/build_real_data.py` | Extracts real bboxes/motion energy from EPFL-RLC and UR Fall datasets into `demo/data/real_frame_data.json` |
| `demo/data/epfl_rlc/`, `demo/data/ur_fall/` | Real source frames/images used by the 3 scenarios |
| `demo/config/` | `cameras.yaml`, `rules.yaml`, `escalation.yaml` — full configuration examples |
| `demo/alerts/` | Generated alert JSON, one file per scenario plus `sample_alerts.json` |
| `demo/dashboard.html` | Layer-7 human review UI (generated; open in any browser) |
| `demo/make_dashboard.py` | Renders `dashboard.html` from alert JSON |
| `src/` | Rule engine, escalation heuristics, deep-analysis stub, alert engine — the **real** logic the demo runs |

## Run the demo (30 seconds, no GPU)

```bash
pip install -r requirements.txt        # just pyyaml
python demo/run_demo.py                # all three scenarios
python demo/run_demo.py --scenario 3   # fall → stillness only
open demo/dashboard.html               # review the generated alert queue
```

Each run prints a layer-by-layer trace (L3 rules, L4 escalation, L5
deep-analysis simulation, L6 alerts/dedup) and (re)writes
`demo/alerts/*.json` and `demo/dashboard.html`. Alert IDs are random and will
differ between runs.

### Expected behaviour

| Scenario | Input (REAL bboxes from public datasets) | Pipeline path | Result |
|---|---|---|---|
| 1. Normal daytime | EPFL-RLC frame 100352 — 2 people, cam0+cam2 (`CAM-101`/`CAM-101B`), Common Room A, 14:00 | L2 → L3 (no rule hit) | **No alert**; occupancy logged |
| 2. Off-hours + overcrowding | EPFL-RLC frame 100445 — 1 person, cam0+cam1 (`CAM-204A`/`CAM-204B`), corridor 02:15; frame 101984 — 4 people, cam0+cam1 (`CAM-102`/`CAM-102B`), room limit 3, 15:00 | L2 → L3 → L6 | **2 rule alerts** (`off_hours_presence` high, `overcrowding` medium), each pair of cameras **merged into one card** |
| 3. Fall → stillness | UR Fall `fall-01-cam0-rgb` — real walk→fall→lying sequence (23 sampled frames, `CAM-310`), extended with simulated stillness to 120 s | L2 → L4 escalate → L5 deep (sim) → L6 | **Critical fall alert** (conf 0.86, bbox aspect 0.84→1.80, centroid velocity 198 px/s) + high stillness alert (conf 0.83), evidence clip refs |

## Real vs Simulated

| Component | Status | Reason |
|---|---|---|
| Bounding boxes (who/where/how many people) | **REAL** | Taken verbatim from EPFL-RLC ground truth (Scenarios 1–2) and the UR Fall Detection Dataset (Scenario 3, frames 1–23 of the stream) — no model inference |
| Motion energy, Scenario 3 frames 1–23 | **REAL** | Computed by grayscale frame-differencing (`PIL.ImageChops.difference`) on the actual UR Fall JPEGs |
| Rule engine (off-hours, overcrowding, sustain windows) | **REAL** | Core logic, runs in this demo on the real bboxes above |
| Escalation heuristics (fall/stillness/conflict triggers) | **REAL** | Real geometry/temporal math; Scenario 3's `fall_candidate` trips on real aspect-ratio flip (0.84→1.80) + real velocity (198 px/s), no threshold changes |
| Dedup, multi-camera merge, severity, workload caps | **REAL** | Runs in this demo; Scenario 2 genuinely merges two different real EPFL-RLC camera views per room |
| Alert JSON + review dashboard | **REAL** (output) / mock UI | Static HTML stands in for a FastAPI+WebSocket dashboard |
| YOLO26n + ByteTrack detector | **REAL bboxes + ASSUMED confidence** | The detector itself is not run live — dataset ground-truth bboxes stand in for its output; per-detection confidence scores (0.84–0.91) are assumed, representative values (neither dataset ships a confidence field). Production uses TensorRT INT8 |
| Temporal persistence / extension | **ASSUMED / SIMULATED** | EPFL-RLC ships single still frames, replayed across each sample window (assumed occupancy doesn't change frame-to-frame); UR Fall's real ~5.4 s clip is extended with a simulated "remains motionless" continuation to reach the 120 s stillness window |
| Pose / LSTM / trajectory / Moondream2 VLM (Layer 5) | **SIMULATED** | Deterministic annotated results; `simulated: true` stamped on every output |
| Message queue / cache / database / object storage | **ASSUMED** | In-process stand-ins implement identical contracts (`src/`) |
| Evidence clips | **MOCKED** | Object-storage keys generated; no video files in this repo (real source images for each scenario ship in `demo/data/`) |

## Model stack (2026)

| Layer | Model | Why this one | Alternative considered |
|---|---|---|---|
| L2 detection + tracking (edge) | **YOLO26n** (TensorRT INT8) + ByteTrack | NMS-free, edge-first architecture, fast CPU inference and better small/crowded-scene accuracy (directly relevant to the overcrowding scenario) | RF-DETR (more accurate, too heavy for ~48-cam edge nodes); YOLO26s/m |
| L5 pose + action (site) | RTMPose-m + LSTM | Interpretable pose features, cheap temporal classification | End-to-end video transformer (VideoMAE) — higher ceiling, opaque, data-hungry |
| L5 explanation (site, banded) | **Moondream2 (1.8B)** | Purpose-suited to structured scene description for safety monitoring; small enough to colocate on the site GPU; invoked only for the ~30% of candidates in the 0.45–0.80 confidence band | SmolVLM (256M–2B, smaller-footprint fallback); Qwen2.5-VL 3B/7B (stronger, 2–4× memory) |

All three swap points are explicit interfaces (`src/deep_analysis.py`, escalation
config) — none of this requires re-architecture if a pilot points at a different
model.

## Datasets

- **EPFL-RLC Multi-Camera Pedestrian Dataset** — Scenarios 1 & 2 source frames
- **UR Fall Detection Dataset** (Roboflow YOLOv8 export) — Scenario 3 source frames

Both are public research datasets; only the small excerpts needed to run the
demo are included under `demo/data/`.
