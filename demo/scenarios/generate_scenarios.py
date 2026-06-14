"""Generates the three detection streams used by the demo.

Each scenario file is a list of frame observations - the exact JSON shape
the edge detector (YOLO26n + ByteTrack) would publish at 4 fps.

Spatial detections (bounding boxes, who/where/how many people) are REAL,
taken from demo/data/real_frame_data.json, which is built by
demo/data/build_real_data.py directly from two public datasets that ship
in this project folder:

  * EPFL-RLC Multi-Camera Pedestrian Dataset (EPFL-RLC_dataset/)
      -> Scenario 1 (normal daytime occupancy, 2 people)
      -> Scenario 2a (off-hours corridor presence, 1 person)
      -> Scenario 2b (overcrowding, 4 people in a 3-person room)

  * UR Fall Detection Dataset v1, Roboflow YOLOv8 export
    ("UR Fall Detection Dataset.v1i.yolov8"/), sequence fall-01-cam0-rgb
      -> Scenario 3 (fall -> prolonged stillness)

Where the source datasets give a single still frame (EPFL-RLC scenarios)
or a short ~5s clip (UR Fall, 160 frames), the stream is extended in time
so the rule/escalation sustain windows can be exercised. Each such
extension is a clearly labelled ASSUMPTION (e.g. "occupancy persists for
the sustain window") or SIMULATED value (e.g. post-fall motion energy for
the part of the 120s stillness window beyond the real 160-frame clip).
See docs/datasets/ for the full provenance writeup.

Epoch base: 2026-06-12 (UTC). Site timezone UTC+10 (Australia/Sydney).
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).parent
DATA = json.loads((ROOT / "demo" / "data" / "real_frame_data.json").read_text())
FPS_INTERVAL = 0.25  # 4 fps


def frames(camera, room, t0, n, dt, builder):
    out = []
    for i in range(n):
        ts = t0 + i * dt
        dets, motion = builder(i, ts)
        out.append({"camera_id": camera, "room_id": room, "ts": round(ts, 4),
                    "detections": dets, "motion_energy": round(motion, 4)})
    return out


def person(track, bbox_xywh, conf):
    x, y, w, h = bbox_xywh
    return {"track_id": track, "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
            "confidence": conf}


# ---------------------------------------------------------------- Scenario 1
# REAL: EPFL-RLC frame 100352 (cam0 + cam2), 2 people, Common Room A, 14:00 AEST.
# ASSUMPTION: the same real detections persist for the 30s sample window
# (a room's occupancy does not change frame-to-frame at 4 fps); ambient
# motion energy (0.10-0.13) is an assumed "two people present, low activity"
# baseline - EPFL-RLC ships single annotated frames, not motion data.
def s1():
    t0 = 1781236800.0  # 2026-06-12 04:00:00 UTC = 14:00 AEST
    s1d = DATA["epfl_rlc"]["scenario1_normal"]
    p1, p2 = s1d["people"]  # numPosition 1523, 1300

    def b_cam0(i, ts):
        dets = [person(31, p1["views"]["cam0"]["bbox_xywh"], 0.91),
                person(32, p2["views"]["cam0"]["bbox_xywh"], 0.90)]
        return dets, 0.10 + 0.03 * ((i % 7) / 7)

    def b_cam2(i, ts):
        dets = [person(31, p1["views"]["cam2"]["bbox_xywh"], 0.89),
                person(32, p2["views"]["cam2"]["bbox_xywh"], 0.88)]
        return dets, 0.10 + 0.03 * ((i % 7) / 7)

    n = int(30 / FPS_INTERVAL)
    a = frames("CAM-101", "ROOM-101", t0, n, FPS_INTERVAL, b_cam0)
    b = frames("CAM-101B", "ROOM-101", t0, n, FPS_INTERVAL, b_cam2)
    return a + b


# ---------------------------------------------------------------- Scenario 2
# (a) REAL: EPFL-RLC frame 100445 (cam0 + cam1), 1 person, corridor, 02:15 AEST
#     (off-hours). Seen by BOTH corridor cameras -> dedup must produce a
#     single merged alert.
# (b) REAL: EPFL-RLC frame 101984 (cam0 + cam1), 4 people, Activity Room B
#     (limit 3), 15:00 AEST -> overcrowding.
# ASSUMPTION (both): the real per-frame bounding boxes persist for the
# sample window (sustain windows need >1 frame); detection confidence
# (0.85) and motion energy (0.06 corridor / 0.14 crowd, intentionally
# below the 0.15 conflict threshold) are assumed values for a single
# annotated still frame.
def s2():
    t0 = 1781194500.0  # 2026-06-11 16:15:00 UTC = 02:15 AEST (12th)
    s2a = DATA["epfl_rlc"]["scenario2_offhours"]
    p = s2a["people"][0]  # numPosition 1300

    def corridor_cam0(i, ts):
        return [person(11, p["views"]["cam0"]["bbox_xywh"], 0.85)], 0.06

    def corridor_cam1(i, ts):
        return [person(11, p["views"]["cam1"]["bbox_xywh"], 0.84)], 0.06

    n_corridor = int(20 / FPS_INTERVAL)
    a = frames("CAM-204A", "ROOM-204", t0, n_corridor, FPS_INTERVAL, corridor_cam0)
    b = frames("CAM-204B", "ROOM-204", t0 + 0.5, n_corridor, FPS_INTERVAL, corridor_cam1)

    t1 = 1781240400.0  # 2026-06-12 05:00:00 UTC = 15:00 AEST
    s2b = DATA["epfl_rlc"]["scenario2_overcrowding"]
    people = s2b["people"]  # numPosition 1527, 1307, 1459, 974

    def crowd_cam0(i, ts):
        return [person(41 + k, pp["views"]["cam0"]["bbox_xywh"], 0.86)
                for k, pp in enumerate(people)], 0.14

    def crowd_cam1(i, ts):
        return [person(41 + k, pp["views"]["cam1"]["bbox_xywh"], 0.85)
                for k, pp in enumerate(people)], 0.14

    n_crowd = int(20 / FPS_INTERVAL)
    c = frames("CAM-102", "ROOM-102", t1, n_crowd, FPS_INTERVAL, crowd_cam0)
    d = frames("CAM-102B", "ROOM-102", t1, n_crowd, FPS_INTERVAL, crowd_cam1)
    return a + b + c + d


# ---------------------------------------------------------------- Scenario 3
# REAL: UR Fall Detection Dataset, sequence fall-01-cam0-rgb, frames 1-160
# sampled every 7th frame (dt = 7/30 s, ~4 fps of the 30 fps source). Real
# bounding boxes drive a genuine aspect-ratio flip (0.41 -> 1.80) and
# real downward centroid velocity (~198 px/s) that trips the L4
# fall_candidate heuristic at frames 106 -> 113 exactly as configured
# (aspect_ratio_flip=1.3, vertical_velocity_px_s=180) - no threshold
# changes. Motion energy for these 23 frames is REAL grayscale
# frame-differencing on the actual UR Fall images.
#
# SIMULATED EXTENSION: the real clip is ~5.4s; the demo's prolonged-
# stillness rule needs 120s of continuous low motion. Frames 24+ repeat
# the final real "lying" bounding box (frame 155) with a SIMULATED low
# motion-energy value (0.008), modelling "person remains down, motionless"
# for the remainder of the window - clearly separable in
# demo/data/real_frame_data.json (only the first 23 entries are real).
def s3():
    t0 = 1781224200.0  # 2026-06-12 00:30:00 UTC = 10:30 AEST
    seq = DATA["ur_fall"]["sequence"]
    dt = DATA["ur_fall"]["dt_seconds"]
    real_n = len(seq)                       # 23
    target_total_s = 140.0
    total_n = int(target_total_s / dt) + 1  # ~601

    last_bbox = seq[-1]["bbox_xywh"]

    def b(i, ts):
        if i < real_n:
            entry = seq[i]
            motion = entry["motion_energy_vs_prev"]
            if motion is None:               # first frame: no prior frame to diff
                motion = seq[1]["motion_energy_vs_prev"]
            return [person(7, entry["bbox_xywh"], 0.90)], motion
        return [person(7, last_bbox, 0.90)], 0.008   # SIMULATED post-clip stillness

    return frames("CAM-310", "ROOM-310", t0, total_n, dt, b)


if __name__ == "__main__":
    for name, fn in [("scenario1_normal_daytime", s1),
                     ("scenario2_offhours_overcrowding", s2),
                     ("scenario3_fall_stillness", s3)]:
        path = OUT / f"{name}.json"
        path.write_text(json.dumps(fn(), indent=1))
        print(f"wrote {path.name}: {len(json.loads(path.read_text()))} frames")
