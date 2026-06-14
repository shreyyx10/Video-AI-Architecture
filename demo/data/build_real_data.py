"""Builds demo/data/real_frame_data.json from the two real public datasets
that ship in this project folder:

  * EPFL-RLC Multi-Camera Pedestrian Dataset  -> EPFL-RLC_dataset/
    Used for Scenario 1 (normal daytime occupancy) and Scenario 2
    (off-hours presence + overcrowding). Real, calibrated 3-camera
    bounding-box ground truth for people standing in a room.

  * UR Fall Detection Dataset (Roboflow export, YOLOv8 format)
    -> "UR Fall Detection Dataset.v1i.yolov8"/
    Used for Scenario 3 (fall -> prolonged stillness). Real per-frame
    bounding boxes for sequence fall-01-cam0-rgb, sampled every 7th
    frame (~4 fps of the underlying 30 fps recording).

This script reads the raw dataset files, extracts the bounding boxes and
images needed for the demo, copies the referenced JPEGs into
demo/data/<dataset>/..., computes real motion-energy values for the
UR Fall sequence via grayscale frame differencing (no synthetic numbers),
and writes everything to demo/data/real_frame_data.json.

demo/scenarios/generate_scenarios.py reads that JSON and turns it into the
FrameObservation streams the real rule/escalation/alert pipeline consumes.
Run this script again any time the source datasets change.
"""
from __future__ import annotations

import json
import pathlib
import re
import shutil

from PIL import Image, ImageChops, ImageStat

ROOT = pathlib.Path(__file__).resolve().parents[2]
EPFL = ROOT / "EPFL-RLC_dataset"
URFALL = ROOT / "UR Fall Detection Dataset.v1i.yolov8"
OUT_DIR = pathlib.Path(__file__).parent


# --------------------------------------------------------------------------- EPFL-RLC
def epfl_frame(frame_id: str, cams: list[str], out_subdir: str) -> dict:
    """Pull every annotated person for `frame_id` from mv_examples/positive.json,
    return their per-camera bboxes, and copy the source JPEGs locally."""
    positive = json.loads((EPFL / "mv_examples" / "positive.json").read_text())
    people = []
    for ex in positive:
        views = {v["viewNum"]: v for v in ex["views"]}
        # all examples in positive.json carry the same frame id across views
        sample_view = ex["views"][0]
        m = re.search(r"_(\d+)\.jpeg", sample_view["imageFile"])
        if not m or m.group(1) != frame_id:
            continue
        person = {"num_position": ex["numPosition"], "views": {}}
        for cam_idx, cam_name in enumerate(["cam0", "cam1", "cam2"]):
            if cam_name not in cams:
                continue
            v = views.get(cam_idx)
            if v is None or v["xmin"] < 0:
                continue
            x, y = v["xmin"], v["ymin"]
            w, h = v["xmax"] - v["xmin"], v["ymax"] - v["ymin"]
            person["views"][cam_name] = {"bbox_xywh": [x, y, w, h],
                                           "aspect_ratio": round(w / h, 3)}
        people.append(person)

    images = {}
    out_dir = OUT_DIR / "epfl_rlc" / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    for cam_idx, cam_name in enumerate(["cam0", "cam1", "cam2"]):
        if cam_name not in cams:
            continue
        src = EPFL / "frames" / cam_name / f"RLCAFTCONF-C{cam_idx}_{frame_id}.jpeg"
        dst = out_dir / src.name
        if src.exists():
            shutil.copy(src, dst)
            images[cam_name] = str(dst.relative_to(ROOT))

    return {"frame_id": frame_id, "image_size": [480, 270],
            "people": people, "images": images}


def build_epfl() -> dict:
    return {
        "source": "EPFL-RLC Multi-Camera Pedestrian Dataset "
                  "(EPFL-RLC_dataset/, mv_examples/positive.json ground truth)",
        # Scenario 1: 2 annotated people, Common Room A, daytime -> no alert expected
        "scenario1_normal": epfl_frame("100352", ["cam0", "cam2"], "scenario1_normal"),
        # Scenario 2a: 1 annotated person, corridor, off-hours -> off-hours alert
        "scenario2_offhours": epfl_frame("100445", ["cam0", "cam1"], "scenario2_offhours"),
        # Scenario 2b: 4 annotated people, Activity Room B (limit 3) -> overcrowding
        "scenario2_overcrowding": epfl_frame("101984", ["cam0", "cam1"], "scenario2_overcrowding"),
    }


# --------------------------------------------------------------------------- UR Fall
def build_ur_fall() -> dict:
    splits = ["train", "valid", "test"]
    by_frame = {}
    for split in splits:
        img_dir = URFALL / split / "images"
        lbl_dir = URFALL / split / "labels"
        for f in img_dir.iterdir():
            m = re.match(r"fall-01-cam0-rgb-(\d+)_png", f.name)
            if not m:
                continue
            frame_num = int(m.group(1))
            lbl = (lbl_dir / (f.stem + ".txt")).read_text().strip()
            by_frame[frame_num] = (split, f.name, lbl)

    sample_frames = list(range(1, 161, 7))  # every 7th of 160 frames ~ 4 fps of 30 fps source
    out_dir = OUT_DIR / "ur_fall" / "fall-01-cam0"
    out_dir.mkdir(parents=True, exist_ok=True)

    W, H = 640, 480
    sequence = []
    prev_img = None
    for frame_num in sample_frames:
        split, fname, lbl = by_frame[frame_num]
        line = lbl.splitlines()[0]
        cls, cx, cy, w, h = line.split()
        cx, cy, w, h = float(cx), float(cy), float(w), float(h)
        bw, bh = w * W, h * H
        x, y = cx * W - bw / 2, cy * H - bh / 2

        src = URFALL / split / "images" / fname
        dst = out_dir / fname
        shutil.copy(src, dst)

        img = Image.open(src).convert("L")
        motion_energy = None
        if prev_img is not None:
            diff = ImageChops.difference(img, prev_img)
            motion_energy = round(ImageStat.Stat(diff).mean[0] / 255.0, 4)
        prev_img = img

        sequence.append({
            "frame": frame_num, "split": split,
            "image": str(dst.relative_to(ROOT)),
            "class": "fall" if cls == "0" else "person",
            "bbox_xywh": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
            "aspect_ratio": round(bw / bh, 3),
            "motion_energy_vs_prev": motion_energy,  # REAL grayscale frame-diff, 0..1
        })

    return {
        "source": "UR Fall Detection Dataset v1 (Roboflow esanss2/ur-fall-detection-"
                  "dataset-sz1fh, YOLOv8 export). Sequence fall-01-cam0-rgb, "
                  "frames 1-160, sampled every 7th frame (dt=7/30s, ~4 fps).",
        "classes": ["fall", "person"],
        "image_size": [W, H],
        "dt_seconds": 7 / 30,
        "sequence": sequence,
    }


if __name__ == "__main__":
    data = {"epfl_rlc": build_epfl(), "ur_fall": build_ur_fall()}
    out = OUT_DIR / "real_frame_data.json"
    out.write_text(json.dumps(data, indent=2))
    print(f"wrote {out.relative_to(ROOT)}")
    print(f"  EPFL S1 people: {len(data['epfl_rlc']['scenario1_normal']['people'])}")
    print(f"  EPFL S2a people: {len(data['epfl_rlc']['scenario2_offhours']['people'])}")
    print(f"  EPFL S2b people: {len(data['epfl_rlc']['scenario2_overcrowding']['people'])}")
    print(f"  UR Fall sequence frames: {len(data['ur_fall']['sequence'])}")
