"""
B21 calibration probe for the local person check. Reads only; changes nothing.

For every original photo it asks MediaPipe for a pose at several detection-confidence levels
(0.5 = the default the gate uses today ... 0.95). A real person is usually still found at
high levels; a pose "seen" in a flat-lay shirt usually disappears early. The highest level at
which a pose is still found tells us where to set the gate's own detector.

It also draws the points it found on a copy of each photo that has a pose, in
scripts/out/probe/ (git-ignored), so you can see WHAT MediaPipe took for a face or legs.

  python -m scripts.b21_pose_probe --user 15bacab3-5873-401b-9c9a-52f8b3eeeaf7
  python -m scripts.b21_pose_probe <item_id> [<item_id> ...]
"""

import argparse
import os
import sys

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw

from core.config.settings import settings
from core.storage.supabase_client import supabase
from pipelines.garment_gate import judge_pose, working_copy
from scripts.b21_backfill import OUT_DIR, _download, _s3
from workers.avatar.pose_estimator import LANDMARK_NAMES

PROBE_DIR = os.path.join(OUT_DIR, "probe")
LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
COLOURS = {"face": (255, 0, 0), "upper": (0, 200, 0), "lower": (0, 120, 255)}


def _detector(level: float):
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=settings.POSE_MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        min_pose_detection_confidence=level,
        min_pose_presence_confidence=level,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _points(result) -> dict | None:
    if not result.pose_landmarks:
        return None
    return {n: {"x": p.x, "y": p.y, "visibility": p.visibility, "presence": p.presence}
            for n, p in zip(LANDMARK_NAMES, result.pose_landmarks[0])}


def _draw(rgb, points: dict, path: str) -> None:
    img = Image.fromarray(rgb).copy()
    d = ImageDraw.Draw(img)
    w, h = img.size
    for i, (name, p) in enumerate(points.items()):
        if p["visibility"] < 0.45:
            continue
        group = "face" if i <= 10 else ("upper" if i <= 22 else "lower")
        x, y = p["x"] * w, p["y"] * h
        d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=COLOURS[group], width=3)
        d.text((x + 8, y - 6), name, fill=COLOURS[group])
    img.save(path, quality=90)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--user")
    args = ap.parse_args()
    q = supabase.table("closet_items").select("item_id, category, item_type, original_image_url")
    if args.ids:
        q = q.in_("item_id", args.ids)
    elif args.user:
        q = q.eq("user_id", args.user)
    else:
        print(__doc__)
        return 1
    rows = [r for r in (q.order("created_at").execute().data or []) if r.get("original_image_url")]

    os.makedirs(PROBE_DIR, exist_ok=True)
    detectors = {lv: _detector(lv) for lv in LEVELS}
    s3 = _s3()
    print(f"{'item':10} {'garment':28} {'highest level with a pose':>26}  verdict@0.5")
    for row in rows:
        rgb, _ = working_copy(_download(s3, row["original_image_url"]))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb.copy())
        highest, first = None, None
        for lv in LEVELS:
            pts = _points(detectors[lv].detect(image))
            if pts is None:
                break
            highest = lv
            if first is None:
                first = pts
        verdict = judge_pose(first)
        label = f"{row.get('category')}/{row.get('item_type')}"[:28]
        print(f"{str(row['item_id'])[:8]:10} {label:28} {str(highest or '-'):>26}  {verdict['result']}"
              f"  face {verdict['face']} body {verdict['body']} legs {verdict.get('legs')} feet {verdict.get('feet')}")
        if first:
            _draw(rgb, first, os.path.join(PROBE_DIR, f"{str(row['item_id'])[:8]}_{highest}.jpg"))
    print(f"\nDrawings of every photo with a pose: {PROBE_DIR}")
    if os.name == "nt":
        os.startfile(os.path.abspath(PROBE_DIR))
    return 0


if __name__ == "__main__":
    sys.exit(main())