"""
UPLOAD-SPEED-1 step 3 (2026-12-17): does Bria give the same cut-out from a 1024 px photo as
from 1600 px? PAID: 2 Bria calls per piece ($0.018 each) - 8 pieces = 16 calls ~= $0.29.

Bria RMBG 2.0 works at 1024 x 1024 inside the model, and we only use its OUTLINE (make_cutout
lays it on the original's full-resolution pixels), so a 1024 px photo should give the same
cut-out with ~2.4x less to send and receive. This checks it on real closet pieces:

  for each piece: original -> Bria at 1600 and at 1024 -> both outlines scaled to the same
  size -> IoU of the garment area, mean outline difference near the edge, share of edge
  pixels that differ visibly; and a sheet for Keji's eye:
      original | cut-out from 1600 | cut-out from 1024 | where they differ (red)

    python -m scripts.bria_size_check --user 15bacab3-5873-401b-9c9a-52f8b3eeeaf7          (plan, free)
    python -m scripts.bria_size_check --user 15bacab3-5873-401b-9c9a-52f8b3eeeaf7 --yes    (spends)
Options: --n 8   --small 1024   --items id1,id2 (item_id prefixes)

Pass (switch GARMENT_BRIA_SIDE=1024): the outline moves <= 1.5 px on average (at the 1600 frame)
on every piece AND the sheets look the same to Keji. (IoU is shown too; drawing the same shape
at two resolutions alone costs ~0.5 % IoU, so IoU isn't the pass line.)
Output (git-ignored): scripts/out/bria_size/  (results.csv, sheet_<id>.jpg)
"""

import argparse
import csv
import io
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from core.storage.s3 import storage
from core.storage.supabase_client import supabase
from workers.wardrobe.background import USD_PER_IMAGE, remove_background
from workers.wardrobe.cutout import make_cutout

OUT = Path("scripts/out/bria_size")
BIG = 1600
VISIBLE = 16          # alpha above this = garment
EDGE_PX = 6           # edge band half-width (pixels at the 1600 size)
VISIBLE_DIFF = 64     # alpha difference a person can see
SHEET_H = 480


def _alpha(png: bytes, size: tuple[int, int]) -> np.ndarray:
    img = Image.open(io.BytesIO(png))
    a = img.getchannel("A") if "A" in img.getbands() else img.convert("L")
    if a.size != size:
        a = a.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(a, dtype=np.float32)


def _edge_band(mask: np.ndarray) -> np.ndarray:
    m = Image.fromarray((mask * 255).astype(np.uint8))
    grow = np.asarray(m.filter(ImageFilter.MaxFilter(2 * EDGE_PX + 1))) > 0
    shrink = np.asarray(m.filter(ImageFilter.MinFilter(2 * EDGE_PX + 1))) > 0
    return grow & ~shrink


def _outline_shift(m1: np.ndarray, m2: np.ndarray) -> float:
    """Average distance (px) between the two outlines: area that differs / outline length."""
    img = Image.fromarray((m1 * 255).astype(np.uint8))
    inner = np.asarray(img.filter(ImageFilter.MinFilter(3))) > 0
    perimeter = max(1, int((m1 & ~inner).sum()))
    return float((m1 ^ m2).sum() / perimeter)


def _tile(img: Image.Image) -> Image.Image:
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    bg.alpha_composite(img)
    return bg.convert("RGB").resize((max(1, round(img.width * SHEET_H / img.height)), SHEET_H))


def _sheet(tiles: list[Image.Image], path: Path) -> None:
    w = sum(t.width for t in tiles) + 10 * (len(tiles) - 1)
    sheet = Image.new("RGB", (w, SHEET_H), "white")
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width + 10
    sheet.save(path, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--small", type=int, default=1024)
    ap.add_argument("--items", default="")
    ap.add_argument("--yes", action="store_true", help="really call Bria (spends)")
    args = ap.parse_args()

    rows = supabase.table("closet_items").select("item_id, item_type, original_image_url, photo_status")\
        .eq("user_id", args.user).eq("is_archived", False).order("created_at", desc=True)\
        .execute().data or []
    rows = [r for r in rows if r.get("original_image_url") and r.get("photo_status") != "needs_new_photo"]
    if args.items:
        wanted = [p.strip() for p in args.items.split(",") if p.strip()]
        rows = [r for r in rows if any(str(r["item_id"]).startswith(p) for p in wanted)]
    rows = rows[:args.n]
    cost = len(rows) * 2 * USD_PER_IMAGE
    print(f"pieces: {len(rows)}  Bria calls: {len(rows) * 2}  cost ~= ${cost:.2f}  ({BIG} vs {args.small} px)")
    for r in rows:
        print(f"  {str(r['item_id'])[:8]}  {r.get('item_type')}")
    if not args.yes:
        print("plan only - run again with --yes to spend")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for r in rows:
        iid = str(r["item_id"])[:8]
        original = storage.read(storage.key_from_url(r["original_image_url"]))
        t0 = time.perf_counter(); big_stats = {}
        big = remove_background(original, crop=False, send_side=BIG, stats=big_stats)
        t1 = time.perf_counter(); small_stats = {}
        small = remove_background(original, crop=False, send_side=args.small, stats=small_stats)
        t2 = time.perf_counter()

        frame = Image.open(io.BytesIO(big)).size              # compare at the 1600 frame
        a_big, a_small = _alpha(big, frame), _alpha(small, frame)
        m_big, m_small = a_big > VISIBLE, a_small > VISIBLE
        iou = float((m_big & m_small).sum() / max(1, (m_big | m_small).sum()))
        shift = _outline_shift(m_big, m_small)
        band = _edge_band(m_big) | _edge_band(m_small)
        diff = np.abs(a_big - a_small)
        edge_mean = float(diff[band].mean()) if band.any() else 0.0
        edge_visible = float((diff[band] > VISIBLE_DIFF).mean()) if band.any() else 0.0

        cut_big, cut_small = make_cutout(original, big), make_cutout(original, small)
        orig_img = ImageOps.exif_transpose(Image.open(io.BytesIO(original)))
        red = Image.new("RGB", frame, "white")
        red.paste((220, 30, 60), mask=Image.fromarray(((diff > VISIBLE_DIFF) * 255).astype(np.uint8)))
        _sheet([_tile(orig_img), _tile(Image.open(io.BytesIO(cut_big["bytes"]))),
                _tile(Image.open(io.BytesIO(cut_small["bytes"]))), _tile(red)], OUT / f"sheet_{iid}.jpg")

        row = {"item": iid, "type": r.get("item_type"), "outline_shift_px": round(shift, 2), "iou": round(iou, 4),
               "edge_mean_diff": round(edge_mean, 1), "edge_visible_share": round(edge_visible, 4),
               "sec_1600": round(t1 - t0, 1), "sec_small": round(t2 - t1, 1),
               "sent_1600": big_stats.get("bria_sent"), "sent_small": small_stats.get("bria_sent"),
               "back_1600": big_stats.get("bria_back"), "back_small": small_stats.get("bria_back")}
        results.append(row)
        print(f"  {iid}  shift {row['outline_shift_px']} px  IoU {row['iou']}  edge diff {row['edge_mean_diff']}  visible {row['edge_visible_share']:.2%}  "
              f"{row['sec_1600']} s -> {row['sec_small']} s  "
              f"sent {row['sent_1600']//1024} -> {row['sent_small']//1024} KB  back {row['back_1600']//1024} -> {row['back_small']//1024} KB")

    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader(); w.writerows(results)
    worst = max(r["outline_shift_px"] for r in results)
    print(f"\nworst outline shift {worst} px  ->  "
          f"{'PASS (<= 1.5 px): look at the sheets, then switch' if worst <= 1.5 else 'over 1.5 px: keep 1600'}")
    print(f"sheets: {OUT}  (original | from {BIG} | from {args.small} | differences in red)")


if __name__ == "__main__":
    main()
