"""
Render fidelity probe (2026-12-17, BACKEND_QUEUE item 1a). FREE: no FASHN, no AI calls.

Question: do Try-On Max renders change a garment's COLOUR and SIZE, and is it every garment
or only some? It measures renders that already exist; nothing new is rendered.

For every finished single-garment Try-On Max render of one user it:
  1. reads the garment cut-out we sent (clean_image_url, the same picture the closet shows)
     and its average colour (CIELAB) over the garment pixels;
  2. finds the garment in the render: the pixels that differ from the avatar photo (the AI only
     changes the clothes), and measures their average colour;
  3. reports  dL  (lightness change; + = the render is LIGHTER than the garment photo),
              dE  (overall colour difference, CIE76; under ~5 is hard to see, over ~10 obvious),
              dC  (chroma change; - = duller),
              rest_dL (lightness change OUTSIDE the garment: if this is large too, the AI
                       re-lit the whole photo, not just the garment),
              width (garment width / image width, to compare sizes between renders);
  4. names the closure the render was made with (default / buttoned / open) from its prompt hash
     (p2 since 2026-12-17; p1 renders still recognised via tryon/max_prompt_p1.py);
  5. saves a sheet per render: garment sent | avatar photo | render | garment area found.

    python -m scripts.render_fidelity_probe --user 15bacab3-5873-401b-9c9a-52f8b3eeeaf7
    python -m scripts.render_fidelity_probe --user ... --garments ac7fffb7,42b7a010,729ddf0c
Options: --limit 40 (renders, newest first)  --include-outdated

Output (git-ignored): scripts/out/fidelity/results.csv, summary.txt, sheets/*.jpg
"""

import argparse
import csv
import io
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from core.storage.s3 import storage
from core.storage.supabase_client import supabase
from tryon import max_prompt, max_prompt_p1          # p2 (today) and p1 (renders before 2026-12-17)
from tryon.max_prompt import prompt_hash

OUT = Path("scripts/out/fidelity")
SHEET_H = 480
DIFF_DE = 18.0          # a pixel counts as "changed by the AI" above this colour distance
MIN_AREA = 0.01         # garment area must be at least 1 % of the image


def _image(url_or_key: str | None) -> Image.Image | None:
    key = storage.key_from_url(url_or_key)
    if not key:
        return None
    try:
        return ImageOps.exif_transpose(Image.open(io.BytesIO(storage.read(key))))
    except Exception as exc:
        print(f"    could not read {key}: {exc}")
        return None


def _lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB -> float CIELAB (L 0-100, a/b about -128..127)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def _mean(lab: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return lab[mask].mean(axis=0)


def _chroma(v: np.ndarray) -> float:
    return float(np.hypot(v[1], v[2]))


def _garment_colour(cutout: Image.Image) -> tuple[np.ndarray, Image.Image]:
    """Average colour of the garment pixels of the cut-out, and the picture as it is sent
    (flattened on white, like tryon/vto_renderer._flatten_on_white)."""
    rgba = np.array(cutout.convert("RGBA"))
    mask = rgba[..., 3] > 200
    lab = _lab(np.ascontiguousarray(rgba[..., :3]))
    sent = Image.new("RGB", cutout.size, (255, 255, 255))
    sent.paste(cutout.convert("RGBA"), mask=cutout.convert("RGBA").split()[3])
    return _mean(lab, mask), sent


def _changed_area(avatar: Image.Image, render: Image.Image):
    """Mask of the pixels the AI changed (the garment), from avatar vs render."""
    w, h = render.size
    a = np.array(avatar.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
    r = np.array(render.convert("RGB"))
    la, lr = _lab(cv2.GaussianBlur(a, (5, 5), 0)), _lab(cv2.GaussianBlur(r, (5, 5), 0))
    dist = np.linalg.norm(la - lr, axis=2)
    mask = (dist > DIFF_DE).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None, lr, la
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    garment = labels == biggest
    if garment.mean() < MIN_AREA:
        return None, lr, la
    return garment, lr, la


def _closure_label(garment: dict, version: str) -> str:
    """Which closure a render was asked for, from its prompt hash. Knows p2 (today) and p1
    (renders made before 2026-12-17, recognised with the frozen tryon/max_prompt_p1.py)."""
    for mod in (max_prompt, max_prompt_p1):
        for label, fit in (("default", {}), ("buttoned", {"closure": "buttoned"}),
                           ("open", {"closure": "open"}), ("tucked", {"styling": "tucked"})):
            text = mod.build_prompt({**garment, "fit": fit})
            if version.endswith(f".{mod.PROMPT_VERSION}.{prompt_hash(text)}"):
                if label == "default":
                    return mod.closure_for(garment) or "none"   # p1: polos default to buttoned
                return label
    return "other-prompt"


def _sheet(panels: list[Image.Image], path: Path) -> None:
    tiles = []
    for p in panels:
        p = p.convert("RGB")
        tiles.append(p.resize((max(1, round(p.width * SHEET_H / p.height)), SHEET_H)))
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 10 * (len(tiles) - 1), SHEET_H), "white")
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width + 10
    sheet.save(path, quality=88)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True)
    ap.add_argument("--garments", default="", help="comma-separated item_id prefixes (default: all)")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--include-outdated", action="store_true")
    args = ap.parse_args()
    prefixes = [p.strip() for p in args.garments.split(",") if p.strip()]

    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    q = supabase.table("tryon_renders").select(
        "id, garment_id, asset_revision, avatar_id, avatar_version, renderer_version, s3_key, "
        "outdated, created_at").eq("user_id", args.user).eq("model", "tryon-max")\
        .eq("status", "completed").like("asset_revision", "md5:%").order("created_at", desc=True)
    rows = [r for r in (q.limit(400).execute().data or []) if r.get("s3_key")]
    if not args.include_outdated:
        rows = [r for r in rows if not r.get("outdated")]
    if prefixes:
        rows = [r for r in rows if any(str(r["garment_id"]).startswith(p) for p in prefixes)]
    rows = rows[: args.limit]
    if not rows:
        print("No finished single-garment Try-On Max renders found for these filters.")
        return 1
    print(f"{len(rows)} render(s) to measure (free, nothing is sent to FASHN).")

    ids = sorted({str(r["garment_id"]) for r in rows})
    garments = {str(g["item_id"]): g for g in supabase.table("closet_items").select(
        "item_id, category, item_type, closure_type, closure_extent, dominant_color, clean_image_url, "
        "image_hash").in_("item_id", ids).execute().data or []}
    avatars = {}
    for av in supabase.table("avatars").select("avatar_id, avatar_version, original_photo_url")\
            .eq("user_id", args.user).execute().data or []:
        avatars[str(av["avatar_id"])] = av

    cache, results = {}, []
    for r in rows:
        gid = str(r["garment_id"])
        g = garments.get(gid)
        short = gid[:8]
        if not g:
            print(f"  {short}: garment deleted, skipped")
            continue
        av = avatars.get(str(r["avatar_id"]))
        label = _closure_label(g, r["renderer_version"])
        print(f"  {short} {g.get('item_type')} [{label}] {str(r['created_at'])[:16]}")
        if gid not in cache:
            cut = _image(g.get("clean_image_url"))
            cache[gid] = _garment_colour(cut) if cut else None
        if not cache[gid]:
            continue
        ref, sent = cache[gid]
        render = _image(r["s3_key"])
        if render is None:
            continue
        row = {"render_id": r["id"], "garment": short, "type": g.get("item_type"),
               "stored_colour": g.get("dominant_color"), "closure": label,
               "made": str(r["created_at"])[:16], "same_hash": r["asset_revision"] == f"md5:{g.get('image_hash')}",
               "dL": "", "dE": "", "dC": "", "rest_dL": "", "width": "", "note": ""}
        avatar_img = None
        if not av:
            row["note"] = "avatar gone"
        elif int(av["avatar_version"]) != int(r["avatar_version"]):
            row["note"] = "avatar photo changed since this render"
        else:
            avatar_img = cache.get(("avatar", av["avatar_id"])) or _image(av["original_photo_url"])
            cache[("avatar", av["avatar_id"])] = avatar_img
        mask = None
        if avatar_img is not None:
            mask, lab_r, lab_a = _changed_area(avatar_img, render)
            if mask is None:
                row["note"] = "garment area not found"
            else:
                got = _mean(lab_r, mask)
                rest = ~mask
                row.update({
                    "dL": round(float(got[0] - ref[0]), 1),
                    "dE": round(float(np.linalg.norm(got - ref)), 1),
                    "dC": round(_chroma(got) - _chroma(ref), 1),
                    "rest_dL": round(float(np.median(lab_r[rest][:, 0]) - np.median(lab_a[rest][:, 0])), 1),
                    "width": round(float(np.ptp(np.where(mask.any(axis=0))[0]) + 1) / mask.shape[1], 3),
                })
        panels = [sent]
        if avatar_img is not None:
            panels.append(avatar_img)
        panels.append(render)
        if mask is not None:
            over = np.array(render.convert("RGB")).copy()
            edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
            over[edge] = (255, 0, 255)
            panels.append(Image.fromarray(over))
        _sheet(panels, OUT / "sheets" / f"{short}_{label}_{str(r['id'])[:6]}.jpg")
        results.append(row)

    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()) if results else ["render_id"])
        w.writeheader()
        w.writerows(results)

    measured = [x for x in results if x["dL"] != ""]
    lines = [f"Render fidelity probe: {len(results)} render(s), {len(measured)} measured. "
             f"dL + = lighter than the garment photo; dE over ~10 = an obvious colour change.", ""]
    lines.append(f"{'garment':9} {'type':22} {'closure':9} {'dL':>6} {'dE':>6} {'dC':>6} {'rest_dL':>8} {'width':>6}  note")
    for x in results:
        lines.append(f"{x['garment']:9} {str(x['type'])[:22]:22} {x['closure']:9} {str(x['dL']):>6} "
                     f"{str(x['dE']):>6} {str(x['dC']):>6} {str(x['rest_dL']):>8} {str(x['width']):>6}  {x['note']}")
    if measured:
        dls = [x["dL"] for x in measured]
        des = [x["dE"] for x in measured]
        lines += ["", f"median dL {statistics.median(dls):+.1f}   median dE {statistics.median(des):.1f}   "
                      f"lighter in {sum(d > 3 for d in dls)}/{len(dls)}   darker in {sum(d < -3 for d in dls)}/{len(dls)}",
                  f"median rest_dL {statistics.median([x['rest_dL'] for x in measured]):+.1f} "
                  "(near 0 = only the garment changed; large = the whole photo was re-lit)"]
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\nSheets: {OUT / 'sheets'}   (garment sent | avatar photo | render | garment area found)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
