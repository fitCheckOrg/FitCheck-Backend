"""
B21 (2026-12-04): the garment upload gate (GARM-GATE-L2).
Plan: claude/TRYON_B21_UPLOAD_GATE_CLOSURE_PLAN_2026-12-04.md (v2).

Runs BEFORE anything leaves the machine (GPT-4o, S3, remove.bg):

    gate = GarmentGate(image_bytes)
    gate.check_quality()            # blur / dark            - shadow: logged, enforce: 422
    gate.check_person()             # LOCAL person check     - every mode: hard stop
    raw = <GPT-4o on gate.jpeg>     # the downscaled original, never the full photo
    gate.check_classification(raw)  # person (2nd line): hard stop
                                    # not a garment / several: refused (ENFORCED, below)
                                    # unsupported: shadow logged
    gate.log(); gate.result         # -> closet_items.gate_result

The person check is the privacy line (garment-only photos to outside services). It runs in
every mode, "unsure" counts as a person, and if the check itself fails the upload is
refused with 503 (fail closed): nothing is sent outside.

All thresholds live here. Every measurement is stored in gate_result, so shadow mode
collects the real numbers to calibrate from before enforce.

Mode: GARM_GATE_MODE = off | shadow (default) | enforce  (environment / .env)

2026-12-15 (SCAN-GUIDE-1, Flutter ask): some codes are refused already in shadow mode -
ENFORCED, default GARMENT_NOT_DETECTED + GARMENT_MULTIPLE (a photo of a hand, or several
pieces, never gets into the closet). They come from the GPT-4o check, which runs before S3
and background removal, so a refused photo costs only that check (~$0.005). Override with
GARM_GATE_ENFORCE (comma-separated codes; empty = none). The person check is separate and
always refuses. Still only logged in shadow:
  * GARMENT_NOT_SUPPORTED (underwear / lingerie / swimwear only - shoes, bags and
    accessories are supported closet pieces);
  * PHOTO_TOO_BLURRY / PHOTO_TOO_DARK: stored as "retake suggested" and still renderable
    (B21b). Unusable photos are already refused by validate_image's own blur check.
"""

import io
import json
import os

import numpy as np
from PIL import Image, ImageOps

from shared.exceptions import GarmentGateRefusedError, GarmentGateUnavailableError
from shared.logger import get_logger

logger = get_logger(__name__)

GATE_VERSION = "g3"            # g3 (2026-12-08): person = MediaPipe detection confidence

# -- the working copy every check uses (resize first, then measure) --------------------
LONG_SIDE = 1024
JPEG_QUALITY = 90
BACKDROP = (232, 232, 234)          # behind transparent pixels, as in pose_estimator

# -- quality (measured on the 1024 px grey copy) ---------------------------------------
BLUR_MIN = 20.0                     # Laplacian variance below this = blurry
DARK_P99_MAX = 60                   # too dark only if even the brightest 1 % is dark ...
DARK_CONTRAST_MIN = 35              # ... AND there's little contrast (p99 - p1)

# -- local person check ----------------------------------------------------------------
# g3 (2026-12-08, calibrated with scripts/b21_pose_probe on Keji's 34 originals): the DECISION
# is MediaPipe's overall detection confidence (workers/avatar/pose_estimator.GATE_LEVELS):
#   found at 0.8 -> person   found at 0.7 only -> unsure (refused too)   not at 0.7 -> clear
# Real people were still found at 0.95; the flat polos MediaPipe "saw" a person in only at
# 0.5 / 0.6, with every face and body point scored 1.0 - so the point scores below are only
# recorded, they no longer decide. Limit: legs- or feet-only photos (worn trousers, worn shoes)
# give no pose at all, even at 0.5; GPT-4o's person_visible (2nd line) catches those.
VIS_SURE = 0.65
VIS_UNSURE = 0.45
FACE_POINTS = ("nose", "left_eye", "right_eye", "mouth_left", "mouth_right",
               "left_ear", "right_ear")

MESSAGES = {
    "PHOTO_TOO_BLURRY": "This photo is blurry. Hold still and try again.",
    "PHOTO_TOO_DARK": "It's too dark to see the details. Try more light.",
    "GARMENT_ON_PERSON": "Lay it flat or hang it up, with nobody wearing it.",
    "GARMENT_NOT_DETECTED": "We couldn't find a clothing item in this photo.",
    "GARMENT_MULTIPLE": "One piece per photo, please.",
    "GARMENT_NOT_SUPPORTED": "We can't add this type of item yet.",
}


ENFORCED_DEFAULT = ("GARMENT_NOT_DETECTED", "GARMENT_MULTIPLE")


def enforced_codes() -> tuple[str, ...]:
    """Codes refused (422) even in shadow mode."""
    raw = os.getenv("GARM_GATE_ENFORCE")
    if raw is None:
        return ENFORCED_DEFAULT
    codes = tuple(c.strip().upper() for c in raw.split(",") if c.strip())
    return tuple(c for c in codes if c in MESSAGES and c != "GARMENT_ON_PERSON")


def gate_mode() -> str:
    mode = os.getenv("GARM_GATE_MODE", "shadow").strip().lower()
    return mode if mode in ("off", "shadow", "enforce") else "shadow"


def working_copy(image_bytes: bytes) -> tuple[np.ndarray, bytes]:
    """(RGB array, JPEG bytes) of the photo, upright (EXIF), long side <= LONG_SIDE."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes)))
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        flat = Image.new("RGB", rgba.size, BACKDROP)
        flat.paste(rgba, mask=rgba.split()[3])
        img = flat
    else:
        img = img.convert("RGB")
    img.thumbnail((LONG_SIDE, LONG_SIDE), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return np.asarray(img, dtype=np.uint8), buf.getvalue()


def measure_quality(rgb: np.ndarray) -> dict:
    import cv2
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(grey, cv2.CV_64F).var())
    p1, p99 = (float(v) for v in np.percentile(grey, [1, 99]))
    return {"blur": round(blur, 1), "p1": round(p1, 1), "p99": round(p99, 1),
            "contrast": round(p99 - p1, 1), "mean": round(float(grey.mean()), 1)}


def quality_refusals(q: dict) -> list[str]:
    out = []
    if q["blur"] < BLUR_MIN:
        out.append("PHOTO_TOO_BLURRY")
    if q["p99"] < DARK_P99_MAX and q["contrast"] < DARK_CONTRAST_MIN:
        out.append("PHOTO_TOO_DARK")
    return out


def judge_pose(points: dict | None) -> dict:
    """'person' | 'unsure' | 'clear' from MediaPipe body points (None = no pose found).

    g1: face, or shoulders + hips.
    g2 (2026-12-08, backfill): worn trousers and worn sneakers showed legs / feet only and
        passed g1. Now also: both knees + (both hips or both ankles) = legs; both ankles +
        both heels or toes = feet. The lower-body scores are kept in the verdict so the
        thresholds can be checked against flat-lay jeans and shoes."""
    if not points:
        return {"result": "clear", "face": 0, "face_unsure": 0, "body": False,
                "legs": False, "feet": False, "pose": False}

    def vis(name):
        return float((points.get(name) or {}).get("visibility") or 0.0)

    face = sum(1 for n in FACE_POINTS if vis(n) >= VIS_SURE)
    face_unsure = sum(1 for n in FACE_POINTS if vis(n) >= VIS_UNSURE)
    shoulders = min(vis("left_shoulder"), vis("right_shoulder"))
    hips_min = min(vis("left_hip"), vis("right_hip"))
    hips_max = max(vis("left_hip"), vis("right_hip"))
    knees = min(vis("left_knee"), vis("right_knee"))
    ankles = min(vis("left_ankle"), vis("right_ankle"))
    ankles_max = max(vis("left_ankle"), vis("right_ankle"))
    toes = max(min(vis("left_heel"), vis("right_heel")),
               min(vis("left_foot_index"), vis("right_foot_index")))
    body = shoulders >= VIS_SURE and hips_min >= VIS_SURE
    legs = knees >= VIS_SURE and (hips_min >= VIS_SURE or ankles >= VIS_SURE)
    feet = ankles >= VIS_SURE and toes >= VIS_SURE

    if face >= 3 or body or legs or feet:
        result = "person"
    elif (face_unsure >= 2
          or (shoulders >= VIS_UNSURE and (hips_max >= VIS_UNSURE or face_unsure >= 1))
          or (knees >= VIS_UNSURE and (hips_max >= VIS_UNSURE or ankles_max >= VIS_UNSURE))
          or (ankles >= VIS_UNSURE and toes >= VIS_UNSURE)):
        result = "unsure"
    else:
        result = "clear"
    return {"result": result, "face": face, "face_unsure": face_unsure, "body": body,
            "legs": legs, "feet": feet, "pose": True,
            "shoulders": round(shoulders, 2), "hips": round(hips_min, 2),
            "knees": round(knees, 2), "ankles": round(ankles, 2), "toes": round(toes, 2)}


def person_verdict(rgb: np.ndarray) -> dict:
    """g3: the local person check on the working copy. RAISES if the model fails."""
    from workers.avatar.pose_estimator import GATE_LEVELS, gate_pose_level
    level, points = gate_pose_level(rgb)
    detail = judge_pose(points)                       # recorded only (see the note above)
    if level is None:
        result = "clear"
    elif level >= GATE_LEVELS[-1]:
        result = "person"
    else:
        result = "unsure"
    return {**detail, "result": result, "level": level}


# 2026-12-15 (SCAN-GUIDE-1 ask 2): a piece the classifier can't name is not stored.
CATEGORIES = ("top", "bottom", "shoes", "bag", "accessory", "accessories", "jewellery", "headwear", "scarf",
              "belt", "outerwear", "dress")
NO_NAME = ("", "unknown", "none", "null", "n/a", "na", "other", "unidentified", "item",
           "object", "garment", "clothing", "clothing item", "unknown item")


def _unnamed(raw: dict) -> bool:
    """True when the answer has a type / category but neither names a real piece.
    Answers stored before this check (no type / category keys) are never judged here."""
    if not any(k in raw for k in ("type", "item_type", "category")):
        return False
    kind = str(raw.get("type") or raw.get("item_type") or "").strip().lower()
    cat = str(raw.get("category") or "").strip().lower()
    return kind in NO_NAME or cat not in CATEGORIES


def classification_refusals(raw: dict) -> tuple[bool, list[str], dict]:
    """(person seen by GPT-4o, other refusals, the raw answers kept in gate_result)."""
    def flag(name, default):
        value = raw.get(name, default)
        if isinstance(value, str):
            return value.strip().lower() in ("true", "yes", "1")
        return bool(value) if value is not None else default

    try:
        pieces = int(raw.get("pieces") or 1)
    except (TypeError, ValueError):
        pieces = 1
    seen = {
        "is_garment": flag("is_garment", True),
        "person_visible": flag("person_visible", False),
        "pieces": pieces,
        "supported": flag("supported", True),
    }
    if any(k in raw for k in ("type", "item_type", "category")):
        seen["type"] = raw.get("type") or raw.get("item_type")
        seen["category"] = raw.get("category")
    out = []
    if not seen["is_garment"] or _unnamed(raw):
        seen["is_garment"] = seen["is_garment"] and not _unnamed(raw)
        out.append("GARMENT_NOT_DETECTED")
    if seen["pieces"] > 1:
        out.append("GARMENT_MULTIPLE")
    if not seen["supported"]:
        out.append("GARMENT_NOT_SUPPORTED")
    return seen["person_visible"], out, seen


class GarmentGate:
    """One upload's gate. Builds the working copy once; every check reads it."""

    def __init__(self, image_bytes: bytes, mode: str | None = None):
        self.mode = mode or gate_mode()
        self.enforced = enforced_codes() if self.mode != "off" else ()
        self.rgb, self.jpeg = working_copy(image_bytes)
        self.result: dict = {"version": GATE_VERSION, "mode": self.mode, "passed": True,
                             "enforced": list(self.enforced), "checks": {}, "refusals": []}

    # -- helpers ------------------------------------------------------------------
    def _refuse_now(self, code: str):
        self.result["passed"] = False
        if code not in self.result["refusals"]:
            self.result["refusals"].append(code)
        self.log()
        raise GarmentGateRefusedError(code, MESSAGES[code])

    def _soft(self, codes: list[str]):
        """Quality / wrong-item refusals: enforce refuses all; shadow refuses only the
        ENFORCED codes (2026-12-15) and records the rest."""
        for code in codes:
            if code not in self.result["refusals"]:
                self.result["refusals"].append(code)
        if codes:
            self.result["passed"] = False
            if self.mode == "enforce":
                self._refuse_now(codes[0])
            hard = [c for c in codes if c in self.enforced]
            if hard:
                self._refuse_now(hard[0])

    # -- the checks, in order -----------------------------------------------------
    def check_quality(self) -> None:
        if self.mode == "off":
            return
        q = measure_quality(self.rgb)
        self.result["checks"]["quality"] = q
        self._soft(quality_refusals(q))

    def check_person(self) -> None:
        """Every mode. person / unsure -> 422; the check failing -> 503 (fail closed)."""
        try:
            verdict = person_verdict(self.rgb)
        except Exception as e:
            logger.exception("garment gate: person check failed - refusing (fail closed)")
            self.result["passed"] = False
            self.result["checks"]["person"] = {"result": "error", "error": type(e).__name__}
            self.log()
            raise GarmentGateUnavailableError()
        self.result["checks"]["person"] = verdict
        if verdict["result"] in ("person", "unsure"):
            self._refuse_now("GARMENT_ON_PERSON")

    def check_classification(self, raw: dict) -> None:
        person, codes, seen = classification_refusals(raw or {})
        self.result["checks"]["classification"] = seen
        if person and not seen["is_garment"]:
            # 2026-12-15: a person but NO garment (a hand, a selfie) -> "no clothing found"
            # is the right message. Still a hard stop in every mode (privacy line), whatever
            # GARM_GATE_ENFORCE says.
            self.result["refusals"].append("GARMENT_ON_PERSON")
            self._refuse_now("GARMENT_NOT_DETECTED")
        if person:
            self._refuse_now("GARMENT_ON_PERSON")          # 2nd line: every mode
        if self.mode != "off":
            self._soft(codes)

    def log(self) -> None:
        logger.info("garment_gate %s", json.dumps(self.result, separators=(",", ":")))
