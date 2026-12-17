"""UPLOAD-SAFE-1 offline test of the real upload pipeline: normal save, draft save, rollback.
Run from FitCheckAI:  python tests/upload_safe/test_pipeline.py"""
import sys, types, uuid
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(1, os.path.dirname(os.path.dirname(HERE)))
import fakes
fakes.install()
from fakes import mod, DB, DELETED_FILES
UPLOADED = []
class St:
    def upload(self, data, folder, extension, content_type):
        k = f"{folder}/{uuid.uuid4()}.{extension}"; UPLOADED.append(k); return {"key": k, "url": f"https://b.s3.amazonaws.com/{k}"}
    def upload_to_key(self, data, key, content_type, cache_control=None):      # UPLOAD-SPEED-1
        UPLOADED.append(key); return {"key": key, "url": self.public_url(key)}
    def public_url(self, k): return f"https://b.s3.amazonaws.com/{k}"
    def key_from_url(self, u): return u.split(".amazonaws.com/")[-1] if u else None
    def delete(self, k): DELETED_FILES.append(k); return True
mod("core.storage.s3", storage=St(), S3Folders=types.SimpleNamespace(WARDROBE="wardrobe"))
mod("core.config.settings", settings=types.SimpleNamespace(MODEL_NAME="gpt-4o"))
mod("workers.wardrobe.classifier", PROMPT_VERSION="wardrobe-v4", classify_raw=lambda *a, **k: {}, parse_classification=lambda raw: None)
class Gate:
    def __init__(self, b): self.jpeg=b; self.mode="shadow"; self.result={"version":"g3","refusals":[]}
    def check_quality(self): pass
    def check_person(self): pass
    def check_classification(self, raw): pass
    def log(self): pass
mod("pipelines.garment_gate", GarmentGate=Gate)
BUSY = {"on": False}
def rb(b, crop=False, **kw):
    if BUSY["on"]:
        from shared.exceptions import BackgroundRemovalUnavailableError; raise BackgroundRemovalUnavailableError()
    return b
mod("workers.wardrobe.background", remove_background=rb)
mod("workers.wardrobe.cutout", make_cutout=lambda a, b: {"bytes": b"cut", "width": 5, "height": 6, "bbox": [0,0,1,1], "source": "test"})
mod("workers.wardrobe.small", SMALL_VERSION=1, small_key_for=lambda url: url.split(".amazonaws.com/")[-1].replace("/clean/", "/small/").replace(".png", ".webp"),
    store_small=lambda b, url: url.replace("/clean/", "/small/").replace(".png", ".webp"))
from shared.models.clothing import ClothingItem
def build(user_id, classification, original_image_url, clean_image_url, image_bytes):
    return ClothingItem(user_id=user_id, original_image_url=original_image_url, clean_image_url=clean_image_url, category="top", item_type="polo shirt",
        colors=["green"], dominant_color="green", pattern="solid", style="casual", seasons=["summer"], occasions=["everyday"], pairs_well_with=[],
        image_width=5, image_height=6, classification_confidence=0.9)
mod("workers.wardrobe.metadata", build_clothing_item=build)
from pipelines.wardrobe_pipeline import run_wardrobe_pipeline
U = str(uuid.uuid4())
ok = lambda cond, msg: print(("PASS " if cond else "FAIL ") + msg) or (cond or sys.exit(1))
it = run_wardrobe_pipeline(b"img", "image/jpeg", U)
row = DB["closet_items"][-1]
ok(not it.is_draft and len(DB["closet_items"]) == 1, "normal upload -> one closet row")
ok(row["cutout_url"] == it.clean_image_url and row["small_url"].endswith(".webp") and row["cutout_status"] == "done",
   "normal upload -> cut-out + small picture saved in the same insert")
it2 = run_wardrobe_pipeline(b"img", "image/jpeg", U, draft=True)
d = DB["closet_drafts"][-1]
ok(it2.is_draft and it2.draft_expires_at is not None and len(DB["closet_items"]) == 1, "draft upload -> no closet row, is_draft + expiry")
ok(len(d["image_keys"]) == 3 and d["item_row"]["cutout_url"] and d["item_row"]["small_url"], "draft row holds the full row + its 3 files")
BUSY["on"] = True; n_files = len(DELETED_FILES); n_drafts = len(DB["closet_drafts"])
try:
    run_wardrobe_pipeline(b"img", "image/jpeg", U, draft=True); ok(False, "busy should fail")
except Exception as e:
    ok(type(e).__name__ == "BackgroundRemovalUnavailableError" and len(DELETED_FILES) - n_files == 1 and len(DB["closet_drafts"]) == n_drafts,
       "busy background removal -> 503, the uploaded original deleted, no draft")
print("ALL PASSED")
