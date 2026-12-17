"""UPLOAD-SPEED-1 offline test of the real upload pipeline (stand-ins for S3, GPT-4o, Bria):
one timing line, nothing leaves before the gate's verdict, the slow transfers overlap,
a failed transfer rolls everything back, and the upload's caps reach GPT-4o and Bria.
Run from FitCheckAI:  python tests/upload_safe/test_speed.py"""
import logging, os, sys, threading, time, types, uuid, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(1, os.path.dirname(os.path.dirname(HERE)))
import fakes
fakes.install()
from fakes import mod, DB, DELETED_FILES

CALLS, UPLOADED = [], []
DELAY = {"upload": 0.0, "bria": 0.0}
FAIL = {"clean_upload": False, "classify": False}
LOCK = threading.Lock()


class St:
    def upload_to_key(self, data, key, content_type, cache_control=None):
        with LOCK: CALLS.append(("s3", key, content_type))
        time.sleep(DELAY["upload"])
        if FAIL["clean_upload"] and "/clean/" in key:
            raise RuntimeError("S3 down")
        with LOCK: UPLOADED.append(key)
        return {"key": key, "url": self.public_url(key)}
    def public_url(self, k): return f"https://b.s3.amazonaws.com/{k}"
    def key_from_url(self, u): return u.split(".amazonaws.com/")[-1] if u else None
    def delete(self, k): DELETED_FILES.append(k); return True


mod("core.storage.s3", storage=St(), S3Folders=types.SimpleNamespace(WARDROBE="wardrobe"))
mod("core.config.settings", settings=types.SimpleNamespace(MODEL_NAME="gpt-4o"))


def classify(img, ct, **kw):
    with LOCK: CALLS.append(("gpt", kw))
    if FAIL["classify"]:
        from shared.exceptions import FitCheckException
        raise FitCheckException("A person is in the photo.", code="GARMENT_ON_PERSON", status_code=422)
    return {}


mod("workers.wardrobe.classifier", PROMPT_VERSION="wardrobe-v4", classify_raw=classify,
    parse_classification=lambda raw: None)


class Gate:
    def __init__(self, b): self.jpeg = b; self.mode = "shadow"; self.result = {"version": "g3", "refusals": []}
    def check_quality(self): pass
    def check_person(self): pass
    def check_classification(self, raw): pass
    def log(self): pass


mod("pipelines.garment_gate", GarmentGate=Gate)


def rb(b, crop=False, **kw):
    with LOCK: CALLS.append(("bria", kw))
    time.sleep(DELAY["bria"])
    if kw.get("stats") is not None:
        kw["stats"].update({"bria_side": kw.get("send_side"), "bria_sent": 10, "bria_back": 20, "bria_tries": 1})
    return b


mod("workers.wardrobe.background", remove_background=rb)
mod("workers.wardrobe.cutout", make_cutout=lambda a, b: {"bytes": b"cut", "width": 5, "height": 6, "bbox": [0, 0, 1, 1], "source": "test"})


def small_key_for(url):
    return url.split(".amazonaws.com/")[-1].replace("/clean/", "/small/").replace(".png", ".webp")


def store_small(b, url):
    key = small_key_for(url)
    St().upload_to_key(b, key, "image/webp")
    return St().public_url(key)


mod("workers.wardrobe.small", SMALL_VERSION=1, small_key_for=small_key_for, store_small=store_small)
from shared.models.clothing import ClothingItem


def build(user_id, classification, original_image_url, clean_image_url, image_bytes):
    return ClothingItem(user_id=user_id, original_image_url=original_image_url, clean_image_url=clean_image_url,
                        category="top", item_type="polo shirt", colors=["green"], dominant_color="green",
                        pattern="solid", style="casual", seasons=["summer"], occasions=["everyday"],
                        pairs_well_with=[], image_width=5, image_height=6, classification_confidence=0.9)


mod("workers.wardrobe.metadata", build_clothing_item=build)
import pipelines.wardrobe_pipeline as wp

LINES = []


class H(logging.Handler):
    def emit(self, r):
        msg = r.getMessage()
        if msg.startswith("upload_timing "):
            LINES.append(json.loads(msg[len("upload_timing "):]))


logging.getLogger(wp.__name__).addHandler(H()); logging.getLogger(wp.__name__).setLevel(logging.INFO)
U = str(uuid.uuid4())
results = []
ok = lambda cond, msg: results.append(cond) or print(("PASS " if cond else "FAIL ") + msg)


def reset():
    CALLS.clear(); UPLOADED.clear(); LINES.clear(); DELETED_FILES.clear()
    DELAY.update(upload=0.0, bria=0.0); FAIL.update(clean_upload=False, classify=False)


# 1. timing line + real extension + caps
reset()
it = wp.run_wardrobe_pipeline(b"img", "image/jpeg", U, draft=True)
line = LINES[-1] if LINES else {}
keys = ("validate", "gate_local", "classify", "original_s3", "bria", "cutout", "clean_s3", "small", "save", "total")
ok(line.get("ok") is True and all(k in line for k in keys), "one upload_timing line with every step")
ok(line.get("bytes", {}).get("upload") == 3 and line["bytes"].get("bria_sent") == 10 and line["bytes"].get("cutout") == 3,
   "timing line carries the sizes")
orig = [c[1] for c in CALLS if c[0] == "s3" and "/original/" in c[1]]
ok(orig and orig[0].endswith(".jpg"), "a JPEG original keeps .jpg (was .png)")
gpt = next(c[1] for c in CALLS if c[0] == "gpt"); bria = next(c[1] for c in CALLS if c[0] == "bria")
ok(gpt == {"max_retries": 2, "timeout": 30}, "GPT-4o capped: 2 tries x 30 s")
ok(bria.get("max_retries") == 1 and bria.get("timeout") == 40 and bria.get("send_side") == wp.GARMENT_BRIA_SIDE,
   "Bria capped: 2 tries x 40 s, GARMENT_BRIA_SIDE")
ok(it.asset_revision and it.asset_revision.startswith("md5:"), "upload 200 carries asset_revision")

# 2. nothing leaves the machine before the gate's verdict
reset(); FAIL["classify"] = True
try:
    wp.run_wardrobe_pipeline(b"img", "image/png", U); ok(False, "refusal expected")
except Exception as e:
    ok(getattr(e, "code", "") == "GARMENT_ON_PERSON", "GPT-4o refusal raised")
ok(not [c for c in CALLS if c[0] in ("s3", "bria")], "refused photo: no S3 upload, no Bria call")
ok(LINES and LINES[-1]["ok"] is False and LINES[-1]["code"] == "GARMENT_ON_PERSON" and "original_s3" not in LINES[-1],
   "refusal still logs its timing line with the code")

# 3. the original's upload overlaps Bria
reset(); DELAY.update(upload=0.4, bria=0.4)
t0 = time.perf_counter(); wp.run_wardrobe_pipeline(b"img", "image/webp", U); took = time.perf_counter() - t0
ok(took < 1.05, f"original || Bria and cut-out || small overlap ({took:.2f} s < 1.2 s sequential)")
ok([c[1] for c in CALLS if c[0] == "s3" and "/original/" in c[1]][0].endswith(".webp"), "a WebP original keeps .webp")

# 4. a failed cut-out upload rolls everything back (after every transfer finished)
reset(); FAIL["clean_upload"] = True; DELAY["upload"] = 0.2
n_items = len(DB["closet_items"])
try:
    wp.run_wardrobe_pipeline(b"img", "image/jpeg", U); ok(False, "S3 failure expected")
except RuntimeError:
    pass
kinds = sorted(k.split("/")[2] for k in DELETED_FILES)
ok(kinds == ["clean", "original", "small"], f"rollback deleted original + cut-out + small ({kinds})")
ok(len(DB["closet_items"]) == n_items and LINES[-1]["ok"] is False, "nothing saved; timing line ok=false")

print("ALL PASSED" if all(results) else "SOME FAILED")
sys.exit(0 if all(results) else 1)
